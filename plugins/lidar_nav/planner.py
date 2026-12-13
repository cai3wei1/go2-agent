"""planner.py -- stage 4: occupancy grid + A* path planning over a semantic map.

Scope: planning only.  No closed-loop execution, no motion commands, no agent adapter
(that is stage 5/6).  Input is a `semantic_map.SemanticMap`; the planner never touches
point clouds and never sees ground truth.  Ground-truth checking lives in bench_plan.py
on purpose: validating the planner with its own map would be circular.

What it provides:

  * `build_grid()` -- 0.10 m occupancy grid from the map's confirmed object OBBs and
    wall lines, with an explicit FREE / OCCUPIED / INFLATED / UNKNOWN distinction.
    UNKNOWN is not traversable by default (`allow_unknown=False`).
  * inflation (default 0.45 m, D13) applied with a Euclidean distance transform, so the
    blocked region is the true Minkowski sum of obstacles and the robot radius.
  * A* over 8-connected cells, Euclidean step cost (+ optional obstacle proximity cost),
    octile heuristic, no corner cutting.
  * `plan_to(x, y)` -- goal given by coordinates.
  * `plan_to_object(target)` -- goal given by object id or class; the planner picks a
    stand-off point on a ring outside the object's inflation and walks to the nearest
    reachable one, so the path ends in the object's reachable neighbourhood instead of
    on top of it.
  * explicit failure with a reason for: start outside/blocked, goal outside the known
    area / occupied / inflated, no path, unknown object, no reachable stand-off.
  * optional path smoothing with a **re-validation** pass: the simplified path is kept
    only if every sampled point still has map clearance >= inflation, otherwise the
    original A* path is returned.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy.ndimage import distance_transform_edt

from semantic_map import MapObject, SemanticMap

BODY_HALF_DIAGONAL_M = 0.405      # go2_agent/calibration.py BODY_DIAGONAL_M
DEFAULT_WALL_HALF_THICKNESS_M = 0.06   # room walls are 0.12 m thick (apps/sim/seed.py)


# ---------------------------------------------------------------------------
# configuration / result types
# ---------------------------------------------------------------------------

@dataclass
class PlannerConfig:
    resolution_m: float = 0.10          # D13-adjacent choice; 0.05/0.10 identical in probes
    inflation_m: float = 0.45           # D13: BODY_DIAGONAL 0.405 + margin
    unknown_margin_m: float = 0.20      # grid extends this far past the known-area bbox
    wall_half_thickness_m: float = DEFAULT_WALL_HALF_THICKNESS_M
    allow_unknown: bool = False         # unknown != free (default: blocked)
    # Obstacle penalty: the closer to an obstacle, the higher the cost
    # (0 = pure Euclidean).
    # closeness = clip((inflation + r - dist)/r, 0, 1); cost += weight*closeness.
    obstacle_extra_cost: float = 3.0
    obstacle_cost_radius_m: float = 0.70
    max_expansions: int = 400_000
    smoothing: bool = True
    smoothing_sample_m: float = 0.05
    standoff_margin_m: float = 0.10     # extra gap beyond inflation for object goals
    standoff_angles: int = 36           # 10 deg sampling of the ring
    standoff_extra_rings_m: tuple[float, ...] = (0.0, 0.20, 0.40, 0.60, 0.80, 1.00, 1.20)


@dataclass
class Grid:
    origin: tuple[float, float]
    res: float
    width: int
    height: int
    occupied: np.ndarray        # raw obstacle cells (object footprint / wall thickness)
    known: np.ndarray           # inside the known area (room bbox from wall lines)
    blocked: np.ndarray         # occupied OR within inflation OR unknown(not allowed)
    dist_m: np.ndarray          # Euclidean distance (m) from each cell centre to nearest occupied cell
    inflation_m: float
    wall_bbox: Optional[tuple[float, float, float, float]] = None

    # -- cell helpers ----------------------------------------------------
    def in_bounds(self, ix: int, iy: int) -> bool:
        return 0 <= ix < self.width and 0 <= iy < self.height

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        return (int(math.floor((x - self.origin[0]) / self.res)),
                int(math.floor((y - self.origin[1]) / self.res)))

    def xy_of(self, ix: int, iy: int) -> tuple[float, float]:
        return (self.origin[0] + (ix + 0.5) * self.res,
                self.origin[1] + (iy + 0.5) * self.res)

    def clearance_nearest(self, x: float, y: float) -> Optional[float]:
        """Map clearance at a point: min distance over the four surrounding cells.

        None = outside the grid (unknown).  Used for smoothing validation.
        """
        ix, iy = self.cell_of(x, y)
        if not self.in_bounds(ix, iy):
            return None
        best = float(self.dist_m[iy, ix])
        fx = (x - self.origin[0]) / self.res - ix
        fy = (y - self.origin[1]) / self.res - iy
        for dx in (0, 1) if fx > 0 else (0, -1):
            for dy in (0, 1) if fy > 0 else (0, -1):
                jx, jy = ix + dx, iy + dy
                if self.in_bounds(jx, jy):
                    best = min(best, float(self.dist_m[jy, jx]))
        return best

    def clearance_cell(self, x: float, y: float) -> Optional[float]:
        """Clearance of the cell containing the point (None outside the grid).

        `dist_m` is the EDT distance to the nearest occupied cell centre, so for a free
        cell it is > inflation by construction (A* only traverses free cells).  This is
        the clearance the planner actually guarantees; `clearance_nearest` below is the
        conservative 4-cell version used only while validating smoothing.
        """
        ix, iy = self.cell_of(x, y)
        if not self.in_bounds(ix, iy):
            return None
        return float(self.dist_m[iy, ix])

    def state_at(self, x: float, y: float) -> str:
        ix, iy = self.cell_of(x, y)
        if not self.in_bounds(ix, iy):
            return "outside"
        if not self.known[iy, ix]:
            return "unknown"
        if self.occupied[iy, ix]:
            return "occupied"
        if self.blocked[iy, ix]:
            return "inflated"
        return "free"


@dataclass
class PlanResult:
    ok: bool
    path: list[tuple[float, float]] = field(default_factory=list)
    reason: str = ""
    goal_kind: str = "point"                 # point | object
    target: Any = None
    standoff_xy: Optional[tuple[float, float]] = None
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "reason": self.reason, "goal_kind": self.goal_kind,
            "target": self.target,
            "path": [[round(x, 3), round(y, 3)] for x, y in self.path],
            "standoff_xy": (None if self.standoff_xy is None
                            else [round(v, 3) for v in self.standoff_xy]),
            "stats": {k: (round(v, 3) if isinstance(v, float) else v)
                      for k, v in self.stats.items()},
        }


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def _point_in_obb(px: float, py: float, obj: MapObject, pad: float = 0.0) -> bool:
    c, s = math.cos(-obj.yaw_rad), math.sin(-obj.yaw_rad)
    dx, dy = px - obj.center[0], py - obj.center[1]
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    return abs(lx) <= obj.size[0] / 2 + pad and abs(ly) <= obj.size[1] / 2 + pad


def _segment_distance_grid(xx: np.ndarray, yy: np.ndarray, a, b) -> np.ndarray:
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return np.hypot(xx - ax, yy - ay)
    t = ((xx - ax) * dx + (yy - ay) * dy) / l2
    t = np.clip(t, 0.0, 1.0)
    return np.hypot(xx - (ax + t * dx), yy - (ay + t * dy))


# ---------------------------------------------------------------------------
# planner
# ---------------------------------------------------------------------------

class Planner:
    """A* planner over the semantic map's occupancy grid."""

    def __init__(self, smap: SemanticMap,
                 cfg: Optional[PlannerConfig] = None) -> None:
        self.smap = smap
        self.cfg = cfg or PlannerConfig()
        self.grid: Optional[Grid] = None
        self.start: Optional[tuple[float, float]] = None
        # Horizontal extent of what has actually been observed, as
        # (x0, x1, y0, y1). When set, the known area is the union of this and the
        # wall-line bounding box. The walls alone are not enough on a real flat:
        # extracting few wall lines leaves the robot's own start pose outside the
        # rectangle, every plan is refused, and each goal fails in under a second.
        self.known_extent: Optional[tuple[float, float, float, float]] = None
        # World extent the lidar actually swept: every past pose +/- its max range,
        # as one bbox. The known area is the union of the walls, the observed cloud
        # extent and this. Without it the swept-but-sparse far end of the room was
        # classified "unknown", and unknown is impassable by design.
        self.scan_extent: Optional[tuple[float, float, float, float]] = None

    # -- setup ------------------------------------------------------------
    def set_start(self, x: float, y: float) -> None:
        self.start = (float(x), float(y))

    def _confirmed_objects(self) -> list[MapObject]:
        return [o for o in self.smap.objects.values() if o.status == "confirmed"]

    def _wall_segments(self) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        out = []
        for w in self.smap.walls:
            a = (float(w["a"][0]), float(w["a"][1]))
            b = (float(w["b"][0]), float(w["b"][1]))
            if math.hypot(b[0] - a[0], b[1] - a[1]) >= 0.3:
                out.append((a, b))
        return out

    def build_grid(self) -> Grid:
        """Rasterise objects + walls at `resolution_m`, then inflate."""
        cfg = self.cfg
        res = cfg.resolution_m
        objs = self._confirmed_objects()
        walls = self._wall_segments()

        pts = []
        for o in objs:
            pts.append(o.center[:2])
        for a, b in walls:
            pts.extend([a, b])
        if not pts:
            raise ValueError("semantic map has no confirmed objects and no walls; "
                             "cannot build a planning grid")
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        wall_bbox = None
        if walls:
            wx = [v for a, b in walls for v in (a[0], b[0])]
            wy = [v for a, b in walls for v in (a[1], b[1])]
            wall_bbox = (min(wx), max(wx), min(wy), max(wy))
        known_bbox = wall_bbox if wall_bbox is not None else (min(xs), max(xs),
                                                              min(ys), max(ys))
        for extra in (self.known_extent, self.scan_extent):
            if extra is not None:
                ex0, ex1, ey0, ey1 = extra
                known_bbox = (min(known_bbox[0], ex0), max(known_bbox[1], ex1),
                              min(known_bbox[2], ey0), max(known_bbox[3], ey1))
        margin = cfg.unknown_margin_m
        x0 = known_bbox[0] - margin
        y0 = known_bbox[2] - margin
        w = int(math.ceil((known_bbox[1] + margin - x0) / res)) + 1
        h = int(math.ceil((known_bbox[3] + margin - y0) / res)) + 1
        xx, yy = np.meshgrid(x0 + (np.arange(w) + 0.5) * res,
                             y0 + (np.arange(h) + 0.5) * res)

        occupied = np.zeros((h, w), dtype=bool)
        for o in objs:
            c, s = math.cos(-o.yaw_rad), math.sin(-o.yaw_rad)
            dx = xx - o.center[0]
            dy = yy - o.center[1]
            lx = dx * c - dy * s
            ly = dx * s + dy * c
            inside = ((np.abs(lx) <= o.size[0] / 2.0) &
                      (np.abs(ly) <= o.size[1] / 2.0))
            occupied |= inside
        for a, b in walls:
            d = _segment_distance_grid(xx, yy, a, b)
            occupied |= d <= cfg.wall_half_thickness_m

        dist = distance_transform_edt(~occupied) * res
        known = np.ones((h, w), dtype=bool)
        if wall_bbox is not None or self.known_extent is not None:
            kb = known_bbox
            known = ((xx >= kb[0]) & (xx <= kb[1]) &
                     (yy >= kb[2]) & (yy <= kb[3]))
        blocked = occupied | (dist <= cfg.inflation_m)
        if not cfg.allow_unknown:
            blocked |= ~known

        self.grid = Grid(origin=(x0, y0), res=res, width=w, height=h,
                         occupied=occupied, known=known, blocked=blocked,
                         dist_m=dist, inflation_m=cfg.inflation_m,
                         wall_bbox=wall_bbox)
        return self.grid

    def ensure_grid(self) -> Grid:
        if self.grid is None:
            self.build_grid()
        assert self.grid is not None
        return self.grid

    # -- state / clearance ------------------------------------------------
    def point_state(self, x: float, y: float) -> str:
        g = self.ensure_grid()
        state = g.state_at(x, y)
        if state == "inflated":
            return "inflated"
        if state == "occupied":
            return "occupied"
        return state

    def path_min_map_clearance(self, path: list[tuple[float, float]]) -> Optional[float]:
        """Min clearance of the cells the path passes through (the A* guarantee)."""
        g = self.ensure_grid()
        best = None
        for x, y in self._resample(path, 0.05):
            c = g.clearance_cell(x, y)
            if c is None:
                return None
            best = c if best is None else min(best, c)
        return best

    def path_min_map_clearance_conservative(self, path: list[tuple[float, float]]
                                            ) -> Optional[float]:
        """Min of the conservative 4-cell clearance (used only to reject smoothing)."""
        g = self.ensure_grid()
        best = None
        for x, y in self._resample(path, 0.05):
            c = g.clearance_nearest(x, y)
            if c is None:
                return None
            best = c if best is None else min(best, c)
        return best

    @staticmethod
    def _resample(path: list[tuple[float, float]], step: float
                  ) -> list[tuple[float, float]]:
        if len(path) < 2:
            return list(path)
        out = [path[0]]
        for a, b in zip(path, path[1:]):
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            n = max(1, int(math.ceil(d / step)))
            for k in range(1, n + 1):
                f = k / n
                out.append((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])))
        return out

    # -- A* ---------------------------------------------------------------
    def _astar(self, start_xy: tuple[float, float], goal_xy: tuple[float, float]
               ) -> tuple[Optional[list[tuple[float, float]]], str, dict[str, Any]]:
        g = self.ensure_grid()
        res = g.res
        cfg = self.cfg
        sx, sy = g.cell_of(*start_xy)
        gx, gy = g.cell_of(*goal_xy)
        stats: dict[str, Any] = {"expansions": 0, "grid_width": g.width,
                                 "grid_height": g.height, "n_unknown": int((~g.known).sum()),
                                 "n_occupied": int(g.occupied.sum()),
                                 "n_blocked": int(g.blocked.sum())}

        if not g.in_bounds(sx, sy):
            return None, "start_outside_known", stats
        if not g.in_bounds(gx, gy):
            return None, "goal_outside_known", stats
        if not g.known[sy, sx]:
            return None, "start_unknown", stats
        if not g.known[gy, gx]:
            return None, "goal_unknown", stats
        if g.occupied[sy, sx]:
            return None, "start_occupied", stats
        if g.blocked[sy, sx]:
            return None, "start_blocked", stats
        if g.occupied[gy, gx]:
            return None, "goal_occupied", stats
        if g.blocked[gy, gx]:
            return None, "goal_blocked", stats

        # optional obstacle-proximity cost grid (0 by default)
        extra = np.zeros_like(g.dist_m)
        if cfg.obstacle_extra_cost > 0 and cfg.obstacle_cost_radius_m > 0:
            r = cfg.obstacle_cost_radius_m
            closeness = np.clip((cfg.inflation_m + r - g.dist_m) / r, 0.0, 1.0)
            extra = cfg.obstacle_extra_cost * closeness
            extra[g.blocked] = 0.0

        nbr = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
               (1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0)),
               (-1, 1, math.sqrt(2.0)), (-1, -1, math.sqrt(2.0)))
        h = g.height
        w = g.width
        cost = np.full((h, w), np.inf, dtype=np.float64)
        parent = np.full((h, w), -1, dtype=np.int64)
        cost[sy, sx] = 0.0
        openq: list[tuple[float, int, int, int]] = []
        # (f, g_cost, iy, ix); tie-break by coordinates for determinism
        heapq.heappush(openq, (0.0, 0.0, sy, sx))
        closed = np.zeros((h, w), dtype=bool)

        def heuristic(iy: int, ix: int) -> float:
            dx = abs(ix - gx)
            dy = abs(iy - gy)
            return (max(dx, dy) + (math.sqrt(2.0) - 1.0) * min(dx, dy)) * res

        expansions = 0
        found = False
        while openq:
            f, c, iy, ix = heapq.heappop(openq)
            if closed[iy, ix]:
                continue
            closed[iy, ix] = True
            expansions += 1
            if (iy, ix) == (gy, gx):
                found = True
                break
            if expansions > cfg.max_expansions:
                break
            for dx, dy, wgt in nbr:
                jx, jy = ix + dx, iy + dy
                if not g.in_bounds(jx, jy) or closed[jy, jx]:
                    continue
                if g.blocked[jy, jx]:
                    continue
                if dx and dy:
                    # no corner cutting: both orthogonal neighbours must be free
                    if g.blocked[iy, jx] or g.blocked[jy, ix]:
                        continue
                step = wgt * res * (1.0 + extra[jy, jx])
                nc = c + step
                if nc < cost[jy, jx]:
                    cost[jy, jx] = nc
                    parent[jy, jx] = iy * w + ix
                    heapq.heappush(openq, (nc + heuristic(jy, jx), nc, jy, jx))

        stats["expansions"] = expansions
        if not found:
            return None, ("no_path" if expansions <= cfg.max_expansions
                          else "max_expansions"), stats
        # reconstruct cell centres, then replace endpoints with exact requested points
        cells = [(gy, gx)]
        while cells[-1] != (sy, sx):
            jy, jx = cells[-1]
            p = parent[jy, jx]
            cells.append((int(p) // w, int(p) % w))
        cells.reverse()
        path = [g.xy_of(ix, iy) for iy, ix in cells]
        path[0] = start_xy
        path[-1] = goal_xy
        return path, "ok", stats

    # -- smoothing --------------------------------------------------------
    def _segment_clear(self, a: tuple[float, float], b: tuple[float, float]) -> bool:
        g = self.ensure_grid()
        if g.state_at(*a) != "free" or g.state_at(*b) != "free":
            return False
        n = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1])
                                 / self.cfg.smoothing_sample_m)))
        for k in range(1, n):
            f = k / n
            x = a[0] + f * (b[0] - a[0])
            y = a[1] + f * (b[1] - a[1])
            c = g.clearance_nearest(x, y)
            if c is None or c <= self.cfg.inflation_m:
                return False
        return True

    def _smooth(self, path: list[tuple[float, float]]
                ) -> tuple[list[tuple[float, float]], bool]:
        """Greedy line-of-sight shortcut, then re-validate the whole result."""
        if not self.cfg.smoothing or len(path) <= 2:
            return path, False
        out = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self._segment_clear(path[i], path[j]):
                j -= 1
            out.append(path[j])
            i = j
        if len(out) < len(path):
            min_clear = self.path_min_map_clearance_conservative(out)
            if min_clear is not None and min_clear > self.cfg.inflation_m:
                return out, True
        return path, False

    # -- public planning --------------------------------------------------
    def plan_to(self, x: float, y: float,
                start: Optional[tuple[float, float]] = None) -> PlanResult:
        """Plan to coordinates.  Strict: a blocked start/goal is a failure, not a snap."""
        g = self.ensure_grid()
        start_xy = start if start is not None else self.start
        if start_xy is None:
            return PlanResult(False, reason="start_not_set")
        t0 = __import__("time").perf_counter()
        path, reason, stats = self._astar(tuple(start_xy), (float(x), float(y)))
        stats["plan_ms"] = ( __import__("time").perf_counter() - t0) * 1000.0
        if path is None:
            stats["start_state"] = g.state_at(*start_xy)
            stats["goal_state"] = g.state_at(float(x), float(y))
            return PlanResult(False, reason=reason, goal_kind="point",
                              stats=stats)
        smoothed, smoothed_flag = self._smooth(path)
        min_clear = self.path_min_map_clearance(smoothed)
        stats.update({
            "path_length_m": self._path_length(smoothed),
            "straight_m": math.hypot(float(x) - start_xy[0], float(y) - start_xy[1]),
            "min_map_clearance_m": min_clear,
            "inflation_m": self.cfg.inflation_m,
            "smoothed": smoothed_flag,
        })
        if min_clear is not None and min_clear <= self.cfg.inflation_m:
            # never hand back a path that violates the map's own inflation rule
            smoothed, smoothed_flag = path, False
            stats["smoothing_rejected"] = True
            stats["min_map_clearance_m"] = self.path_min_map_clearance(smoothed)
        ratio = (stats["path_length_m"] / stats["straight_m"]
                 if stats["straight_m"] > 1e-9 else 1.0)
        stats["ratio"] = ratio
        return PlanResult(True, path=smoothed, reason="ok", goal_kind="point",
                          stats=stats)

    def _path_length(self, path: list[tuple[float, float]]) -> float:
        return sum(math.hypot(b[0] - a[0], b[1] - a[1])
                   for a, b in zip(path, path[1:]))

    def plan_to_object(self, target: str,
                       start: Optional[tuple[float, float]] = None) -> PlanResult:
        """Plan to the reachable neighbourhood of an object (id or class).

        Stand-off points are sampled on a ring at radius
        `circumscribed_radius + inflation + standoff_margin` (and two larger rings as
        fallback), i.e. the end point is guaranteed outside the object's inflation by
        construction.  Candidates are tried nearest-to-start first; the first one with
        an A*-reachable path wins.
        """
        start_xy = start if start is not None else self.start
        if start_xy is None:
            return PlanResult(False, reason="start_not_set", goal_kind="object",
                              target=target)
        objs = self._confirmed_objects()
        # target may be a map id, a task class (cube/chair/table/other), a sub-kind
        # label (person/cabinet/plant/...), or a human alias such as "box".
        aliases = {"box": "cube"}
        tgt = aliases.get(target, target)
        matches = [o for o in objs
                   if o.id == target or o.kind == tgt or o.subkind == target]
        if not matches:
            return PlanResult(False, reason="object_not_found", goal_kind="object",
                              target=target,
                              stats={"target": target,
                                     "available_kinds": sorted({o.kind for o in objs})})
        obj = min(matches, key=lambda o: math.hypot(o.center[0] - start_xy[0],
                                                    o.center[1] - start_xy[1]))
        g = self.ensure_grid()
        cfg = self.cfg
        circum = 0.5 * math.hypot(obj.size[0], obj.size[1])
        tried = 0
        attempts = []
        for extra_ring in cfg.standoff_extra_rings_m:
            radius = circum + cfg.inflation_m + cfg.standoff_margin_m + extra_ring
            cands = []
            for k in range(cfg.standoff_angles):
                ang = 2.0 * math.pi * k / cfg.standoff_angles
                px = obj.center[0] + radius * math.cos(ang)
                py = obj.center[1] + radius * math.sin(ang)
                if g.state_at(px, py) != "free":
                    continue
                cands.append((math.hypot(px - start_xy[0], py - start_xy[1]),
                              (px, py)))
            cands.sort()
            for _, cand in cands:
                tried += 1
                res = self.plan_to(cand[0], cand[1], start=start_xy)
                if res.ok:
                    res.goal_kind = "object"
                    res.target = {"id": obj.id, "kind": obj.kind,
                                  "center": [round(obj.center[0], 2),
                                             round(obj.center[1], 2)]}
                    res.standoff_xy = cand
                    res.stats["standoff_radius_m"] = round(radius, 3)
                    res.stats["object_circumscribed_radius_m"] = round(circum, 3)
                    res.stats["standoff_distance_to_center_m"] = round(
                        math.hypot(cand[0] - obj.center[0],
                                   cand[1] - obj.center[1]), 3)
                    res.stats["candidates_tried"] = tried
                    return res
                attempts.append({"standoff": [round(cand[0], 2),
                                              round(cand[1], 2)],
                                 "reason": res.reason})
        return PlanResult(False, reason="no_reachable_standoff", goal_kind="object",
                          target={"id": obj.id, "kind": obj.kind},
                          stats={"candidates_tried": tried,
                                 "attempts": attempts[:8],
                                 "object_circumscribed_radius_m": round(circum, 3)})

    # -- introspection ----------------------------------------------------
    def describe(self) -> dict[str, Any]:
        g = self.ensure_grid()
        return {
            "resolution_m": g.res, "width": g.width, "height": g.height,
            "origin": [round(g.origin[0], 2), round(g.origin[1], 2)],
            "inflation_m": g.inflation_m,
            "wall_bbox": (None if g.wall_bbox is None
                          else [round(v, 2) for v in g.wall_bbox]),
            "cells_total": int(g.width * g.height),
            "cells_known": int(g.known.sum()),
            "cells_unknown": int((~g.known).sum()),
            "cells_occupied": int(g.occupied.sum()),
            "cells_blocked": int(g.blocked.sum()),
            "cells_free": int((~g.blocked & g.known).sum()),
            "objects_confirmed": len(self._confirmed_objects()),
            "wall_segments": len(self._wall_segments()),
        }
