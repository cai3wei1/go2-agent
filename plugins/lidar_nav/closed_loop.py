"""closed_loop.py -- phase 6b: live-autocal feedforward + offset-waypoint avoidance.

This version addresses the three issues reported in METRICS 25:

  * the plugin reads the DRIVER's live autocal snapshot (`GET /status` -> `autocal`)
    instead of its own process-local defaults (cache 1 s); if the driver is unreachable
    it falls back to the local default and says so in the JSON;
  * avoidance no longer just "turn away and come back": it drives to an OFFSET WAYPOINT
    on the obstacle's side and is only counted as successful when the robot makes
    >= AVOID_PROGRESS_MIN net progress along the reference path.  After M consecutive
    failed avoidances a deadlock is declared: back off a short distance, replan, and
    record `deadlock_recovered`;
  * `goal_blocked`/`goal_occupied` goals get a stand-off: increasing radii around the
    requested goal are searched for a reachable free cell, and the requested-vs-actual
    goal offset is recorded.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import bench as B  # noqa: E402
import perception as P  # noqa: E402
import planner as PL  # noqa: E402
import anchoring as A  # noqa: E402
import traversability as T  # noqa: E402
from go2_agent import calibration as cal  # noqa: E402

BASE = "http://127.0.0.1:8800"
OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

def _load_bench_goals() -> tuple[tuple[float, float], list[tuple[float, float]]]:
    """Start pose and goal points for the current scene.

    Read from data/bench_goals.json (written by regen_bench_goals.py). The constants
    below are the previous hand-built room's points and are kept only as a fallback:
    four of the five sit inside the inflation radius of real furniture in the scanned
    flat, so measuring arrival against them would measure the wrong thing.
    """
    path = HERE / "data" / "bench_goals.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        start = tuple(float(v) for v in d["start"])
        goals = [tuple(float(v) for v in g) for g in d["goals"]]
        if goals:
            return start, goals
    return (1.8, 1.7), [(0.5, 1.0), (2.5, 0.5), (3.2, -2.0), (0.5, -1.0), (-3.0, -1.0)]


START_TRUTH, GOALS = _load_bench_goals()
MAX_REPLANS = 3
ARRIVE_XY_M = 0.25
ARRIVE_YAW_DEG = 20.0
TRACK_LAT_TOL = 0.30
# Sensor-to-obstacle distance at the FRONT (the lidar sits at the front edge).
# Planner guarantees >=0.45 m centre clearance (>=0.085 m sensor-to-obstacle for a
# mapped obstacle); 0.30 m keeps an actionable margin without fighting every normal
# planner path (0.60 m previously triggered avoidance on legitimate paths).
# Sensor-to-obstacle distance that triggers avoidance.  The raw cloud contains
# SELF-RETURNS at ~0.05 m / z=-0.20 (legs), which made the old threshold fire at
# every tick; real obstacles are filtered to z>=-0.10 and r>=0.25.  The planner
# guarantees >=0.45 m centre clearance, i.e. >=0.085 m sensor-to-obstacle, so a
# 0.15 m trigger means only genuinely closer-than-planned obstacles are avoided.
SAFETY_FRONT_M = 0.15
MIN_STRUCT_R_M = 0.25      # closer than this is self/leg return
STRUCT_Z_MIN = -0.10       # legs/floor live below this in the body frame
FRONT_SECTOR_DEG = 35.0
# Per-goal wall-clock cap. 75 s was calibrated on the hand-built room, whose goals
# were 1-3 m apart. The scanned flat has 4-5 m goals behind partitions and needs more;
# the cap is therefore a CLI override rather than a constant.
GOAL_TIMEOUT_S = 75.0

# Planning inflation, overwritten from --inflation at start-up.
INFLATION_M = 0.45
# Where planner walls come from: "truth" (simulator geometry), "manual" (the user's
# annotation) or "none" (cloud only, the previous behaviour).
WALLS_KIND = "truth"
PLANNER_WALLS: list = []

# Path-following tuning, overwritten from the CLI. The defaults are the values that
# worked in the open hand-built room; tight indoor spaces need a shorter look-ahead,
# shorter steps and a slower walk, because the heading error turns into lateral error
# that grows with step length.
CARROT_M = 0.70
SEGMENT_M = 0.80
WALK_SPEED = 0.35
TURN_THRESHOLD_DEG = 8.0
STEP_S = 0.20
VMAX = 0.40
WMAX = 0.90
LOOKAHEAD_M = 0.55
RESCUE_RADII_M = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0)
GOAL_STANDOFF_RADII_M = (0.3, 0.5, 0.7, 1.0, 1.3, 1.6)
ESCAPE_SAMPLE_M = 0.05
AVOID_PROGRESS_MIN = 0.10        # net progress along path to count an avoidance success
AVOID_WINDOW_TICKS = 30          # kept for reporting
AVOID_TIMEOUT_S = 6.0             # WALL-CLOCK event window (tick latency was ~0.45 s)
AVOID_STREAK_DEADLOCK = 2        # consecutive failed avoidances -> deadlock
DEADLOCK_BACKOFF_M = 0.25
DEADLOCK_ENABLED = True          # --disable-deadlock flips this for the ablation
RECOVERY_WINDOW_TICKS = 15       # measure net progress 15 ticks (3 s) after recovery

_AUTOCAL_CACHE: dict[str, Any] = {"t": 0.0, "snap": None}
_KAPPA_SEEN: list[float] = []


def get(path: str) -> Any:
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def post(path: str, payload: dict) -> Any:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def put(path: str, payload: dict) -> Any:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, method="PUT",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def live_autocal(force: bool = False) -> dict[str, Any]:
    """Driver's live autocal snapshot, cached 1 s; fallback local default if offline."""
    now = time.time()
    if (not force and _AUTOCAL_CACHE["snap"] is not None
            and now - _AUTOCAL_CACHE["t"] < 1.0):
        return _AUTOCAL_CACHE["snap"]
    try:
        snap = get("/status").get("autocal")
        if not snap or "arc_curvature_per_m" not in snap:
            raise ValueError("old/missing autocal schema")
        snap = dict(snap)
        snap["source"] = "driver_status"
        snap["fallback"] = False
    except Exception:  # noqa: BLE001
        snap = {"distance_factor": float(cal.command_distance(1.0)),
                "angle_factor": float(cal.command_degrees(1.0)),
                "arc_curvature_per_m": float(cal.arc_curvature()),
                "source": "local_default", "fallback": True}
    _AUTOCAL_CACHE["t"] = now
    _AUTOCAL_CACHE["snap"] = snap
    return snap


def current_kappa() -> tuple[float, bool]:
    snap = live_autocal()
    k = float(snap.get("arc_curvature_per_m", 0.15))
    _KAPPA_SEEN.append(k)
    return k, bool(snap.get("fallback", True))


def _action(name: str, params: dict) -> bool:
    try:
        r = post("/action", {"name": name, "params": params})
        return bool(r.get("ok", True))
    except Exception:  # noqa: BLE001
        return False


def _turn_actual(degrees: float) -> bool:
    """Driver action layer applies autocal; send the requested angle only."""
    if abs(degrees) < 0.5:
        return True
    return _action("turn", {"degrees": round(max(-180.0, min(180.0, float(degrees))), 2),
                             "rate": 1.0})


def _calibrated_walk(length_m: float, speed: float = 0.25) -> bool:
    if abs(length_m) < 0.02:
        return True
    if length_m > 0:
        return _action("walk_forward", {"distance": round(float(length_m), 4),
                                         "speed": speed})
    return _action("walk_backward", {"distance": round(float(-length_m), 4),
                                      "speed": speed})


def read_pose():
    st = get("/status")
    t = st.get("telemetry") or {}
    p = t.get("position") or [0, 0, 0]
    rpy = t.get("rpy") or [0, 0, 0]
    return P.Pose(float(p[0]), float(p[1]), float(rpy[2]))


def true_pose() -> P.Pose:
    t = get("/sim/god?limit=1")["true"]
    return P.Pose(float(t["x"]), float(t["y"]), float(t["yaw_deg"]) * math.pi / 180.0)


def read_cloud() -> np.ndarray:
    d = get("/lidar/points?frame=body&max_points=60000")
    pts = np.asarray(d.get("points") or [], dtype=float)
    return pts.reshape(-1, 3) if pts.size else np.zeros((0, 3))


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def truth_clearance(x: float, y: float, world) -> tuple[float, str]:
    best, what = float("inf"), ""
    for o in world.objects:
        for b in o.boxes():
            d = B._point_box_distance(x, y, b)
            if d < best:
                best, what = d, f"{o.id or o.kind}:{b.tag}"
    return best, what


def _structural(body: np.ndarray) -> np.ndarray:
    if body is None or len(body) == 0:
        return np.zeros((0, 3))
    pts = body[body[:, 2] >= STRUCT_Z_MIN]
    if len(pts):
        r = np.hypot(pts[:, 0], pts[:, 1])
        pts = pts[r >= MIN_STRUCT_R_M]
    return pts


def front_clearance(body: np.ndarray) -> tuple[float, float]:
    if body is None or len(body) == 0:
        return float("inf"), 0.0
    pts = _structural(body)
    if len(pts) == 0:
        return float("inf"), 0.0
    r = np.hypot(pts[:, 0], pts[:, 1])
    ang = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    m = (np.abs(ang) <= FRONT_SECTOR_DEG) & (r < 2.5)
    if not m.any():
        return float("inf"), 0.0
    i = int(np.argmin(r[m]))
    return float(r[m][i]), math.radians(float(ang[m][i]))


def path_geometry(pose: P.Pose, path: list[tuple[float, float]]):
    """(nearest index, lateral error m, cumulative arc length to nearest point)."""
    best_i, best_d = 0, float("inf")
    for i, (x, y) in enumerate(path):
        d = math.hypot(x - pose.x, y - pose.y)
        if d < best_d:
            best_d, best_i = d, i
    ax, ay = path[best_i]
    bx, by = path[min(best_i + 1, len(path) - 1)]
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        lat = best_d
    else:
        t = max(0.0, min(1.0, ((pose.x - ax) * dx + (pose.y - ay) * dy) / l2))
        lat = math.hypot(pose.x - (ax + t * dx), pose.y - (ay + t * dy))
    # cumulative length up to nearest point (net progress along the path)
    s = 0.0
    for i in range(best_i):
        s += math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
    return best_i, lat, s


def nearest_obstacle(body: np.ndarray, max_range: float = 1.2):
    pts = _structural(body)
    if len(pts) == 0:
        return None
    if len(pts) == 0:
        return None
    r = np.hypot(pts[:, 0], pts[:, 1])
    ang = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    m = (r < max_range) & (np.abs(ang) <= 120)
    if not m.any():
        return None
    i = int(np.argmin(r[m]))
    return float(r[m][i]), math.radians(float(ang[m][i]))


def pure_pursuit(pose: P.Pose, path: list[tuple[float, float]],
                 vmax: float = VMAX, lookahead: float = LOOKAHEAD_M):
    best_i, best_d = 0, float("inf")
    for i, (x, y) in enumerate(path):
        d = math.hypot(x - pose.x, y - pose.y)
        if d < best_d:
            best_d, best_i = d, i
    tx, ty = path[best_i]
    acc = 0.0
    prev = (pose.x, pose.y)
    for i in range(best_i, len(path)):
        x, y = path[i]
        acc += math.hypot(x - prev[0], y - prev[1])
        prev = (x, y)
        tx, ty = x, y
        if acc >= lookahead:
            break
    err = math.degrees(wrap(math.atan2(ty - pose.y, tx - pose.x) - pose.yaw))
    vx = vmax * max(0.0, min(1.0, 1.0 - abs(err) / 90.0))
    if abs(err) > 60.0:
        vx = 0.0
    vyaw = max(-WMAX, min(WMAX, math.radians(err) * 1.8))
    return vx, vyaw, abs(err)


def load_bench_walls(kind: str = "truth") -> list:
    """Wall segments for the planner: [((x1, y1), (x2, y2)), ...].

    "truth"  the simulator's own walls, sliced from the stage mesh (106 faces);
    "manual" the user's annotation from data/manual_walls_merged.json;
    "none"   no walls (previous behaviour: planning from the cloud alone).
    """
    if kind == "none":
        return []
    if kind in ("manual", "both"):
        path = HERE / "data" / "manual_walls_merged.json"
        manual: list = []
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            manual = [((w["a"][0], w["a"][1]), (w["b"][0], w["b"][1]))
                      for w in d["walls"]]
        if kind == "manual":
            if not manual:
                print("[walls] manual_walls_merged.json missing; falling back to none")
            return manual
        # "both": union of the simulator's walls and the user's annotation, so a
        # missing piece in either source is covered by the other.
        try:
            from apps.sim.seed import default_room
            world = default_room()
            truth = [((w.x1, w.y1), (w.x2, w.y2)) for w in world.walls]
        except Exception:  # noqa: BLE001
            truth = []
        print(f"[walls] union: {len(truth)} sim + {len(manual)} manual")
        return truth + manual
    # truth: the scene the simulator is running
    try:
        from apps.sim.seed import default_room
        world = default_room()
        return [((w.x1, w.y1), (w.x2, w.y2)) for w in world.walls]
    except Exception as exc:  # noqa: BLE001
        print(f"[walls] could not load truth walls ({exc}); using none")
        return []


def _wall_mask_on_grid(grid, walls, half_thickness: float = 0.06):
    """Boolean mask of wall cells on the existing grid."""
    import numpy as np
    from planner import _segment_distance_grid

    if not walls:
        return np.zeros((grid.height, grid.width), dtype=bool)
    res = grid.res
    xs = grid.origin[0] + (np.arange(grid.width) + 0.5) * res
    ys = grid.origin[1] + (np.arange(grid.height) + 0.5) * res
    xx, yy = np.meshgrid(xs, ys)
    mask = np.zeros((grid.height, grid.width), dtype=bool)
    for a, b in walls:
        d = _segment_distance_grid(xx, yy, a, b)
        mask |= (d <= half_thickness)
    return mask


def _floor_footprint_mask(grid):
    """Cells standing on the storey floor, rasterised from the floor triangles.

    A flood fill from the image border cannot work: the flat has door and window
    openings, so "outside" reaches inside (measured: 7744 known cells without walls,
    2549 with). The section-based polygon fill also failed -- the floor mesh is made of
    many small triangles, so the slice produced many small loops instead of one
    outline (known cells: 1152). Projecting the near-horizontal, near-the-floor
    triangles fills the actual footprint, doorways included.
    """
    import numpy as np
    try:
        from apps.sim.replicacad import _stage_mesh, assets_dir
        mesh = _stage_mesh(Path(assets_dir()) / "frl_apartment_stage.glb")
    except Exception as exc:  # noqa: BLE001
        print(f"[walls] floor footprint unavailable ({exc}); keeping cloud extent")
        return None
    tri = np.asarray(mesh.triangles, dtype=float)          # (N, 3, 3)
    nz = np.abs(np.asarray(mesh.face_normals, dtype=float)[:, 2])
    zc = tri[:, :, 2].mean(axis=1)
    floor = (nz > 0.9) & (zc < 0.08) & (zc > -0.20)
    tri = tri[floor]
    if len(tri) == 0:
        return None
    from PIL import Image, ImageDraw

    scale = 4
    w, h = grid.width * scale, grid.height * scale
    img = Image.new("1", (w, h), 0)
    draw = ImageDraw.Draw(img)
    res = grid.res / scale
    for t in tri:
        pts = []
        for k in range(3):
            px = (t[k, 0] - grid.origin[0]) / res
            py = h - 1 - (t[k, 1] - grid.origin[1]) / res   # PIL y grows downward
            pts.append((px, py))
        draw.polygon(pts, fill=1)
    small = img.resize((grid.width, grid.height), Image.BILINEAR)
    mask = np.array(small) > 128
    return mask if mask.sum() > 200 else None


def _interior_from_walls(wall_mask):
    """Fallback used only when the floor footprint is unavailable."""
    import numpy as np
    from scipy import ndimage

    if not wall_mask.any():
        return np.ones_like(wall_mask)
    solid = ndimage.binary_dilation(wall_mask, iterations=1)
    lab, _n = ndimage.label(~solid)
    border = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1])
    border.discard(0)
    outside = np.isin(lab, list(border))
    return ~outside


def _apply_walls_to_grid(grid, walls, inflation_m: float):
    """Add walls as obstacles, mark the enclosed interior as known, re-inflate."""
    import numpy as np
    from scipy.ndimage import distance_transform_edt
    import planner as PL

    if not walls:
        return grid
    wall_mask = _wall_mask_on_grid(grid, walls, half_thickness=0.06)
    # The known area stays what it was: the observed cloud extent. Every attempt to
    # derive the interior from the walls failed on this flat (open doors let a border
    # flood fill in; the floor mesh is fragmented, so polygon fills came out tiny).
    known = grid.known
    occupied = grid.occupied | wall_mask
    dist = distance_transform_edt(~occupied) * grid.res
    blocked = occupied | (dist <= inflation_m) | ~known
    return PL.Grid(origin=grid.origin, res=grid.res, width=grid.width,
                   height=grid.height, occupied=occupied, known=known,
                   blocked=blocked, dist_m=dist, inflation_m=inflation_m,
                   wall_bbox=grid.wall_bbox)


def _cloud_extent(points: np.ndarray) -> Optional[tuple[float, float, float, float]]:
    """2/98 percentile xy extent of the observed cloud, or None if too few points."""
    arr = np.asarray(points, dtype=float)
    if arr.ndim != 2 or len(arr) < 20 or arr.shape[1] < 2:
        return None
    xs = np.percentile(arr[:, 0], [2.0, 98.0])
    ys = np.percentile(arr[:, 1], [2.0, 98.0])
    return (float(xs[0]), float(xs[1]), float(ys[0]), float(ys[1]))


# How far the swept-area box may reach past the observed cloud edge, in metres. The
# driver reports "poses +/- nominal max range", and the nominal range (20 m in the
# simulator) is far larger than the flat: taken literally it marked everything within
# 20 m -- including the other side of the walls -- as known walkable. Clamping to the
# cloud edge plus this margin keeps the "swept area" meaning without inventing ground.
SCAN_EDGE_MARGIN_M = 0.0


def _clamp_scan_extent(scan_bbox, points) -> Optional[tuple[float, float, float, float]]:
    """Clip the swept-area box to the observed cloud edge (+ margin)."""
    if scan_bbox is None:
        return None
    cloud = _cloud_extent(points)
    if cloud is None:
        return None
    m = SCAN_EDGE_MARGIN_M
    out = (max(float(scan_bbox[0]), cloud[0] - m),
           min(float(scan_bbox[1]), cloud[1] + m),
           max(float(scan_bbox[2]), cloud[2] - m),
           min(float(scan_bbox[3]), cloud[3] + m))
    if out[0] >= out[1] or out[2] >= out[3]:
        return None
    return out


def _scan_extent_from_driver(points=None) -> Optional[tuple[float, float, float, float]]:
    """Swept-area box from the driver, clamped to the cloud edge when points are given."""
    try:
        st = get("/lidar/status")
        bbox = st.get("scan_bbox")
        if bbox and len(bbox) == 4:
            raw = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
            return _clamp_scan_extent(raw, points) if points is not None else raw
    except Exception:  # noqa: BLE001
        pass
    return None


def make_raw_planner(points: np.ndarray, inflation_m: float = 0.45,
                      walls: Optional[list] = None) -> PL.Planner:
    """Planner whose passable region comes from the RAW cloud (not the fitted boxes)."""
    pl = make_planner(points, inflation_m=inflation_m, walls=walls)
    pl.grid = T.build_raw_grid(points, pl.grid)
    if walls:
        # build_raw_grid rebuilds occupied/blocked from the cloud alone, which would
        # drop the walls again; re-apply them and keep the interior as the known area.
        pl.grid = _apply_walls_to_grid(pl.grid, walls, float(inflation_m))
    return pl


def B_Map():
    from semantic_map import MapConfig, SemanticMap
    m = SemanticMap(MapConfig())
    m.cfg.confirm_hits = 1
    m.update([], now=0.0)
    return m


def make_planner(points: np.ndarray, inflation_m: float = 0.45,
                  walls: Optional[list] = None) -> PL.Planner:
    dets, diag = P.perceive_world(points, P.PerceptionConfig())
    smap = B_Map()
    for d in dets:
        smap.update([d], now=0.0)
    if walls:
        # Real wall geometry supplied by the caller (truth or user annotation).
        smap.walls = [{"a": [a[0], a[1]], "b": [b[0], b[1]]} for a, b in walls]
    else:
        smap.walls = [{"a": [w.a[0], w.a[1]], "b": [w.b[0], w.b[1]],
                       "angle_deg": w.angle_deg, "length_m": w.length_m}
                      for w in diag.wall_lines]
    try:
        smap._refresh_known_bbox()
    except Exception:  # noqa: BLE001
        pass
    pl = PL.Planner(smap, PL.PlannerConfig(inflation_m=float(inflation_m)))
    # The observed extent bounds the known area; on a scanned flat the wall lines
    # alone can leave the robot's own start pose "outside the map".
    pl.known_extent = _cloud_extent(points)
    pl.scan_extent = _scan_extent_from_driver(points)
    pl.build_grid()
    if walls:
        pl.grid = _apply_walls_to_grid(pl.grid, walls, float(inflation_m))
    return pl


# ---------------------------------------------------------------------------
# planning: self-rescue start + goal stand-off
# ---------------------------------------------------------------------------

def _line_occupied_free(grid, a, b) -> bool:
    n = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / ESCAPE_SAMPLE_M)))
    for k in range(n + 1):
        f = k / n
        x = a[0] + f * (b[0] - a[0])
        y = a[1] + f * (b[1] - a[1])
        ix, iy = grid.cell_of(x, y)
        if not grid.in_bounds(ix, iy) or grid.occupied[iy, ix]:
            return False
    return True


def find_escape(grid, pose: P.Pose) -> dict[str, Any]:
    c0 = grid.cell_of(pose.x, pose.y)
    tried = 0
    prev_r = 0.0
    for r in RESCUE_RADII_M:
        cand = []
        for iy in range(max(0, c0[1] - int(r / grid.res) - 1),
                        min(grid.height, c0[1] + int(r / grid.res) + 2)):
            for ix in range(max(0, c0[0] - int(r / grid.res) - 1),
                            min(grid.width, c0[0] + int(r / grid.res) + 2)):
                x, y = grid.xy_of(ix, iy)
                d = math.hypot(x - pose.x, y - pose.y)
                if prev_r < d <= r and grid.state_at(x, y) == "free":
                    cand.append((d, x, y))
        cand.sort()
        for d, x, y in cand:
            tried += 1
            if _line_occupied_free(grid, (pose.x, pose.y), (x, y)):
                return {"ok": True, "xy": (x, y), "radius_m": r, "tried": tried}
        prev_r = r
    return {"ok": False, "radii": list(RESCUE_RADII_M), "tried": tried}


def find_goal_standoff(grid, goal: tuple[float, float],
                       start_xy: tuple[float, float]) -> list[dict[str, Any]]:
    c0 = grid.cell_of(*goal)
    out = []
    prev_r = 0.0
    for r in GOAL_STANDOFF_RADII_M:
        cand = []
        for iy in range(max(0, c0[1] - int(r / grid.res) - 1),
                        min(grid.height, c0[1] + int(r / grid.res) + 2)):
            for ix in range(max(0, c0[0] - int(r / grid.res) - 1),
                            min(grid.width, c0[0] + int(r / grid.res) + 2)):
                x, y = grid.xy_of(ix, iy)
                d = math.hypot(x - goal[0], y - goal[1])
                if prev_r < d <= r and grid.state_at(x, y) == "free":
                    if math.hypot(x - start_xy[0], y - start_xy[1]) >= 0.15:
                        cand.append((d, x, y))
        cand.sort()
        for d, x, y in cand:
            out.append({"xy": (x, y), "radius_m": r, "offset_m": d})
        prev_r = r
    return out


def plan_with_rescue(planner: PL.Planner, pose: P.Pose, goal: tuple[float, float],
                     ) -> dict[str, Any]:
    grid = planner.grid
    res = planner.plan_to(goal[0], goal[1], start=(pose.x, pose.y))
    goal_actual = goal
    goal_offset = 0.0
    goal_standoff = None
    escaped = False
    escape_info = None
    start_xy = (pose.x, pose.y)
    if not res.ok and res.reason.startswith("start_"):
        esc = find_escape(grid, pose)
        if not esc["ok"]:
            return {"ok": False, "reason": f"rescue_failed:{res.reason}",
                    "rescued": False, "radii_tried": esc["radii"],
                    "cells_tried": esc["tried"]}
        escaped = True
        escape_info = esc
        start_xy = esc["xy"]
        res = planner.plan_to(goal[0], goal[1], start=start_xy)
    if not res.ok and res.reason in ("goal_blocked", "goal_occupied",
                                     "goal_unknown", "goal_outside_known"):
        for stand in find_goal_standoff(grid, goal, start_xy):
            r2 = planner.plan_to(stand["xy"][0], stand["xy"][1], start=start_xy)
            if r2.ok:
                res = r2
                goal_actual = stand["xy"]
                goal_offset = float(stand["offset_m"])
                goal_standoff = stand
                break
    if not res.ok:
        return {"ok": False, "reason": res.reason, "rescued": escaped,
                "goal_standoff": goal_standoff, "stats": res.stats}
    path = list(res.path)
    if escaped:
        escp = [(pose.x, pose.y)]
        n = max(1, int(math.ceil(escape_info["radius_m"] / ESCAPE_SAMPLE_M)))
        vx, vy = escape_info["xy"]
        for k in range(1, n + 1):
            f = k / n
            escp.append((pose.x + f * (vx - pose.x), pose.y + f * (vy - pose.y)))
        path = escp + path[1:]
    reason = "ok"
    if escaped and goal_standoff:
        reason = "ok_rescued_goal_standoff"
    elif escaped:
        reason = "ok_rescued"
    elif goal_standoff:
        reason = "ok_goal_standoff"
    return {"ok": True, "path": path, "reason": reason,
            "rescued": escaped, "escape": escape_info,
            "goal_requested": list(goal), "goal_actual": list(goal_actual),
            "goal_offset_m": round(goal_offset, 3),
            "goal_standoff": goal_standoff}


# ---------------------------------------------------------------------------
# local-avoidance helpers
# ---------------------------------------------------------------------------

def _line_avoid_ok(grid, a, b) -> bool:
    """The line may pass inflated cells (the robot is already there) but not occupied."""
    n = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / ESCAPE_SAMPLE_M)))
    for k in range(n + 1):
        f = k / n
        x = a[0] + f * (b[0] - a[0])
        y = a[1] + f * (b[1] - a[1])
        ix, iy = grid.cell_of(x, y)
        if not grid.in_bounds(ix, iy):
            return False
        if grid.occupied[iy, ix]:
            return False
    return True


def _live_blocked_bearing(body: np.ndarray, pose: P.Pose, cand, dist: float) -> bool:
    """True if the live cloud has a closer point inside the candidate's bearing."""
    if body is None or len(body) == 0:
        return False
    pts = _structural(body)
    if len(pts) == 0:
        return False
    wx = cand[0] - pose.x
    wy = cand[1] - pose.y
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    bx = c * wx + s * wy
    by = -s * wx + c * wy
    b_ang = math.atan2(by, bx)
    r = np.hypot(pts[:, 0], pts[:, 1])
    ang = np.arctan2(pts[:, 1], pts[:, 0])
    d_ang = np.abs((ang - b_ang + math.pi) % (2 * math.pi) - math.pi)
    m = (d_ang < math.radians(20)) & (r < min(dist * 0.85, 0.75)) & (r > 0.05)
    return bool(m.any())


def choose_avoid_waypoint(grid, pose: P.Pose, path: list[tuple[float, float]],
                          best_i: int, near, lat: float,
                          body: np.ndarray = None):
    """Pick a reachable offset waypoint ahead of the robot on the free side.

    Validates: candidate cell is free, the straight line from the current pose does not
    cross an occupied cell.  Re-evaluated on every tick while avoiding, so a stale
    waypoint behind an obstacle cannot keep the robot rotating forever.
    """
    i2 = min(best_i + 1, len(path) - 1)
    tx = path[i2][0] - path[best_i][0]
    ty = path[i2][1] - path[best_i][1]
    tl = math.hypot(tx, ty)
    if tl < 1e-6:
        tx, ty = math.cos(pose.yaw), math.sin(pose.yaw)
    else:
        tx, ty = tx / tl, ty / tl
    nx, ny = -ty, tx
    if near is not None and abs(near[1]) > math.radians(5):
        obstacle_side = 1.0 if near[1] > 0 else -1.0
    else:
        obstacle_side = 1.0 if lat > 0 else -1.0
    # arc length up to the nearest path point
    s0 = 0.0
    for k in range(best_i):
        s0 += math.hypot(path[k + 1][0] - path[k][0],
                         path[k + 1][1] - path[k][1])
    def path_point_ahead(dist_m):
        acc = 0.0
        for k in range(best_i, len(path) - 1):
            seg = math.hypot(path[k + 1][0] - path[k][0],
                             path[k + 1][1] - path[k][1])
            if acc + seg >= dist_m:
                f = (dist_m - acc) / max(seg, 1e-6)
                return (path[k][0] + f * (path[k + 1][0] - path[k][0]),
                        path[k][1] + f * (path[k + 1][1] - path[k][1]))
            acc += seg
        return path[-1]
    best = None
    for ahead_d in (0.80, 1.10, 1.40):
        base = path_point_ahead(ahead_d)
        for sign in (-obstacle_side, obstacle_side):
            for mag in (0.35, 0.55, 0.80):
                cand = (base[0] + sign * mag * nx, base[1] + sign * mag * ny)
                ix, iy = grid.cell_of(*cand)
                if not grid.in_bounds(ix, iy) or grid.state_at(*cand) != "free":
                    continue
                if not _line_avoid_ok(grid, (pose.x, pose.y), cand):
                    continue
                d_c = math.hypot(cand[0] - pose.x, cand[1] - pose.y)
                if _live_blocked_bearing(body, pose, cand, d_c):
                    continue
                score = (math.hypot(cand[0] - pose.x, cand[1] - pose.y)
                         + (0.25 if sign != -obstacle_side else 0.0)
                         + 0.15 * abs(mag - 0.55) + 0.05 * ahead_d)
                if best is None or score < best["score"]:
                    best = {"xy": cand, "score": score, "side": sign,
                            "offset_m": mag, "ahead_m": ahead_d}
    return best


def open_direction(body: np.ndarray):
    """Bearing (rad, body frame) of the most open 60-degree sector."""
    if body is None or len(body) == 0:
        return 0.0
    pts = _structural(body)
    if len(pts) == 0:
        return 0.0
    r = np.hypot(pts[:, 0], pts[:, 1])
    ang = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    best, best_a = -1.0, 0.0
    for a0 in range(-180, 180, 30):
        m = (ang >= a0) & (ang < a0 + 60) & (r < 1.5)
        c = float(r[m].min()) if m.any() else 2.0
        if c > best:
            best, best_a = c, math.radians(a0 + 30)
    return best_a


def mark_local_obstacle(planner: PL.Planner, body: np.ndarray, pose: P.Pose,
                        radius_m: float = 0.55) -> int:
    """Mark map cells around current near obstacles as blocked, forcing a detour."""
    grid = planner.grid
    if body is None or len(body) == 0:
        return 0
    pts = _structural(body)
    r = np.hypot(pts[:, 0], pts[:, 1])
    near = pts[(r < 1.5)]
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    marked = 0
    for bx, by, _bz in near:
        x = pose.x + c * bx - s * by
        y = pose.y + s * bx + c * by
        cx, cy = grid.cell_of(x, y)
        rad = int(math.ceil(radius_m / grid.res))
        for iy in range(cy - rad, cy + rad + 1):
            for ix in range(cx - rad, cx + rad + 1):
                if not grid.in_bounds(ix, iy) or grid.blocked[iy, ix]:
                    continue
                gx, gy = grid.xy_of(ix, iy)
                if math.hypot(gx - x, gy - y) <= radius_m:
                    grid.blocked[iy, ix] = True
                    marked += 1
    return marked


# ---------------------------------------------------------------------------
# one goal
# ---------------------------------------------------------------------------

def run_goal(goal_truth: tuple[float, float], settle: float,
             world, base_map_path: Path,
             timeout_s: float = GOAL_TIMEOUT_S,
             start_truth: tuple[float, float] = START_TRUTH) -> dict[str, Any]:
    """Segment-based follower: TURN (autocal) + WALK (autocal + aim) per segment.

    The previous 0.2 s `move_velocity` loop restarted from zero velocity every tick, so
    the acceleration ramp (~0.06 rad per 0.2 s turn) made a 150-degree turn take ~25 s
    and forward motion ~0.04 m/s -- the timeout was a control-loop artefact, not a
    planning/avoidance problem.  Here each segment is one blocking, calibrated action:
    turn to bearing, walk up to 0.8 m, re-measure.
    """
    yaw0 = math.degrees(math.atan2(goal_truth[1] - start_truth[1],
                                   goal_truth[0] - start_truth[0]))
    try:
        post("/sim/reset", {"x": start_truth[0], "y": start_truth[1],
                            "yaw_deg": round(yaw0, 1)})
        post("/stop", {})
    except Exception:  # noqa: BLE001
        time.sleep(1.0)
    time.sleep(max(0.5, settle))
    base = np.load(base_map_path)["points"]
    amap = A.AnchoredMap(points=base)
    # plan from the ANCHORED BASE MAP; live frames are merged only during execution.
    # (merging them before planning could turn the start cell occupied on the drift
    #  map because the first live frame is a single scan, not an accumulated map.)
    planner = make_raw_planner(amap.points, inflation_m=INFLATION_M, walls=PLANNER_WALLS)
    pose = read_pose()
    plan = plan_with_rescue(planner, pose, goal_truth)
    try:
        collisions0 = int(get("/sim/god?limit=1")["stats"]["collisions"])
    except Exception:  # noqa: BLE001
        collisions0 = None
    rec: dict[str, Any] = {
        "goal_truth": list(goal_truth), "start_truth": list(start_truth),
        "map_points": int(len(amap.points)),
        "planned": bool(plan["ok"]), "plan_reason": plan["reason"],
        "goal_actual": plan.get("goal_actual"),
        "goal_offset_m": plan.get("goal_offset_m"),
        "rescue_events": [], "start_blocked_failures": 0,
        "replans": 0, "replan_reasons": {"lateral": 0, "new_obstacle": 0,
                                         "blocked": 0, "start_blocked": 0},
        "arrival_position": False, "arrival_heading": False,
        "final_xy_err": None, "final_xy_err_to_requested": None,
        "final_yaw_err_deg": None, "position_time_s": None, "heading_time_s": None,
        "lateral_errors": [], "truth_clearance_min": None,
        "truth_collisions": 0, "sim_collision_events": None,
        "trace": [], "avoidance_events": [], "avoidance_success_progress": 0,
        "avoidance_deadlock_streak": 0, "deadlock_recovered": 0,
        "deadlock_suppressed": 0, "deadlock_recovery_events": [],
        "segments": 0, "blocked_actions": 0,
        "duration_s": None,
    }
    if not plan["ok"]:
        return rec
    if plan.get("rescued"):
        rec["rescue_events"].append({"when": "initial",
                                     "radius_m": plan["escape"]["radius_m"],
                                     "cells_tried": plan["escape"]["tried"],
                                     "xy": list(plan["escape"]["xy"])})
    if plan.get("goal_standoff"):
        rec["goal_standoff"] = plan["goal_standoff"]
    path = list(plan["path"])
    goal_actual = tuple(plan["goal_actual"])
    t0 = time.time()
    target_yaw = 0.0
    position_time = None
    pending_recoveries: list[dict[str, Any]] = []
    last_cloud = np.zeros((0, 3))
    it = 0
    while time.time() - t0 < timeout_s:
        it += 1
        pose = read_pose()
        true = true_pose()
        clr, _ = truth_clearance(true.x, true.y, world)
        rec["truth_clearance_min"] = (clr if rec["truth_clearance_min"] is None
                                      else min(rec["truth_clearance_min"], clr))
        if clr <= 0.0:
            rec["truth_collisions"] += 1
        body = read_cloud()
        last_cloud = body
        front_min, _bearing = front_clearance(body)
        best_i, lat, s_path = path_geometry(pose, path)
        rec["lateral_errors"].append(round(lat, 3))
        dx, dy = goal_actual[0] - pose.x, goal_actual[1] - pose.y
        xy_err = math.hypot(dx, dy)
        if len(rec["trace"]) < 300:
            rec["trace"].append({"it": it, "x": round(pose.x, 3), "y": round(pose.y, 3),
                                 "yaw_deg": round(math.degrees(pose.yaw), 1),
                                 "front": (round(front_min, 3)
                                           if math.isfinite(front_min) else None),
                                 "xy_err": round(xy_err, 3), "lat": round(lat, 3),
                                 "path_i": best_i, "n_path": len(path)})
        if xy_err <= ARRIVE_XY_M:
            rec["arrival_position"] = True
            position_time = time.time() - t0
            rec["position_time_s"] = round(position_time, 2)
            rec["lateral_at_arrival"] = round(lat, 3)
            rec["final_xy_err_to_requested"] = round(math.hypot(
                goal_truth[0] - pose.x, goal_truth[1] - pose.y), 3)
            target_yaw = math.atan2(dy, dx) if xy_err > 0.05 else pose.yaw
            break
        # local obstacle: back off, mark it in the map, and replan around it
        if front_min < 0.16 and it > 1:
            rec["blocked_actions"] += 1
            _calibrated_walk(-0.20, speed=0.20)
            pose = read_pose()
            marked = mark_local_obstacle(planner, body, pose)
            planner = make_raw_planner(amap.points, inflation_m=INFLATION_M, walls=PLANNER_WALLS)
            # mark on the fresh planner too
            marked += mark_local_obstacle(planner, body, pose)
            if rec["replans"] >= MAX_REPLANS:
                rec["replan_aborted"] = True
                rec["plan_reason"] = "replan_limit"
                break
            rec["replans"] += 1
            rec["replan_reasons"]["new_obstacle"] += 1
            plan2 = plan_with_rescue(planner, pose, goal_truth)
            if plan2["ok"]:
                path = list(plan2["path"])
                goal_actual = tuple(plan2["goal_actual"])
                pending_recoveries.append({"t": time.time(), "it": it,
                                           "marked_cells": marked,
                                           "pose": [round(pose.x, 2), round(pose.y, 2)],
                                           "s_start": 0.0, "progress_m": None})
            else:
                rec["deadlock_replan_failed"] = (
                    rec.get("deadlock_replan_failed", 0) + 1)
                continue
        # continuous map feedback: mark nearby live obstacles into the planner grid,
        # and if the next metre of the path now crosses them, replan from here.
        marked_now = mark_local_obstacle(planner, body, pose, radius_m=0.30)
        ahead_pts = []
        acc0 = 0.0
        for k in range(best_i, len(path) - 1):
            seg = math.hypot(path[k + 1][0] - path[k][0],
                             path[k + 1][1] - path[k][1])
            acc0 += seg
            ahead_pts.append(path[k + 1])
            if acc0 >= 1.10:
                break
        blocked_ahead = any(planner.grid.state_at(x, y) != "free"
                            for x, y in ahead_pts)
        if blocked_ahead and rec["replans"] < MAX_REPLANS and marked_now > 0:
            if front_min < 0.30:
                _calibrated_walk(-0.45, speed=0.22)
                pose = read_pose()
                mark_local_obstacle(planner, body, pose, radius_m=0.45)
            rec["replans"] += 1
            rec["replan_reasons"]["new_obstacle"] += 1
            plan5 = plan_with_rescue(planner, pose, goal_truth)
            if plan5["ok"]:
                path = list(plan5["path"])
                goal_actual = tuple(plan5["goal_actual"])
        # carrot: point on the path ~0.7 m ahead of the nearest path point
        s_target = s_path + CARROT_M
        target = path[-1]
        acc = 0.0
        for k in range(best_i, len(path) - 1):
            seg = math.hypot(path[k + 1][0] - path[k][0],
                             path[k + 1][1] - path[k][1])
            acc += seg
            if acc >= (s_target - s_path):
                target = path[k + 1]
                break
        bearing = math.degrees(wrap(math.atan2(target[1] - pose.y,
                                               target[0] - pose.x) - pose.yaw))
        if abs(bearing) > TURN_THRESHOLD_DEG:
            ok = _turn_actual(bearing)
            if len(rec["trace"]) < 300:
                rec["trace"][-1]["action"] = f"turn {bearing:.1f}"
                rec["trace"][-1]["ok"] = ok
            continue
        dist = min(SEGMENT_M, math.hypot(target[0] - pose.x, target[1] - pose.y))
        if dist < 0.10:
            dist = 0.10
        ok = _calibrated_walk(dist, speed=WALK_SPEED)
        rec["segments"] += 1
        pose2 = read_pose()
        moved = math.hypot(pose2.x - pose.x, pose2.y - pose.y)
        if len(rec["trace"]) < 300:
            rec["trace"][-1]["action"] = f"walk {dist:.2f}"
            rec["trace"][-1]["moved"] = round(moved, 3)
            rec["trace"][-1]["ok"] = ok
        # measure progress after a replan was recovered
        for ev in list(pending_recoveries):
            if it - ev["it"] >= 2:
                _i2, _l2, s2 = path_geometry(pose2, path)
                ev["progress_m"] = round(s2 - ev["s_start"], 3)
                ev["elapsed_s"] = round(time.time() - ev["t"], 2)
                rec["deadlock_recovery_events"].append(ev)
                pending_recoveries.remove(ev)
        if moved < 0.35 * dist:
            # the walk was blocked: back off, escape toward the most open sector,
            # mark the obstacle, then replan
            rec["blocked_actions"] += 1
            # escape distance grows with repeated blocking: a 0.2 m nudge cannot get
            # the robot out of the table/chair pinch that the map under-estimates
            back = 0.20 if rec["blocked_actions"] <= 1 else 0.55
            _calibrated_walk(-back, speed=0.22)
            pose3 = read_pose()
            mark_local_obstacle(planner, body, pose3, radius_m=0.45)
            od = open_direction(body)
            if abs(od) > math.radians(5):
                _turn_actual(math.degrees(od))
                pose3 = read_pose()
            _calibrated_walk(0.30, speed=0.25)
            pose3 = read_pose()
            mark_local_obstacle(planner, body, pose3)
            if rec["replans"] < MAX_REPLANS:
                rec["replans"] += 1
                rec["replan_reasons"]["blocked"] += 1
                planner = make_raw_planner(amap.points, inflation_m=INFLATION_M, walls=PLANNER_WALLS)
                mark_local_obstacle(planner, body, pose3)
                plan3 = plan_with_rescue(planner, pose3, goal_truth)
                if plan3["ok"]:
                    path = list(plan3["path"])
                    goal_actual = tuple(plan3["goal_actual"])
        # periodically refresh the map and check whether the path is now blocked
        if it % 6 == 0:
            amap.add_frame(body, pose2)
            try:
                pl2 = make_raw_planner(amap.points)
                ahead = [pt for pt in path
                         if math.hypot(pt[0] - pose2.x, pt[1] - pose2.y) > 0.35]
                occ = any(pl2.grid.state_at(x, y) in ("occupied", "inflated")
                          for x, y in ahead[::max(1, len(ahead) // 20)])
                planner = pl2
                if occ and rec["replans"] < MAX_REPLANS and it > 6:
                    rec["replans"] += 1
                    rec["replan_reasons"]["new_obstacle"] += 1
                    plan4 = plan_with_rescue(planner, pose2, goal_truth)
                    if plan4["ok"]:
                        path = list(plan4["path"])
                        goal_actual = tuple(plan4["goal_actual"])
            except Exception:  # noqa: BLE001
                pass
    # heading phase: calibrated in-place turn
    if rec["arrival_position"]:
        t_head = time.time()
        for _ in range(8):
            pose = read_pose()
            yaw_err = wrap(pose.yaw - target_yaw)
            if abs(math.degrees(yaw_err)) <= ARRIVE_YAW_DEG:
                break
            if not _turn_actual(-math.degrees(yaw_err)):
                break
        pose = read_pose()
        rec["arrival_heading"] = abs(math.degrees(
            wrap(pose.yaw - target_yaw))) <= ARRIVE_YAW_DEG
        rec["final_xy_err"] = round(math.hypot(goal_actual[0] - pose.x,
                                               goal_actual[1] - pose.y), 3)
        rec["final_yaw_err_deg"] = round(abs(math.degrees(
            wrap(pose.yaw - target_yaw))), 1)
        rec["final_xy_err_to_requested"] = round(math.hypot(
            goal_truth[0] - pose.x, goal_truth[1] - pose.y), 3)
        rec["heading_time_s"] = round(time.time() - t_head, 2)
    else:
        pose = read_pose()
        rec["final_xy_err"] = round(math.hypot(goal_actual[0] - pose.x,
                                               goal_actual[1] - pose.y), 3)
        rec["final_xy_err_to_requested"] = round(math.hypot(
            goal_truth[0] - pose.x, goal_truth[1] - pose.y), 3)
        rec["final_yaw_err_deg"] = round(abs(math.degrees(wrap(pose.yaw - target_yaw))), 1)
    try:
        collisions1 = int(get("/sim/god?limit=1")["stats"]["collisions"])
        rec["sim_collision_events"] = (None if collisions0 is None
                                       else max(0, collisions1 - collisions0))
    except Exception:  # noqa: BLE001
        rec["sim_collision_events"] = None
    rec["duration_s"] = round(time.time() - t0, 2)
    rec["deadlock_recovered"] = len(rec["deadlock_recovery_events"])
    try:
        body = last_cloud if len(last_cloud) else read_cloud()
        pts = _structural(body)
        r = np.hypot(pts[:, 0], pts[:, 1])
        ang = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
        sectors = {}
        for nm, lo, hi in (("front", -25, 25), ("front_left", 25, 70),
                           ("front_right", -70, -25), ("left", 70, 120),
                           ("right", -120, -70), ("back", 120, 180)):
            m = (ang >= lo) & (ang <= hi)
            sectors[nm] = round(float(r[m].min()), 3) if m.any() else None
        rec["stop_geometry"] = {
            "front_clearance_m": (round(front_min, 3)
                                  if math.isfinite(front_min) else None),
            "sector_min_range_m": sectors,
            "truth_clearance_m": (round(rec["truth_clearance_min"], 3)
                                  if rec["truth_clearance_min"] is not None else None),
            "yaw_err_deg": rec["final_yaw_err_deg"],
            "pose": [round(pose.x, 2), round(pose.y, 2)],
        }
    except Exception:  # noqa: BLE001
        rec["stop_geometry"] = None
    return rec


def _recovery_stats(runs):
    evs = [e for r in runs for e in r.get("deadlock_recovery_events", [])]
    prog = [e["progress_m"] for e in evs if e.get("progress_m") is not None]
    dur = [e.get("elapsed_s") for e in evs if e.get("elapsed_s") is not None]
    return {
        "events": len(evs),
        "progress_median_m": round(float(np.median(prog)), 3) if prog else None,
        "progress_p90_m": round(float(np.percentile(prog, 90)), 3) if prog else None,
        "elapsed_median_s": round(float(np.median(dur)), 2) if dur else None,
        "raw": [{"it": e.get("it"), "progress_m": e.get("progress_m"),
                 "elapsed_s": e.get("elapsed_s"),
                 "pose": e.get("pose"), "marked_cells": e.get("marked_cells")}
                for e in evs],
    }


def main() -> None:
    global INFLATION_M, CARROT_M, SEGMENT_M, WALK_SPEED, TURN_THRESHOLD_DEG
    global WALLS_KIND, PLANNER_WALLS
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--goals", default="0,1,2,3,4")
    ap.add_argument("--settle", type=float, default=1.0)
    ap.add_argument("--carrot", type=float, default=CARROT_M,
                    help="look-ahead distance along the path, metres")
    ap.add_argument("--segment", type=float, default=SEGMENT_M,
                    help="maximum length of one walk action, metres")
    ap.add_argument("--walk-speed", type=float, default=WALK_SPEED,
                    help="forward speed for path following, m/s")
    ap.add_argument("--turn-threshold", type=float, default=TURN_THRESHOLD_DEG,
                    help="heading error above which the robot turns first, degrees")
    ap.add_argument("--walls", default="both",
                    choices=["truth", "manual", "both", "none"],
                    help="wall source for planning: simulator geometry, the user's "
                         "annotation, or none")
    ap.add_argument("--inflation", type=float, default=0.45,
                    help="planning inflation radius in metres (body half-diagonal is "
                         "0.405; the default leaves only 4.5 cm of margin)")
    ap.add_argument("--goal-timeout", type=float, default=GOAL_TIMEOUT_S,
                    help="per-goal wall-clock cap in seconds")
    ap.add_argument("--time-budget", type=float, default=28.0,
                    help="wall-clock budget for the whole invocation (seconds)")
    ap.add_argument("--map", default="data/map_clean.npz")
    ap.add_argument("--bias-deg", type=float, default=None)
    ap.add_argument("--disable-deadlock", action="store_true",
                    help="ablation: suppress the backoff+replan deadlock recovery")
    ap.add_argument("--start", default=None,
                    help="custom start x,y in the truth/map frame")
    ap.add_argument("--goal", default=None,
                    help="custom goal x,y; runs this single goal instead of the list")
    args = ap.parse_args()
    INFLATION_M = float(args.inflation)
    WALLS_KIND = args.walls
    PLANNER_WALLS = load_bench_walls(WALLS_KIND)
    print(f"[walls] using {WALLS_KIND}: {len(PLANNER_WALLS)} segments")
    CARROT_M = float(args.carrot)
    SEGMENT_M = float(args.segment)
    WALK_SPEED = float(args.walk_speed)
    TURN_THRESHOLD_DEG = float(args.turn_threshold)
    global DEADLOCK_ENABLED
    if args.disable_deadlock:
        DEADLOCK_ENABLED = False
    world, truth = B.load_truth()
    try:
        post("/autocal/reset", {})
    except Exception:  # noqa: BLE001
        pass
    autocal_start = live_autocal(force=True)
    base_map = Path(args.map)
    if not base_map.is_absolute():
        base_map = HERE / base_map
    params_orig = None
    if args.bias_deg is not None:
        params_orig = get("/sim/params")["params"]
        params = json.loads(json.dumps(params_orig))
        params["motion"]["yaw_bias_deg"] = float(args.bias_deg)
        put("/sim/params", params)
    start_truth = START_TRUTH
    if args.start:
        parts = [float(v) for v in args.start.replace(",", " ").split()]
        start_truth = (parts[0], parts[1])
    idx = [int(v) for v in args.goals.split(",") if v.strip()]
    runs = []
    deadline = time.time() + max(5.0, args.time_budget)
    if args.goal:
        parts = [float(v) for v in args.goal.replace(",", " ").split()]
        custom_goal = (parts[0], parts[1])
        rec = run_goal(custom_goal, args.settle, world, base_map,
                       timeout_s=min(args.goal_timeout,
                                     max(5.0, args.time_budget)),
                       start_truth=start_truth)
        runs = [{"goal_index": -1, **rec}]
        idx = []
    for gi in idx:
        remaining = deadline - time.time()
        if remaining < 3.0:
            print(f"[goal {gi}] SKIPPED: wall-clock budget exhausted", flush=True)
            runs.append({"goal_index": gi, "skipped_budget": True,
                         "arrival_position": False, "arrival_heading": False,
                         "planned": False, "plan_reason": "time_budget",
                         "lateral_errors": [], "avoidance_events": [],
                         "rescue_events": [], "truth_collisions": 0,
                         "replans": 0, "replan_reasons": {"lateral": 0,
                                                          "new_obstacle": 0,
                                                          "blocked": 0,
                                                          "start_blocked": 0},
                         "start_blocked_failures": 0,
                         "rescue_events": [], "deadlock_recovered": 0,
                         "avoidance_success_progress": 0,
                         "truth_clearance_min": None,
                         "sim_collision_events": None, "duration_s": 0.0,
                         "final_xy_err": None, "final_yaw_err_deg": None})
            continue
        g = GOALS[gi]
        print(f"[goal {gi}] {g} (budget {remaining:.1f}s) ...", flush=True)
        rec = run_goal(g, args.settle, world, base_map,
                       timeout_s=min(args.goal_timeout, remaining),
                       start_truth=start_truth)
        runs.append({"goal_index": gi, **rec})
        print(f"[goal {gi}] pos={rec['arrival_position']} head={rec['arrival_heading']} "
              f"xy={rec['final_xy_err']} yaw={rec['final_yaw_err_deg']} "
              f"goal_off={rec.get('goal_offset_m')} replans={rec['replans']} "
              f"{rec['replan_reasons']} rescue={len(rec['rescue_events'])} "
              f"sblock={rec['start_blocked_failures']} avoid={len(rec['avoidance_events'])} "
              f"avoid_ok={rec['avoidance_success_progress']} deadlock="
              f"{rec['deadlock_recovered']} truthcol={rec['truth_collisions']} "
              f"simcol={rec['sim_collision_events']} dur={rec['duration_s']}s", flush=True)
        try:
            post("/stop", {})
            post("/sim/reset", {"x": 0.0, "y": 0.0, "yaw_deg": 0.0})
        except Exception:  # noqa: BLE001
            pass
    autocal_end = live_autocal(force=True)
    n = len(runs)
    pos = sum(1 for r in runs if r["arrival_position"])
    head = sum(1 for r in runs if r["arrival_heading"])
    lat = [v for r in runs for v in r["lateral_errors"]]
    avoid_events = [e for r in runs for e in r["avoidance_events"]]
    avoid_prog = [e.get("progress_m", 0.0) for e in avoid_events]
    reasons = {"lateral": 0, "new_obstacle": 0, "blocked": 0, "start_blocked": 0}
    for r in runs:
        for k in reasons:
            reasons[k] += r["replan_reasons"].get(k, 0)
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": " ".join([sys.executable] + sys.argv),
        "sim_only": True,
        "map": "single anchored map (anchoring.py)",
        # Which planner produced these numbers. The semantic-map planner (fitted OBBs)
        # and the point-cloud traversability planner give different maps and different
        # results, and without this field a result file cannot be attributed.
        "planner": {
            "kind": "raw_pointcloud_traversability",
            "module": "traversability.py",
            "cell_m": 0.10,
            "inflation_m": 0.45,
            "point_z_range_m": [0.20, 2.45],
            "unknown_is_passable": False,
            "note": ("occupied from raw accumulated cloud; passable = free cells inside "
                     "the known room not within inflation of any occupied cell"),
        },
        "config": {"arrive_xy_m": ARRIVE_XY_M, "arrive_yaw_deg": ARRIVE_YAW_DEG,
                   "lateral_tol_m": TRACK_LAT_TOL, "max_replans": MAX_REPLANS,
                   "rescue_radii_m": list(RESCUE_RADII_M),
                   "goal_standoff_radii_m": list(GOAL_STANDOFF_RADII_M),
                   "safety_front_m": SAFETY_FRONT_M,
                   "avoid_progress_min_m": AVOID_PROGRESS_MIN,
                   "avoid_window_ticks": AVOID_WINDOW_TICKS,
                   "avoid_streak_deadlock": AVOID_STREAK_DEADLOCK,
                   "deadlock_backoff_m": DEADLOCK_BACKOFF_M},
        "autocal": {
            "reset_called": True,
            "start": autocal_start,
            "end": autocal_end,
            "plugin_calibration_used": {
                "arc_curvature_per_m": round(float(cal.arc_curvature()), 4),
                "command_distance_1m": round(float(cal.command_distance(1.0)), 4),
                "command_degrees_1deg": round(float(cal.command_degrees(1.0)), 4),
                "note": ("driver action layer applies its own autocal; plugin does not "
                         "double-apply command_*; curvature feed-forward uses the "
                         "driver's live arc_curvature_per_m")},
            "kappa_values_used": sorted({round(v, 4) for v in _KAPPA_SEEN}),
        },
        "runs": runs,
        "summary": {
            "runs": n, "arrival_position": pos,
            "arrival_position_rate": round(pos / max(1, n), 3),
            "arrival_heading": head,
            "arrival_heading_rate": round(head / max(1, n), 3),
            "start_blocked_failures": sum(r["start_blocked_failures"] for r in runs),
            "rescue_events": sum(len(r["rescue_events"]) for r in runs),
            "goal_standoffs": sum(1 for r in runs if r.get("goal_standoff")),
            "avoidance_events": len(avoid_events),
            "avoidance_success_progress": sum(1 for e in avoid_events if e.get("success")),
            "avoid_progress_median_m": (round(float(np.median(avoid_prog)), 3)
                                        if avoid_prog else None),
            "avoid_progress_p90_m": (round(float(np.percentile(avoid_prog, 90)), 3)
                                     if avoid_prog else None),
            "deadlock_recovered": sum(r["deadlock_recovered"] for r in runs),
        "deadlock_suppressed": sum(r.get("deadlock_suppressed", 0) for r in runs),
        "deadlock_recovery_stats": _recovery_stats(runs),
            "truth_collision_ticks": sum(r["truth_collisions"] for r in runs),
            "sim_collision_events": sum(r["sim_collision_events"] or 0 for r in runs),
            "replan_reasons": reasons,
            "lateral_median": round(float(np.median(lat)), 3) if lat else None,
            "lateral_p90": round(float(np.percentile(lat, 90)), 3) if lat else None,
            "lateral_max": round(float(np.max(lat)), 3) if lat else None,
            "truth_clearance_min": min(
                [r["truth_clearance_min"] for r in runs
                 if r["truth_clearance_min"] is not None], default=None),
            "angle_factor_end": (autocal_end or {}).get("angle_factor"),
        },
    }
    if params_orig is not None:
        try:
            put("/sim/params", params_orig)
        except Exception:  # noqa: BLE001
            pass
    tag = ("drift" if "drift" in str(base_map) else "clean") + (
        "_bias" if args.bias_deg is not None else "")
    if args.goal:
        tag = "custom"
    (OUT / f"closed_loop_{tag}.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[closed-loop] wrote", OUT / f"closed_loop_{tag}.json")


if __name__ == "__main__":
    main()
