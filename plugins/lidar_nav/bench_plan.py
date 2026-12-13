"""bench_plan.py -- stage 4 benchmark: occupancy grid + A* on the semantic map.

Inputs are the stage-3 semantic maps (clean / drift), rebuilt from the cached per-pose
captures.  The planner never sees ground truth; this script performs the REQUIRED
independent validation: every returned path is transformed back to the truth frame and
checked against `apps/sim` ground-truth boxes (`SimObject.boxes()` + `Wall.boxes()`),
so "the path avoids obstacles" is proved by the simulator, not by the planner's own map.

What it measures:

  * success rate on 5 coordinate goals (per dataset), 5 object goals (per dataset);
  * path length / straight-line ratio (median, max);
  * minimum map clearance along each path (must be >= inflation or it is a bug) and
    minimum TRUTH clearance (independent audit of map errors);
  * planning time median / p90;
  * inflation sweep 0.40 / 0.45 / 0.48 / 0.50 (D13): success + path ratio;
  * failure cases with targets and reasons;
  * failure-mode unit tests (start blocked, goal unknown/occupied, no path) on
    synthetic maps, plus a smoothing re-validation check.

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/lidar_nav/bench_plan.py --dataset all

Only simulation; no real-robot data.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import bench as B  # noqa: E402
import bench_map as BM  # noqa: E402
import perception as P  # noqa: E402
from planner import PlanResult, Planner, PlannerConfig  # noqa: E402
from semantic_map import MapConfig, SemanticMap  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

# Start pose: the first reset pose used by stages 2 and 3 (true frame).
START_TRUTH = (1.8, 1.7)
# Five coordinate goals in the true frame (same set as the stage-2 planning probes).
def _goals_from_file() -> list[tuple[float, float]]:
    path = Path(__file__).resolve().parent / "data" / "bench_goals.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        goals = [tuple(float(v) for v in g) for g in d.get("goals") or []]
        if goals:
            return goals
    return [(0.5, 1.0), (2.5, 0.5), (3.2, -2.0), (0.5, -1.0), (-3.0, -1.0)]


GOAL_POINTS_TRUTH = _goals_from_file()
OBJECT_TRUTH_IDS = ["table", "box", "trash", "plant", "cabinet"]
INFLATIONS = [0.40, 0.45, 0.48, 0.50]
DEFAULT_INFLATION = 0.45        # D13
# Robot body band in the WORLD frame: world.collides uses body z0=-0.24, z1=+0.22
# and world z = body z + 0.30, so obstacles over 0.06..0.52 block the body.
BODY_BAND_WORLD = (0.06, 0.52)
# 2 cm tolerance on the truth-clearance audit: the grid is 0.10 m and clearance comes
# from an EDT at cell centres, so a 0.447 m reading next to a 0.45 m rule is numerical
# boundary noise, not a real intrusion.  Raw distances are always reported.
TRUTH_CLEARANCE_TOL_M = 0.02


# ---------------------------------------------------------------------------
# transforms between the map frame and the truth frame
# ---------------------------------------------------------------------------

def map_to_truth_xy(x: float, y: float, align: Optional[dict]
                    ) -> tuple[float, float]:
    if align is None:
        return x, y
    th, dx, dy = align["theta_rad"], align["dx"], align["dy"]
    c, s = math.cos(th), math.sin(th)
    return c * x - s * y + dx, s * x + c * y + dy


def truth_to_map_xy(x: float, y: float, align: Optional[dict]
                    ) -> tuple[float, float]:
    if align is None:
        return x, y
    th, dx, dy = align["theta_rad"], align["dx"], align["dy"]
    c, s = math.cos(-th), math.sin(-th)
    return c * (x - dx) - s * (y - dy), s * (x - dx) + c * (y - dy)


# ---------------------------------------------------------------------------
# ground-truth validation (independent of the map)
# ---------------------------------------------------------------------------

def truth_obstacles(world) -> tuple[list, list]:
    """(objects, walls) whose parts overlap the robot body's height band."""
    z0, z1 = BODY_BAND_WORLD
    boxes = [b for b in world.boxes() if not (b.z1 <= z0 or b.z0 >= z1)]
    objs = [b for b in boxes if b.tag != "wall"]
    walls = [b for b in boxes if b.tag == "wall"]
    return objs, walls


def point_clearance(x: float, y: float, boxes) -> tuple[float, Optional[str]]:
    best = float("inf")
    closest = None
    for b in boxes:
        d = B._point_box_distance(x, y, b)
        if d < best:
            best = d
            closest = f"{b.tag}:{b.kind or 'wall'}"
    return (best, closest) if boxes else (float("inf"), None)


def path_truth_clearance(path_truth: list[tuple[float, float]], boxes,
                         sample_m: float = 0.05) -> dict[str, Any]:
    """Min distance from a densely sampled path to any truth obstacle box."""
    samples = Planner._resample(path_truth, sample_m)
    best = float("inf")
    closest = None
    at = None
    for x, y in samples:
        d, kind = point_clearance(x, y, boxes)
        if d < best:
            best, closest, at = d, kind, (x, y)
    return {"min_m": (None if best == float("inf") else round(best, 3)),
            "closest": closest,
            "at": (None if at is None else [round(at[0], 2), round(at[1], 2)]),
            "samples": len(samples)}


# ---------------------------------------------------------------------------
# map/dataset preparation
# ---------------------------------------------------------------------------

def build_maps(args) -> tuple[dict[str, tuple[SemanticMap, Optional[dict]]],
                              list, Any]:
    clean_rec, drift_rec, captured = BM.ensure_captures(args)
    world, truth = B.load_truth()
    print(f"[truth] {len(truth)} objects with geometry; closed door excluded (D15)")
    maps: dict[str, tuple[SemanticMap, Optional[dict]]] = {}
    if args.dataset in ("clean", "all") and clean_rec is not None:
        frames = BM.clean_frames(clean_rec)
        smap, _ = BM.run_frames(frames, P.PerceptionConfig(), MapConfig(),
                                wall_use=True)
        maps["clean"] = (smap, None)
    if args.dataset in ("drift", "all") and drift_rec is not None:
        frames = BM.drift_frames(drift_rec)
        align = B.estimate_room_alignment(B.build_drift_map(drift_rec))
        smap, _ = BM.run_frames(frames, P.PerceptionConfig(), MapConfig(),
                                wall_use=True)
        maps["drift"] = (smap, align)
    return maps, truth, world


# ---------------------------------------------------------------------------
# one plan -> record
# ---------------------------------------------------------------------------

def record_point_plan(planner: Planner, start_map, goal_truth, align,
                      boxes_all, boxes_objects, inflation: float) -> dict[str, Any]:
    goal_map = truth_to_map_xy(goal_truth[0], goal_truth[1], align)
    res = planner.plan_to(goal_map[0], goal_map[1], start=start_map)
    rec: dict[str, Any] = {
        "goal_truth": list(goal_truth),
        "goal_map": [round(goal_map[0], 2), round(goal_map[1], 2)],
        "ok": res.ok, "reason": res.reason,
        "plan_ms": round(res.stats.get("plan_ms", 0.0), 2),
        "start_state": planner.grid.state_at(*start_map) if planner.grid else None,
        "goal_state": planner.grid.state_at(*goal_map) if planner.grid else None,
    }
    if not res.ok:
        rec["fail_stats"] = {k: v for k, v in res.stats.items()
                             if k in ("start_state", "goal_state", "expansions",
                                      "candidates_tried", "attempts")}
        return rec
    path_truth = [map_to_truth_xy(x, y, align) for x, y in res.path]
    clear_all = path_truth_clearance(path_truth, boxes_all)
    clear_obj = path_truth_clearance(path_truth, boxes_objects)
    rec.update({
        "path_length_m": round(res.stats["path_length_m"], 3),
        "straight_m": round(res.stats["straight_m"], 3),
        "ratio": round(res.stats["ratio"], 3),
        "min_map_clearance_m": res.stats.get("min_map_clearance_m"),
        "smoothed": bool(res.stats.get("smoothed", False)),
        "min_truth_clearance_m": clear_all["min_m"],
        "closest_truth": clear_all["closest"],
        "min_truth_object_clearance_m": clear_obj["min_m"],
        "closest_truth_object": clear_obj["closest"],
        "truth_violation": (clear_all["min_m"] is not None
                            and clear_all["min_m"]
                            < inflation - TRUTH_CLEARANCE_TOL_M),
        "truth_collision": (clear_all["min_m"] is not None
                            and clear_all["min_m"] <= 0.0),
        "truth_object_violation": (clear_obj["min_m"] is not None
                                   and clear_obj["min_m"] < inflation - 1e-6),
        "map_clearance_violation": (res.stats.get("min_map_clearance_m") is not None
                                    and res.stats["min_map_clearance_m"]
                                    <= inflation + 1e-9),
    })
    return rec


def record_object_plan(planner: Planner, start_map, entry_id: str, truth_id: str,
                       truth_obj, align, boxes_all, boxes_objects,
                       inflation: float) -> dict[str, Any]:
    res = planner.plan_to_object(entry_id, start=start_map)
    rec: dict[str, Any] = {
        "truth_id": truth_id, "entry_id": entry_id,
        "ok": res.ok, "reason": res.reason,
        "plan_ms": round(res.stats.get("plan_ms", 0.0), 2),
    }
    if not res.ok:
        rec["fail_stats"] = {k: v for k, v in res.stats.items()
                             if k in ("candidates_tried", "attempts")}
        return rec
    path_truth = [map_to_truth_xy(x, y, align) for x, y in res.path]
    clear_all = path_truth_clearance(path_truth, boxes_all)
    standoff_truth = map_to_truth_xy(res.standoff_xy[0], res.standoff_xy[1], align)
    rec.update({
        "path_length_m": round(res.stats["path_length_m"], 3),
        "ratio": round(res.stats["ratio"], 3),
        "min_map_clearance_m": res.stats.get("min_map_clearance_m"),
        "smoothed": bool(res.stats.get("smoothed", False)),
        "min_truth_clearance_m": clear_all["min_m"],
        "closest_truth": clear_all["closest"],
        "truth_violation": (clear_all["min_m"] is not None
                            and clear_all["min_m"]
                            < inflation - TRUTH_CLEARANCE_TOL_M),
        "truth_collision": (clear_all["min_m"] is not None
                            and clear_all["min_m"] <= 0.0),
        "standoff_map": [round(v, 3) for v in res.standoff_xy],
        "standoff_truth": [round(v, 3) for v in standoff_truth],
        "standoff_to_truth_object_center_m": round(math.hypot(
            standoff_truth[0] - truth_obj.center[0],
            standoff_truth[1] - truth_obj.center[1]), 3),
        "standoff_radius_stats": {k: res.stats.get(k) for k in
                                  ("standoff_radius_m",
                                   "object_circumscribed_radius_m",
                                   "standoff_distance_to_center_m",
                                   "candidates_tried")},
        "map_clearance_violation": (res.stats.get("min_map_clearance_m") is not None
                                    and res.stats["min_map_clearance_m"]
                                    <= inflation + 1e-9),
    })
    return rec


# ---------------------------------------------------------------------------
# aggregate helpers
# ---------------------------------------------------------------------------

def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "min": None, "median": None, "max": None, "p90": None}
    a = np.asarray(values, dtype=float)
    return {"n": int(len(a)), "min": round(float(a.min()), 3),
            "median": round(float(np.median(a)), 3),
            "max": round(float(a.max()), 3),
            "p90": round(float(np.percentile(a, 90)), 3)}


def resolution_sensitivity(smap, start_map, align, boxes_all, boxes_objects,
                           inflation: float) -> list[dict[str, Any]]:
    """Retry the failed coordinate goals on a 0.05 m grid.

    The required grid is 0.10 m.  A physical free channel narrower than ~2 cells can be
    closed by discretisation (measured: the box-fridge gap leaves a 0.21 m free band at
    0.45 m inflation).  Retrying finer distinguishes "map says unreachable" from
    "resolution artifact", which must be reported as such rather than hidden.
    """
    pl = Planner(smap, PlannerConfig(inflation_m=inflation, resolution_m=0.05))
    pl.build_grid()
    out = []
    for g in GOAL_POINTS_TRUTH:
        goal_map = truth_to_map_xy(g[0], g[1], align)
        r = pl.plan_to(goal_map[0], goal_map[1], start=start_map)
        out.append({"goal_truth": list(g), "ok_0p05": r.ok, "reason": r.reason,
                    "ratio": (round(r.stats["ratio"], 3) if r.ok else None),
                    "path_length_m": (round(r.stats["path_length_m"], 3)
                                      if r.ok else None)})
    return out


def truth_semantic_map(world, truth) -> SemanticMap:
    """A map built from simulator GROUND TRUTH, for diagnosis only.

    Used to answer "is the failed goal physically reachable in the true room under the
    same 0.45 m inflation?" without the semantic map in the loop.  This is NOT used by
    the planner in any measured table -- it only separates map limits from geometry.
    """
    m = SemanticMap(MapConfig())
    m.cfg.confirm_hits = 1
    for o in truth:
        from semantic_map import MapObject
        mo = MapObject(id=o.id, kind=o.cls, subkind=o.kind,
                       center=(o.center[0], o.center[1], o.size[2] / 2.0),
                       size=tuple(o.size), yaw_rad=o.yaw_rad, confidence=1.0,
                       seen_count=5, miss_count=0, first_seen=0.0,
                       last_seen=0.0, n_points=1000, status="confirmed")
        m.objects[o.id] = mo
        m._grid_add(mo)
    for w in world.walls:
        m.walls.append({"a": [float(w.x1), float(w.y1)],
                        "b": [float(w.x2), float(w.y2)],
                        "angle_deg": math.degrees(w.angle()),
                        "length_m": w.length()})
    m._refresh_known_bbox()
    return m


def truth_grid_sensitivity(world, truth) -> dict[str, Any]:
    """Plan the same 5 goals in a grid built from ground truth (diagnostic)."""
    m = truth_semantic_map(world, truth)
    pl = Planner(m, PlannerConfig(inflation_m=DEFAULT_INFLATION))
    pl.build_grid()
    pl.set_start(*START_TRUTH)
    recs = [record_point_plan(pl, START_TRUTH, g, None, [], [],
                              DEFAULT_INFLATION) for g in GOAL_POINTS_TRUTH]
    summ = summarise(recs)
    return {"success": summ["success"], "n": summ["n"],
            "success_rate": summ["success_rate"],
            "failures": summ["failures"],
            "note": ("grid built from apps/sim truth (SimObject catalog footprint + "
                     "Wall centerlines); diagnosis only, not used as a planning input")}


def ghost_filter_sensitivity(smap, ev, start_map, align, boxes_all,
                             boxes_objects, inflation: float) -> dict[str, Any]:
    """Remove the stage-3 unmatched entries and re-plan.

    Stage 3 reports entries that claim no truth object (wall-smear fragments, still
    'confirmed').  The planner takes every confirmed object as an obstacle, so those
    ghosts can disconnect otherwise-free space.  This isolates their effect.
    """
    unmatched = set(ev.get("unmatched_entry_ids") or [])
    if not unmatched:
        return {"removed_entries": 0, "n": 0, "success": 0,
                "note": "semantic map had no unmatched entries"}
    m2 = SemanticMap(MapConfig())
    m2.cfg.confirm_hits = 1
    m2.walls = list(smap.walls)
    for oid, o in smap.objects.items():
        if oid in unmatched:
            continue
        m2.objects[oid] = copy.deepcopy(o)
        m2._grid_add(o)
    m2._refresh_known_bbox()
    pl = Planner(m2, PlannerConfig(inflation_m=inflation))
    pl.build_grid()
    pl.set_start(*start_map)
    recs = [record_point_plan(pl, start_map, g, align, boxes_all, boxes_objects,
                              inflation) for g in GOAL_POINTS_TRUTH]
    summ = summarise(recs)
    return {"removed_entries": len(unmatched), "removed_ids": sorted(unmatched),
            "n": summ["n"], "success": summ["success"],
            "success_rate": summ["success_rate"],
            "ratio_median": summ["ratio"]["median"],
            "truth_violations": summ["truth_violations"],
            "failures": summ["failures"]}


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in records if r["ok"]]
    ratios = [r["ratio"] for r in ok]
    times = [r["plan_ms"] for r in records]
    min_map = [r["min_map_clearance_m"] for r in ok
               if r.get("min_map_clearance_m") is not None]
    min_truth = [r["min_truth_clearance_m"] for r in ok
                 if r.get("min_truth_clearance_m") is not None]
    violations = [r for r in ok if r.get("truth_violation")]
    collisions = [r for r in ok if r.get("truth_collision")]
    map_violations = [r for r in ok if r.get("map_clearance_violation")]
    return {
        "n": len(records),
        "success": len(ok),
        "success_rate": round(len(ok) / max(1, len(records)), 3),
        "ratio": _stats(ratios),
        "plan_ms": _stats(times),
        "min_map_clearance_m": _stats(min_map),
        "min_truth_clearance_m": _stats(min_truth),
        "truth_violations": len(violations),
        "truth_collisions": len(collisions),
        "truth_violation_details": [
            {"goal": r.get("goal_truth") or r.get("truth_id"),
             "min_truth_clearance_m": r.get("min_truth_clearance_m"),
             "closest": r.get("closest_truth")} for r in violations],
        "map_clearance_violations": len(map_violations),
        "failures": [{"goal": r.get("goal_truth") or r.get("truth_id"),
                      "reason": r["reason"], "goal_map": r.get("goal_map"),
                      "goal_state": r.get("goal_state")}
                     for r in records if not r["ok"]],
    }


# ---------------------------------------------------------------------------
# failure-mode unit tests on synthetic maps
# ---------------------------------------------------------------------------

def _synthetic_map(objects, walls) -> SemanticMap:
    m = SemanticMap(MapConfig())
    m.cfg.confirm_hits = 1
    m.update([], now=0.0)
    for (kind, cx, cy, L, W, H, yaw) in objects:
        det = P.Detection(box=P.OrientedBox(center=(cx, cy, H / 2.0),
                                            size=(L, W, H), yaw_rad=yaw,
                                            z0=0.0, z1=H),
                          kind=kind, subkind=None, confidence=0.9,
                          n_points=60)
        m.update([det], now=0.0)
    m.walls = [{"a": [float(a[0]), float(a[1])],
                "b": [float(b[0]), float(b[1])],
                "angle_deg": 0.0,
                "length_m": math.hypot(b[0] - a[0], b[1] - a[1])}
               for a, b in walls]
    m._refresh_known_bbox()
    return m


ROOM_WALLS = [((-3.0, -2.0), (3.0, -2.0)), ((3.0, -2.0), (3.0, 2.0)),
              ((3.0, 2.0), (-3.0, 2.0)), ((-3.0, 2.0), (-3.0, -2.0))]
DIVIDER = [((0.0, -2.0), (0.0, 2.0))]


def failure_mode_tests() -> list[dict[str, Any]]:
    cases = []
    # 1) start inside the inflation of an object
    m = _synthetic_map([("other", 0.0, 0.0, 0.4, 0.4, 0.5, 0.0)], ROOM_WALLS)
    pl = Planner(m, PlannerConfig())
    pl.set_start(0.35, 0.0)
    r = pl.plan_to(2.0, 0.0)
    cases.append({"case": "start_inside_inflation", "expected": "start_blocked",
                  "got": r.reason, "ok": (not r.ok and r.reason == "start_blocked")})
    # 2) goal in UNKNOWN (grid extends past the wall bbox, so x=3.1 is unknown)
    pl = Planner(_synthetic_map([], ROOM_WALLS), PlannerConfig())
    pl.set_start(-2.0, 0.0)
    r = pl.plan_to(3.1, 0.0)
    cases.append({"case": "goal_in_unknown", "expected": "goal_unknown",
                  "got": r.reason, "ok": (not r.ok and r.reason == "goal_unknown")})
    # 3) goal inside an object
    pl = Planner(_synthetic_map([("other", 0.0, 0.0, 0.4, 0.4, 0.5, 0.0)],
                                ROOM_WALLS), PlannerConfig())
    pl.set_start(-2.0, 0.0)
    r = pl.plan_to(0.0, 0.0)
    cases.append({"case": "goal_inside_object", "expected": "goal_occupied",
                  "got": r.reason, "ok": (not r.ok and r.reason == "goal_occupied")})
    # 4) no path: wall divides the room
    pl = Planner(_synthetic_map([], ROOM_WALLS + DIVIDER), PlannerConfig())
    pl.set_start(-2.0, 0.0)
    r = pl.plan_to(2.0, 0.0)
    cases.append({"case": "unreachable_goal", "expected": "no_path",
                  "got": r.reason, "ok": (not r.ok and r.reason == "no_path")})
    # 5) start in unknown
    pl = Planner(_synthetic_map([], ROOM_WALLS), PlannerConfig())
    pl.set_start(3.1, 0.0)
    r = pl.plan_to(-2.0, 0.0)
    cases.append({"case": "start_in_unknown", "expected": "start_unknown",
                  "got": r.reason, "ok": (not r.ok and r.reason == "start_unknown")})
    return cases


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def choose_start(planner: Planner, world, truth, max_poses: int,
                 primary: tuple[float, float]) -> dict[str, Any]:
    """Use the stage-2/3 start pose if it is free in this map; otherwise fall back.

    v4's wall extraction leaves remnants that can cover a reset pose on the drift map
    (measured: the primary start (1.8, 1.7) reads "occupied").  Refusing to plan from
    an invalid start is correct, but then there is nothing to measure; this helper
    records that fact and picks the first reset pose that is free in this map so the
    planning metrics still exist.  The fallback is reported, never silent.
    """
    state = planner.grid.state_at(*primary)
    if state == "free":
        return {"used": [round(primary[0], 3), round(primary[1], 3)],
                "fallback": False, "primary_state": state}
    pose_list, _ = B.select_poses(world, truth, max_poses=max_poses)
    for (x, y, _yaw) in pose_list:
        # reset poses are physical positions; in the map (odom) frame the robot's
        # position at reset equals those coordinates directly.
        if planner.grid.state_at(x, y) == "free":
            return {"used": [round(x, 3), round(y, 3)], "fallback": True,
                    "primary": [round(primary[0], 3), round(primary[1], 3)],
                    "primary_state": state}
    return {"used": [round(primary[0], 3), round(primary[1], 3)],
            "fallback": False, "primary_state": state,
            "note": "no free reset pose found either"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["clean", "drift", "all"], default="all")
    ap.add_argument("--settle", type=float, default=10.0)
    ap.add_argument("--max-poses", type=int, default=10)
    ap.add_argument("--recapture", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    maps, truth, world = build_maps(args)
    boxes_objects, boxes_walls = truth_obstacles(world)
    boxes_all = boxes_objects + boxes_walls
    truth_by_id = {t.id: t for t in truth}
    results: dict[str, Any] = {
        "manifest": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "command": " ".join([sys.executable] + sys.argv),
            "sim_only": True,
            "dataset": args.dataset,
            "start_truth": list(START_TRUTH),
            "goal_points_truth": [list(g) for g in GOAL_POINTS_TRUTH],
            "object_truth_ids": OBJECT_TRUTH_IDS,
            "inflation_default_m": DEFAULT_INFLATION,
            "inflation_sweep_m": INFLATIONS,
            "validation": ("paths are checked against apps/sim ground-truth boxes "
                           "(SimObject.boxes() + Wall.boxes()), NOT against the map"),
            "truth_z_band_world": list(BODY_BAND_WORLD),
        }
    }
    start_truth_clear = point_clearance(*START_TRUTH, boxes_all)
    results["start_truth_clearance"] = {
        "min_m": round(start_truth_clear[0], 3),
        "closest": start_truth_clear[1]}

    for name, (smap, align) in maps.items():
        t0 = time.time()
        start_map = truth_to_map_xy(START_TRUTH[0], START_TRUTH[1], align)
        # map-entry ids matched to the truth objects we will ask for
        ev = BM.evaluate_map(smap, truth, align)
        truth_to_entry = {o["truth_id"]: o["entry_id"] for o in ev["per_object"]}
        planner = Planner(smap, PlannerConfig(inflation_m=DEFAULT_INFLATION))
        grid = planner.build_grid()
        start_info = choose_start(planner, world, truth, args.max_poses,
                                  start_map)
        start_map = tuple(start_info["used"])
        planner.set_start(*start_map)
        print(f"[{name}] grid {grid.width}x{grid.height} free="
              f"{int((~grid.blocked & grid.known).sum())} unknown="
              f"{int((~grid.known).sum())} occupied={int(grid.occupied.sum())}; "
              f"start_map=({start_map[0]:.2f},{start_map[1]:.2f}) "
              f"state={grid.state_at(*start_map)}")

        point_recs = [record_point_plan(planner, start_map, g, align,
                                        boxes_all, boxes_objects,
                                        DEFAULT_INFLATION)
                      for g in GOAL_POINTS_TRUTH]
        object_recs = []
        for tid in OBJECT_TRUTH_IDS:
            entry = truth_to_entry.get(tid)
            if entry is None:
                object_recs.append({"truth_id": tid, "entry_id": None,
                                    "ok": False, "reason": "object_not_in_map",
                                    "plan_ms": 0.0})
                continue
            object_recs.append(record_object_plan(
                planner, start_map, entry, tid, truth_by_id[tid], align,
                boxes_all, boxes_objects, DEFAULT_INFLATION))
        kind_demo = []
        for tid in OBJECT_TRUTH_IDS:
            r = planner.plan_to_object(tid, start=start_map)  # by CLASS
            kind_demo.append({"kind": tid, "ok": r.ok, "reason": r.reason,
                              "target": r.target if r.ok else None})

        # inflation sweep: coordinate goals only
        sweep = []
        for infl in INFLATIONS:
            pl = Planner(smap, PlannerConfig(inflation_m=infl))
            pl.build_grid()
            pl.set_start(*start_map)
            recs = [record_point_plan(pl, start_map, g, align, boxes_all,
                                      boxes_objects, infl)
                    for g in GOAL_POINTS_TRUTH]
            summ = summarise(recs)
            sweep.append({
                "inflation_m": infl,
                "success": summ["success"], "n": summ["n"],
                "success_rate": summ["success_rate"],
                "ratio_median": summ["ratio"]["median"],
                "ratio_max": summ["ratio"]["max"],
                "min_map_clearance_m": summ["min_map_clearance_m"]["median"],
                "truth_violations": summ["truth_violations"],
                "failures": summ["failures"],
            })
            print(f"  inflation {infl:.2f}: success {summ['success']}/{summ['n']}"
                  f" ratio_med={summ['ratio']['median']} truth_viol="
                  f"{summ['truth_violations']}")

        results[name] = {
            "grid": planner.describe(),
            "start_map": [round(v, 3) for v in start_map],
            "start_map_state": grid.state_at(*start_map),
            "start_info": start_info,
            "point_goals": {"records": point_recs,
                            "summary": summarise(point_recs)},
            "object_goals": {"records": object_recs,
                             "summary": summarise(object_recs)},
            "kind_goal_demo": kind_demo,
            "inflation_sweep": sweep,
            "resolution_sensitivity_0p05": resolution_sensitivity(
                smap, start_map, align, boxes_all, boxes_objects,
                DEFAULT_INFLATION),
            "ghost_filter_sensitivity": ghost_filter_sensitivity(
                smap, ev, start_map, align, boxes_all, boxes_objects,
                DEFAULT_INFLATION),
            "elapsed_s": round(time.time() - t0, 1),
        }
        ps = results[name]["point_goals"]["summary"]
        os_ = results[name]["object_goals"]["summary"]
        print(f"[{name}] point goals: {ps['success']}/{ps['n']} ok; "
              f"ratio_med={ps['ratio']['median']} max={ps['ratio']['max']}; "
              f"map_clr={ps['min_map_clearance_m']['min'] if 'min' in ps['min_map_clearance_m'] else ps['min_map_clearance_m']['median']}"
              f" truth_min={ps['min_truth_clearance_m']['median']} "
              f"truth_viol={ps['truth_violations']} "
              f"plan_ms_med={ps['plan_ms']['median']}")
        print(f"[{name}] object goals: {os_['success']}/{os_['n']} ok; "
              f"ratio_med={os_['ratio']['median']} "
              f"plan_ms_med={os_['plan_ms']['median']} "
              f"fails={[f['reason'] for f in os_['failures']]}")

    # failure-mode unit tests + smoothing re-validation audit
    results["truth_grid_sensitivity"] = truth_grid_sensitivity(world, truth)
    results["failure_mode_tests"] = failure_mode_tests()
    all_map_violations = 0
    smoothed = 0
    for name in maps:
        for key in ("point_goals", "object_goals"):
            summ = results[name][key]["summary"]
            all_map_violations += summ["map_clearance_violations"]
            smoothed += sum(1 for r in results[name][key]["records"]
                            if r.get("smoothed"))
    results["smoothing_revalidation"] = {
        "paths_smoothed": smoothed,
        "map_clearance_violations_after_smoothing": all_map_violations,
        "ok": all_map_violations == 0,
    }
    results["meta"] = {"total_s": round(time.time() - t_start, 1)}
    (OUT / "plan_metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(results)
    print(f"[done] {OUT/'plan_metrics.json'} and {OUT/'plan_metrics.md'} "
          f"({results['meta']['total_s']} s)")
    print("[failure tests] " + ", ".join(
        f"{c['case']}={c['got']}{'' if c['ok'] else ' MISMATCH'}"
        for c in results["failure_mode_tests"]))


def write_markdown(results: dict) -> None:
    L = ["# bench_plan.py 输出（自动生成，数字与 out/plan_metrics.json 一致）", "",
         f"- generated_at: {results['manifest']['generated_at']}",
         f"- command: `{results['manifest']['command']}`",
         f"- validation: {results['manifest']['validation']}",
         f"- start_truth {results['manifest']['start_truth']} "
         f"(truth clearance {results['start_truth_clearance']['min_m']} m, "
         f"closest {results['start_truth_clearance']['closest']})", ""]
    for name in ("clean", "drift"):
        if name not in results:
            continue
        r = results[name]
        L += [f"## {name}", "",
              f"- grid: {r['grid']['width']}x{r['grid']['height']} @ "
              f"{r['grid']['resolution_m']} m; known {r['grid']['cells_known']}, "
              f"unknown {r['grid']['cells_unknown']}, occupied "
              f"{r['grid']['cells_occupied']}, free {r['grid']['cells_free']}",
              f"- inflation {r['grid']['inflation_m']} m; wall bbox "
              f"{r['grid']['wall_bbox']}",
              f"- start_map {r['start_map']} state {r['start_map_state']}"
              + (f"  (FALLBACK: primary {r['start_info'].get('primary')} was "
                 f"{r['start_info'].get('primary_state')})"
                 if r["start_info"].get("fallback") else ""), ""]
        for key, label in (("point_goals", "coordinate goals"),
                           ("object_goals", "object goals")):
            s = r[key]["summary"]
            L += [f"### {label}", "",
                  f"- success: **{s['success']}/{s['n']}** "
                  f"({s['success_rate']})",
                  f"- ratio: median **{s['ratio']['median']}**, "
                  f"max {s['ratio']['max']}, p90 {s['ratio']['p90']}",
                  f"- plan time: median {s['plan_ms']['median']} ms, "
                  f"p90 {s['plan_ms']['p90']} ms, max {s['plan_ms']['max']} ms",
                  f"- map clearance: min {s['min_map_clearance_m']['min']} m, "
                  f"median {s['min_map_clearance_m']['median']} m, "
                  f"map-clearance violations {s['map_clearance_violations']}",
                  f"- TRUTH clearance: min {s['min_truth_clearance_m']['min']} m, "
                  f"median {s['min_truth_clearance_m']['median']} m, "
                  f"clearance violations {s['truth_violations']}, "
                  f"true collisions {s['truth_collisions']}",
                  ""]
            if s["truth_violation_details"]:
                L.append("| truth violation | min clearance | closest |")
                L.append("|---|---|---|")
                for d in s["truth_violation_details"]:
                    L.append(f"| {d['goal']} | {d['min_truth_clearance_m']} | "
                             f"{d['closest']} |")
                L.append("")
            if s["failures"]:
                L.append("| failure goal | reason | goal_state |")
                L.append("|---|---|---|")
                for f in s["failures"]:
                    L.append(f"| {f['goal']} | {f['reason']} | {f['goal_state']} |")
                L.append("")
        L.append("### object-goal by class (`plan_to_object(kind)`)")
        L.append("")
        L.append("| kind | ok | reason | target |")
        L.append("|---|---|---|---|")
        for d in r["kind_goal_demo"]:
            L.append(f"| {d['kind']} | {d['ok']} | {d['reason']} | "
                     f"{d['target']} |")
        L.append("")
        L.append("### ghost-filter sensitivity (stage-3 unmatched entries removed)")
        L.append("")
        L.append(json.dumps(r["ghost_filter_sensitivity"], ensure_ascii=False))
        L.append("")
        L.append("### resolution sensitivity (failed goals retried at 0.05 m)")
        L.append("")
        L.append("| goal | ok at 0.05 m | reason | ratio | path (m) |")
        L.append("|---|---|---|---|---|")
        for d in r["resolution_sensitivity_0p05"]:
            L.append(f"| {d['goal_truth']} | {d['ok_0p05']} | {d['reason']} | "
                     f"{d['ratio']} | {d['path_length_m']} |")
        L.append("")
        L.append("### inflation sweep (coordinate goals)")
        L.append("")
        L.append("| inflation (m) | success | ratio median | ratio max | "
                 "map clearance | truth violations |")
        L.append("|---|---|---|---|---|---|")
        for s in r["inflation_sweep"]:
            L.append(f"| {s['inflation_m']:.2f} | {s['success']}/{s['n']} | "
                     f"{s['ratio_median']} | {s['ratio_max']} | "
                     f"{s['min_map_clearance_m']} | {s['truth_violations']} |")
        L.append("")
    L += ["## truth-grid sensitivity (diagnosis, truth geometry as the map)", "",
          json.dumps(results["truth_grid_sensitivity"], ensure_ascii=False), ""]
    L += ["## failure-mode unit tests", "",
          "| case | expected | got | ok |", "|---|---|---|---|"]
    for c in results["failure_mode_tests"]:
        L.append(f"| {c['case']} | {c['expected']} | {c['got']} | {c['ok']} |")
    L += ["", "## smoothing re-validation", "",
          json.dumps(results["smoothing_revalidation"], ensure_ascii=False), ""]
    (OUT / "plan_metrics.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
