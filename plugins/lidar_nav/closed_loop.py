"""closed_loop.py -- phase 6: anchored map + tracking + replanning + local avoidance.

Fixes on top of the previous version (METRICS 23):
  1. SELF-RESCUE: a blocked/inflated start is NOT a failure any more.  The planner
     searches the nearest free grid cell with increasing radius (0.2, 0.4, ... 2.0 m),
     plans from that virtual start, and prepends a "escape to the virtual start" segment.
     It only fails if no free reachable cell is found within the cap, and then reports
     the radii and cells tried.  Hard acceptance: `start_blocked` failures == 0.
  2. TWO-STEP ARRIVAL: first reach the position tolerance (0.25 m), THEN rotate in place
     to the heading tolerance (20 deg).  Position-arrival and heading-arrival are
     reported separately; the thresholds are unchanged.
  3. LOCAL AVOIDANCE: reads the live cloud front sector every tick; if the front
     clearance is below the safety distance (or the lateral deviation exceeds the
     threshold) it slows / steers away from the near obstacle instead of pushing until
     the simulator safety layer stops the robot.  Triggers, positions, and success are
     recorded.

Run (sim 8800 must be up):
    myenv/bin/python plugins/lidar_nav/closed_loop.py --goals 0,1,2,3,4 --settle 2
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

BASE = "http://127.0.0.1:8800"
OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

START_TRUTH = (1.8, 1.7)
GOALS = [(0.5, 1.0), (2.5, 0.5), (3.2, -2.0), (0.5, -1.0), (-3.0, -1.0)]
MAX_REPLANS = 3
ARRIVE_XY_M = 0.25          # unchanged
ARRIVE_YAW_DEG = 20.0       # unchanged
TRACK_LAT_TOL = 0.30
SAFETY_FRONT_M = 0.60       # body half-diagonal 0.405 + 0.15 empirical margin
FRONT_SECTOR_DEG = 35.0
GOAL_TIMEOUT_S = 75.0
STEP_S = 0.20
VMAX = 0.40
WMAX = 0.90
LOOKAHEAD_M = 0.55
RESCUE_RADII_M = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0)
ESCAPE_SAMPLE_M = 0.05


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


def front_clearance(body: np.ndarray) -> tuple[float, float]:
    """(min range, bearing rad) of structural points inside the forward sector."""
    if body is None or len(body) == 0:
        return float("inf"), 0.0
    pts = body[body[:, 2] >= -0.20]          # drop floor layer
    if len(pts) == 0:
        return float("inf"), 0.0
    r = np.hypot(pts[:, 0], pts[:, 1])
    ang = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    m = (np.abs(ang) <= FRONT_SECTOR_DEG) & (r < 2.5)
    if not m.any():
        return float("inf"), 0.0
    i = int(np.argmin(r[m]))
    return float(r[m][i]), math.radians(float(ang[m][i]))


# ---------------------------------------------------------------------------
# self-rescue planning
# ---------------------------------------------------------------------------

def _line_occupied_free(grid, a: tuple[float, float], b: tuple[float, float]) -> bool:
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
    """Nearest free cell reachable by a straight occupied-free escape line."""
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
                return {"ok": True, "xy": (x, y), "radius_m": r, "tried": tried,
                        "dist_m": d}
        prev_r = r
    return {"ok": False, "radii": list(RESCUE_RADII_M), "tried": tried}


def plan_with_rescue(planner: PL.Planner, pose: P.Pose, goal: tuple[float, float],
                     ) -> dict[str, Any]:
    res = planner.plan_to(goal[0], goal[1], start=(pose.x, pose.y))
    if res.ok:
        return {"ok": True, "path": list(res.path), "reason": "ok",
                "rescued": False, "stats": res.stats}
    if res.reason not in ("start_occupied", "start_blocked", "start_unknown",
                          "start_outside_known"):
        return {"ok": False, "reason": res.reason, "rescued": False,
                "stats": res.stats}
    esc = find_escape(planner.grid, pose)
    if not esc["ok"]:
        return {"ok": False, "reason": f"rescue_failed:{res.reason}",
                "escaped": False, "radii_tried": esc["radii"],
                "cells_tried": esc["tried"], "rescued": False}
    vx, vy = esc["xy"]
    res2 = planner.plan_to(goal[0], goal[1], start=(vx, vy))
    if not res2.ok:
        return {"ok": False, "reason": f"rescue_plan_failed:{res2.reason}",
                "escaped": True, "rescue_xy": [vx, vy],
                "rescue_radius_m": esc["radius_m"], "cells_tried": esc["tried"],
                "rescued": False}
    # prepend the escape segment (current pose -> virtual free cell)
    esc_path = [ (pose.x, pose.y) ]
    n = max(1, int(math.ceil(esc["dist_m"] / ESCAPE_SAMPLE_M)))
    for k in range(1, n + 1):
        f = k / n
        esc_path.append((pose.x + f * (vx - pose.x), pose.y + f * (vy - pose.y)))
    full = esc_path + list(res2.path[1:] if res2.path else [])
    return {"ok": True, "path": full, "reason": "ok_rescued",
            "rescued": True, "rescue_xy": [vx, vy],
            "rescue_radius_m": esc["radius_m"],
            "cells_tried": esc["tried"], "stats": res2.stats}


# ---------------------------------------------------------------------------
# tracking helpers
# ---------------------------------------------------------------------------

def pure_pursuit(pose: P.Pose, path: list[tuple[float, float]],
                 vmax: float = VMAX) -> tuple[float, float, float, float]:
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
        if acc >= LOOKAHEAD_M:
            break
    err = math.degrees(wrap(math.atan2(ty - pose.y, tx - pose.x) - pose.yaw))
    vx = vmax * max(0.0, min(1.0, 1.0 - abs(err) / 90.0))
    if abs(err) > 60.0:
        vx = 0.0
    vyaw = max(-WMAX, min(WMAX, math.radians(err) * 1.8))
    return vx, vyaw, abs(err), best_i


def lateral_error(pose: P.Pose, path: list[tuple[float, float]]) -> float:
    best = float("inf")
    for i in range(len(path)):
        ax, ay = path[i]
        bx, by = path[min(i + 1, len(path) - 1)]
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            d = math.hypot(pose.x - ax, pose.y - ay)
        else:
            t = max(0.0, min(1.0, ((pose.x - ax) * dx + (pose.y - ay) * dy) / l2))
            d = math.hypot(pose.x - (ax + t * dx), pose.y - (ay + t * dy))
        best = min(best, d)
    return best


def B_Map():
    from semantic_map import MapConfig, SemanticMap
    m = SemanticMap(MapConfig())
    m.cfg.confirm_hits = 1
    m.update([], now=0.0)
    return m


def make_planner(points: np.ndarray) -> tuple[PL.Planner, Any]:
    dets, diag = P.perceive_world(points, P.PerceptionConfig())
    smap = B_Map()
    for d in dets:
        smap.update([d], now=0.0)
    smap.walls = [{"a": [w.a[0], w.a[1]], "b": [w.b[0], w.b[1]],
                   "angle_deg": w.angle_deg, "length_m": w.length_m}
                  for w in diag.wall_lines]
    try:
        smap._refresh_known_bbox()
    except Exception:  # noqa: BLE001
        pass
    pl = PL.Planner(smap, PL.PlannerConfig(inflation_m=0.45))
    pl.build_grid()
    return pl, smap


# ---------------------------------------------------------------------------
# one goal
# ---------------------------------------------------------------------------

def run_goal(goal_truth: tuple[float, float], settle: float,
             world, base_map_path: Path) -> dict[str, Any]:
    try:
        post("/sim/reset", {"x": START_TRUTH[0], "y": START_TRUTH[1], "yaw_deg": 0.0})
        post("/stop", {})
    except Exception:  # noqa: BLE001
        time.sleep(1.0)
    time.sleep(settle)
    base = np.load(base_map_path)["points"]
    amap = A.AnchoredMap(points=base)
    for _ in range(3):
        pose = read_pose()
        body = read_cloud()
        if len(body):
            amap.add_frame(body, pose)
        time.sleep(0.2)
    planner, _smap = make_planner(amap.points)
    pose = read_pose()
    plan = plan_with_rescue(planner, pose, goal_truth)
    try:
        collisions0 = int(get("/sim/god?limit=1")["stats"]["collisions"])
    except Exception:  # noqa: BLE001
        collisions0 = None

    rec: dict[str, Any] = {
        "goal_truth": list(goal_truth), "start_truth": list(START_TRUTH),
        "map_points": int(len(amap.points)),
        "anchoring": {"frames": amap.frames, "rejected": amap.rejected},
        "planned": bool(plan["ok"]), "plan_reason": plan["reason"],
        "rescued_initial": bool(plan.get("rescued")),
        "rescue_events": [], "start_blocked_failures": 0,
        "replans": 0, "replan_reasons": {"lateral": 0, "new_obstacle": 0,
                                         "blocked": 0, "start_blocked": 0},
        "arrival_position": False, "arrival_heading": False,
        "final_xy_err": None, "final_yaw_err_deg": None,
        "position_time_s": None, "heading_time_s": None,
        "lateral_errors": [], "truth_clearance_min": None,
        "truth_collisions": 0, "sim_collision_events": None,
        "avoidance_triggers": 0, "avoidance_events": [],
        "duration_s": None,
    }
    if not plan["ok"]:
        return rec
    if plan.get("rescued"):
        rec["rescue_events"].append({"when": "initial", "radius_m":
                                     plan.get("rescue_radius_m"),
                                     "cells_tried": plan.get("cells_tried"),
                                     "xy": plan.get("rescue_xy")})
    path = list(plan["path"])
    t0 = time.time()
    position_time = None
    phase = "position"
    target_yaw = 0.0
    tick = 0
    obstacle_streak = 0
    avoid: Optional[dict[str, Any]] = None
    last_cloud = np.zeros((0, 3))
    last_cloud_t = 0.0
    while time.time() - t0 < GOAL_TIMEOUT_S:
        pose = read_pose()
        true = true_pose()
        clr, _what = truth_clearance(true.x, true.y, world)
        rec["truth_clearance_min"] = (clr if rec["truth_clearance_min"] is None
                                      else min(rec["truth_clearance_min"], clr))
        if clr <= 0.0:
            rec["truth_collisions"] += 1
        # fresh cloud for the avoidance layer (also reused for map updates)
        if time.time() - last_cloud_t > 0.20:
            last_cloud = read_cloud()
            last_cloud_t = time.time()
        front_min, bearing = front_clearance(last_cloud)
        dx, dy = goal_truth[0] - pose.x, goal_truth[1] - pose.y
        xy_err = math.hypot(dx, dy)

        if phase == "position":
            lat = lateral_error(pose, path)
            rec["lateral_errors"].append(round(lat, 3))
            if xy_err <= ARRIVE_XY_M:
                phase = "heading"
                position_time = time.time() - t0
                rec["arrival_position"] = True
                rec["position_time_s"] = round(position_time, 2)
                rec["lateral_at_arrival"] = round(lat, 3)
                target_yaw = (math.atan2(dy, dx) if xy_err > 0.05
                              else pose.yaw)
                continue
            # local avoidance layer
            if avoid is not None and (front_min >= SAFETY_FRONT_M + 0.05
                                      or time.time() - avoid["t0"] > 2.5):
                avoid["success"] = bool(front_min >= SAFETY_FRONT_M + 0.05)
                avoid["duration_s"] = round(time.time() - avoid["t0"], 2)
                rec["avoidance_events"].append(avoid)
                avoid = None
            if avoid is None and (front_min < SAFETY_FRONT_M
                                  or lat > TRACK_LAT_TOL):
                rec["avoidance_triggers"] += 1
                avoid = {"t0": time.time(), "trigger_front_m": round(front_min, 3),
                         "trigger_lateral_m": round(lat, 3),
                         "pose": [round(pose.x, 2), round(pose.y, 2)],
                         "reason": ("front" if front_min < SAFETY_FRONT_M
                                    else "lateral"), "success": False}
            if avoid is not None:
                # steer away from the near obstacle: away from its bearing, or away
                # from the path side if the trigger was lateral deviation
                if abs(bearing) > math.radians(5):
                    steer = -1.0 if bearing > 0 else 1.0
                else:
                    steer = 1.0 if lat > 0 else -1.0
                vx = 0.0 if front_min < SAFETY_FRONT_M * 0.75 else 0.12
                vyaw = steer * WMAX
            else:
                vx, vyaw, head_err, _ = pure_pursuit(pose, path)
            # replanning triggers (never from a blocked start: self-rescue handles it)
            trigger = None
            if lat > TRACK_LAT_TOL and avoid is None:
                rec["replan_reasons"]["lateral"] += 1
                trigger = "lateral"
            if tick % 12 == 0 and tick > 0:
                body = last_cloud
                if len(body):
                    amap.add_frame(body, pose)
                    try:
                        pl2, _ = make_planner(amap.points)
                        ahead = [pt for pt in path
                                 if math.hypot(pt[0] - pose.x, pt[1] - pose.y) > 0.35]
                        occupied_ahead = any(
                            pl2.grid.state_at(x, y) in ("occupied", "inflated")
                            for x, y in ahead[::max(1, len(ahead) // 20)])
                        obstacle_streak = (obstacle_streak + 1) if occupied_ahead else 0
                        if obstacle_streak >= 2:
                            rec["replan_reasons"]["new_obstacle"] += 1
                            trigger = "new_obstacle"
                            obstacle_streak = 0
                        planner = pl2
                    except Exception:  # noqa: BLE001
                        pass
            if trigger is not None:
                if rec["replans"] >= MAX_REPLANS:
                    rec["replan_aborted"] = True
                    break
                rec["replans"] += 1
                plan2 = plan_with_rescue(planner, pose, goal_truth)
                if not plan2["ok"]:
                    rec["replan_reasons"]["blocked"] += 1
                    if "start_blocked" in str(plan2.get("reason", "")):
                        rec["replan_reasons"]["start_blocked"] += 1
                        rec["start_blocked_failures"] += 1
                    rec["plan_reason"] = f"replan_failed:{plan2.get('reason')}"
                    rec["replan_fail_radii"] = plan2.get("radii_tried")
                    rec["replan_fail_cells"] = plan2.get("cells_tried")
                    break
                if plan2.get("rescued"):
                    rec["rescue_events"].append({
                        "when": f"replan{rec['replans']}",
                        "radius_m": plan2.get("rescue_radius_m"),
                        "cells_tried": plan2.get("cells_tried"),
                        "xy": plan2.get("rescue_xy")})
                path = list(plan2["path"])
        else:  # heading phase: rotate in place, no translation
            yaw_err = wrap(pose.yaw - target_yaw)
            if abs(math.degrees(yaw_err)) <= ARRIVE_YAW_DEG:
                rec["arrival_heading"] = True
                rec["final_xy_err"] = round(xy_err, 3)
                rec["final_yaw_err_deg"] = round(abs(math.degrees(yaw_err)), 1)
                rec["heading_time_s"] = round(time.time() - t0 - position_time, 2)
                break
            vx = 0.0
            vyaw = max(-WMAX, min(WMAX, 1.5 * yaw_err))
            if front_min < 0.35:            # do not rotate into a close obstacle
                vyaw = 0.0
        try:
            post("/action", {"name": "move_velocity",
                             "params": {"vx": round(max(0.0, vx), 3), "vy": 0.0,
                                        "vyaw": round(vyaw, 3), "seconds": STEP_S}})
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
        tick += 1
    try:
        post("/stop", {})
    except Exception:  # noqa: BLE001
        pass
    if avoid is not None:
        avoid["success"] = False
        avoid["duration_s"] = round(time.time() - avoid["t0"], 2)
        rec["avoidance_events"].append(avoid)
    try:
        collisions1 = int(get("/sim/god?limit=1")["stats"]["collisions"])
        rec["sim_collision_events"] = (None if collisions0 is None
                                       else max(0, collisions1 - collisions0))
    except Exception:  # noqa: BLE001
        rec["sim_collision_events"] = None
    rec["duration_s"] = round(time.time() - t0, 2)
    if rec["final_xy_err"] is None:
        rec["final_xy_err"] = round(math.hypot(goal_truth[0] - pose.x,
                                               goal_truth[1] - pose.y), 3)
        rec["final_yaw_err_deg"] = round(abs(math.degrees(wrap(pose.yaw - target_yaw))), 1)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--goals", default="0,1,2,3,4")
    ap.add_argument("--settle", type=float, default=2.0)
    ap.add_argument("--map", default="data/map_clean.npz")
    ap.add_argument("--bias-deg", type=float, default=None)
    args = ap.parse_args()
    world, truth = B.load_truth()
    base_map = Path(args.map)
    if not base_map.is_absolute():
        base_map = HERE / base_map
    params_orig = None
    if args.bias_deg is not None:
        params_orig = get("/sim/params")["params"]
        params = json.loads(json.dumps(params_orig))
        params["motion"]["yaw_bias_deg"] = float(args.bias_deg)
        put("/sim/params", params)
    idx = [int(v) for v in args.goals.split(",") if v.strip()]
    runs = []
    for gi in idx:
        g = GOALS[gi]
        print(f"[goal {gi}] {g} ...", flush=True)
        rec = run_goal(g, args.settle, world, base_map)
        runs.append({"goal_index": gi, **rec})
        print(f"[goal {gi}] pos={rec['arrival_position']} head={rec['arrival_heading']} "
              f"xy={rec['final_xy_err']} yaw={rec['final_yaw_err_deg']} "
              f"replans={rec['replans']} reasons={rec['replan_reasons']} "
              f"rescue={len(rec['rescue_events'])} start_blocked="
              f"{rec['start_blocked_failures']} avoid={rec['avoidance_triggers']} "
              f"truth_col={rec['truth_collisions']} sim_col={rec['sim_collision_events']} "
              f"dur={rec['duration_s']}s", flush=True)
        try:
            post("/stop", {})
            post("/sim/reset", {"x": 0.0, "y": 0.0, "yaw_deg": 0.0})
        except Exception:  # noqa: BLE001
            pass
    n = len(runs)
    pos = sum(1 for r in runs if r["arrival_position"])
    head = sum(1 for r in runs if r["arrival_heading"])
    lat = [v for r in runs for v in r["lateral_errors"]]
    reasons = {"lateral": 0, "new_obstacle": 0, "blocked": 0, "start_blocked": 0}
    for r in runs:
        for k in reasons:
            reasons[k] += r["replan_reasons"].get(k, 0)
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": " ".join([sys.executable] + sys.argv),
        "sim_only": True,
        "map": "single anchored map (anchoring.py); no unanchored map used",
        "config": {"arrive_xy_m": ARRIVE_XY_M, "arrive_yaw_deg": ARRIVE_YAW_DEG,
                   "lateral_tol_m": TRACK_LAT_TOL, "max_replans": MAX_REPLANS,
                   "vmax": VMAX, "wmax": WMAX, "step_s": STEP_S,
                   "rescue_radii_m": list(RESCUE_RADII_M),
                   "safety_front_m": SAFETY_FRONT_M},
        "runs": runs,
        "summary": {
            "runs": n,
            "arrival_position": pos,
            "arrival_position_rate": round(pos / max(1, n), 3),
            "arrival_heading": head,
            "arrival_heading_rate": round(head / max(1, n), 3),
            "start_blocked_failures": sum(r["start_blocked_failures"] for r in runs),
            "rescue_events": sum(len(r["rescue_events"]) for r in runs),
            "avoidance_triggers": sum(r["avoidance_triggers"] for r in runs),
            "avoidance_success": sum(1 for r in runs
                                     for e in r["avoidance_events"] if e.get("success")),
            "truth_collision_ticks": sum(r["truth_collisions"] for r in runs),
            "sim_collision_events": sum(r["sim_collision_events"] or 0 for r in runs),
            "replan_reasons": reasons,
            "lateral_median": round(float(np.median(lat)), 3) if lat else None,
            "lateral_p90": round(float(np.percentile(lat, 90)), 3) if lat else None,
            "lateral_max": round(float(np.max(lat)), 3) if lat else None,
            "truth_clearance_min": min(
                [r["truth_clearance_min"] for r in runs
                 if r["truth_clearance_min"] is not None], default=None),
        },
    }
    if params_orig is not None:
        try:
            put("/sim/params", params_orig)
        except Exception:  # noqa: BLE001
            pass
    tag = ("drift" if "drift" in str(base_map) else "clean") + (
        "_bias" if args.bias_deg is not None else "")
    (OUT / f"closed_loop_{tag}.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[closed-loop] wrote", OUT / f"closed_loop_{tag}.json")


if __name__ == "__main__":
    main()
