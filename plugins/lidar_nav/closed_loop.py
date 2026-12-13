"""closed_loop.py -- phase 5: anchored map + path tracking + replanning in the simulator.

One map only: the ANCHORED map (map->pose yaw channel from anchoring.py).  The robot is
driven through the existing driver API (POST /action move_velocity), the map is updated
from the live /lidar/points cloud with anchoring, and the reference path is rebuilt from
the CURRENT belief position when a trigger fires.

Triggers (counted separately): lateral deviation > TRACK_LAT_TOL, path corridor newly
occupied, forward path blocked.  Same goal replanned at most MAX_REPLANS times.
Arrival: position error <= ARRIVE_XY_M and heading error <= ARRIVE_YAW_DEG.

Safety is audited against simulator truth (never used by the controller): every tick the
true pose is checked against the truth boxes (min clearance, collisions from /sim/god).

Run (sim 8800 must be up):
    myenv/bin/python plugins/lidar_nav/closed_loop.py --goals 0,1,3 --settle 4
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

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
ARRIVE_XY_M = 0.25
ARRIVE_YAW_DEG = 20.0
TRACK_LAT_TOL = 0.30
GOAL_TIMEOUT_S = 75.0
STEP_S = 0.20
VMAX = 0.40
WMAX = 0.9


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
    return P.Pose(float(p[0]), float(p[1]), float(rpy[2])), rpy


def true_pose():
    g = get("/sim/god?limit=1")
    t = g["true"]
    return P.Pose(float(t["x"]), float(t["y"]), float(t["yaw_deg"]) * math.pi / 180.0)


def read_cloud() -> np.ndarray:
    d = get("/lidar/points?frame=body&max_points=60000")
    pts = np.asarray(d.get("points") or [], dtype=float)
    return pts.reshape(-1, 3) if pts.size else np.zeros((0, 3))


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def truth_clearance(x: float, y: float, truth, world) -> tuple[float, str]:
    best, what = float("inf"), ""
    for o in world.objects:
        for b in o.boxes():
            d = B._point_box_distance(x, y, b)
            if d < best:
                best, what = d, f"{o.id or o.kind}:{b.tag}"
    return best, what


def pure_pursuit(pose: P.Pose, path: list[tuple[float, float]],
                 lookahead: float = 0.55) -> tuple[float, float, float]:
    """Return (vx, vyaw, lateral_error) toward a lookahead point on the path."""
    if len(path) < 2:
        path = path + path
    best_i, best_d = 0, float("inf")
    for i, (x, y) in enumerate(path):
        d = math.hypot(x - pose.x, y - pose.y)
        if d < best_d:
            best_d, best_i = d, i
    # walk forward along the path until lookahead distance is reached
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
    vx = VMAX * max(0.0, min(1.0, 1.0 - abs(err) / 90.0))
    if abs(err) > 60.0:
        vx = 0.0
    vyaw = max(-WMAX, min(WMAX, math.radians(err) * 1.8))
    return vx, vyaw, abs(err)


def run_goal(goal_truth: tuple[float, float], settle: float,
             world, truth, base_map_path: Path) -> dict[str, Any]:
    # --- reset at the fixed start; seed with the SINGLE anchored map, then keep
    # updating it from live frames through the same map->pose channel ---
    try:
        post("/sim/reset", {"x": START_TRUTH[0], "y": START_TRUTH[1], "yaw_deg": 0.0})
        post("/stop", {})
    except Exception:  # noqa: BLE001
        time.sleep(1.0)
    time.sleep(settle)
    base = np.load(base_map_path)["points"]
    amap = A.AnchoredMap(points=base)
    for _ in range(3):
        pose, _rpy = read_pose()
        body = read_cloud()
        if len(body):
            amap.add_frame(body, pose)
        time.sleep(0.2)
    dets, diag = P.perceive_world(amap.points, P.PerceptionConfig())
    smap = B_Map()
    for d in dets:
        smap_add(smap, d)
    smap.walls = [{"a": [w.a[0], w.a[1]], "b": [w.b[0], w.b[1]],
                   "angle_deg": w.angle_deg, "length_m": w.length_m}
                  for w in diag.wall_lines]
    smap._refresh_known_bbox() if hasattr(smap, "_refresh_known_bbox") else None
    planner = PL.Planner(smap, PL.PlannerConfig(inflation_m=0.45))
    planner.build_grid()
    pose, _ = read_pose()
    planner.set_start(pose.x, pose.y)
    goal_map = (goal_truth[0], goal_truth[1])  # map frame ~ truth frame at reset (bias small)
    res = planner.plan_to(goal_map[0], goal_map[1], start=(pose.x, pose.y))

    rec: dict[str, Any] = {
        "goal_truth": list(goal_truth), "start_truth": list(START_TRUTH),
        "map_points": int(len(amap.points)), "anchoring": {
            "frames": amap.frames, "rejected": amap.rejected,
            "corrections": amap.corrections},
        "planned": bool(res.ok), "plan_reason": res.reason,
        "replans": 0, "replan_reasons": {"lateral": 0, "new_obstacle": 0,
                                         "blocked": 0},
        "final_xy_err": None, "final_yaw_err_deg": None,
        "lateral_errors": [], "truth_clearance_min": None,
        "truth_collisions": 0, "duration_s": None, "arrived": False,
    }
    if not res.ok:
        return rec
    path = list(res.path)
    t0 = time.time()
    tick = 0
    obstacle_streak = 0          # consecutive map updates with occupancy on the corridor
    OBSTACLE_STREAK_TRIGGER = 2  # must persist 2 updates before replanning
    last_xy = (pose.x, pose.y)
    while time.time() - t0 < GOAL_TIMEOUT_S:
        pose, _ = read_pose()
        true = true_pose()
        clr, what = truth_clearance(true.x, true.y, truth, world)
        rec["truth_clearance_min"] = clr if rec["truth_clearance_min"] is None \
            else min(rec["truth_clearance_min"], clr)
        if clr <= 0.0:
            rec["truth_collisions"] += 1
        vx, vyaw, head_err = pure_pursuit(pose, path)
        # lateral error to the reference polyline
        lat = _lateral(pose, path)
        rec["lateral_errors"].append(round(float(lat), 3))
        # arrival
        dx, dy = goal_truth[0] - pose.x, goal_truth[1] - pose.y
        xy_err = math.hypot(dx, dy)
        if len(path) >= 2:
            gx = path[-1][0] - path[-2][0]
            gy = path[-1][1] - path[-2][1]
            goal_yaw = math.atan2(gy, gx)
        else:
            goal_yaw = pose.yaw
        yaw_err = abs(math.degrees(wrap(pose.yaw - goal_yaw)))
        if xy_err <= ARRIVE_XY_M and yaw_err <= ARRIVE_YAW_DEG:
            rec["arrived"] = True
            rec["final_xy_err"] = round(xy_err, 3)
            rec["final_yaw_err_deg"] = round(yaw_err, 1)
            break
        # update the anchored map / check the corridor every 12 ticks (~2.4 s)
        if tick % 12 == 0 and tick > 0:
            body = read_cloud()
            if len(body):
                amap.add_frame(body, pose)
                dets2, diag2 = P.perceive_world(amap.points, P.PerceptionConfig())
                smap2 = B_Map()
                for d in dets2:
                    smap_add(smap2, d)
                smap2.walls = [{"a": [w.a[0], w.a[1]], "b": [w.b[0], w.b[1]],
                                "angle_deg": w.angle_deg, "length_m": w.length_m}
                               for w in diag2.wall_lines]
                try:
                    smap2._refresh_known_bbox()
                except Exception:  # noqa: BLE001
                    pass
                pl2 = PL.Planner(smap2, PL.PlannerConfig(inflation_m=0.45))
                pl2.build_grid()
                # corridor ahead of the robot only (not the part already driven)
                ahead = [pt for pt in path if math.hypot(pt[0] - pose.x,
                                                         pt[1] - pose.y) > 0.35]
                occupied_ahead = any(
                    pl2.grid.state_at(x, y) in ("occupied", "inflated")
                    for x, y in ahead[::max(1, len(ahead) // 20)])
                obstacle_streak = (obstacle_streak + 1) if occupied_ahead else 0
                # trigger 2: newly occupied corridor, PERSISTING for N map updates
                if obstacle_streak >= OBSTACLE_STREAK_TRIGGER:
                    rec["replan_reasons"]["new_obstacle"] += 1
                    trigger = "new_obstacle"
                    obstacle_streak = 0
                else:
                    trigger = None
            else:
                trigger = None
        else:
            trigger = None
        # trigger 1: lateral deviation
        if trigger is None and lat > TRACK_LAT_TOL:
            rec["replan_reasons"]["lateral"] += 1
            trigger = "lateral"
        if trigger is not None:
            if rec["replans"] >= MAX_REPLANS:
                rec["replan_aborted"] = True
                break
            rec["replans"] += 1
            old_goal = goal_truth
            planner.set_start(pose.x, pose.y)
            r2 = planner.plan_to(old_goal[0], old_goal[1], start=(pose.x, pose.y))
            if not r2.ok:
                rec["replan_reasons"]["blocked"] += 1
                rec["plan_reason"] = f"replan_failed:{r2.reason}"
                break
            path = list(r2.path)
        try:
            post("/action", {"name": "move_velocity",
                             "params": {"vx": round(vx, 3), "vy": 0.0,
                                        "vyaw": round(vyaw, 3), "seconds": STEP_S}})
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
        tick += 1
    try:
        post("/stop", {})
    except Exception:  # noqa: BLE001
        pass
    try:
        rec["sim_collisions"] = int(get("/sim/god?limit=1")["stats"]["collisions"])
    except Exception:  # noqa: BLE001
        rec["sim_collisions"] = None
    rec["duration_s"] = round(time.time() - t0, 2)
    if not rec["arrived"]:
        rec["final_xy_err"] = round(math.hypot(goal_truth[0] - pose.x,
                                               goal_truth[1] - pose.y), 3)
        rec["final_yaw_err_deg"] = round(yaw_err, 1)
    return rec


def _lateral(pose: P.Pose, path: list[tuple[float, float]]) -> float:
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


# helpers to build a SemanticMap from detections without touching internals
def B_Map():
    from semantic_map import MapConfig, SemanticMap
    m = SemanticMap(MapConfig())
    m.cfg.confirm_hits = 1
    m.update([], now=0.0)
    return m


def smap_add(m, det):
    m.update([det], now=0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--goals", default="0,1", help="goal indices into GOALS")
    ap.add_argument("--settle", type=float, default=2.0)
    ap.add_argument("--map", default="data/map_clean.npz",
                    help="single ANCHORED map (npz points) for the run")
    ap.add_argument("--bias-deg", type=float, default=None,
                    help="optional motion.yaw_bias_deg for a drift-condition run")
    args = ap.parse_args()
    world, truth = B.load_truth()
    base_map = Path(args.map)
    if not base_map.is_absolute():
        base_map = HERE / base_map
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
        rec = run_goal(g, args.settle, world, truth, base_map)
        runs.append({"goal_index": gi, **rec})
        print(f"[goal {gi}] arrived={rec['arrived']} xy_err={rec['final_xy_err']} "
              f"yaw_err={rec['final_yaw_err_deg']} replans={rec['replans']} "
              f"reasons={rec['replan_reasons']} lat_errs="
              f"{rec['lateral_errors'][:3]}... truth_min={rec['truth_clearance_min']} "
              f"collisions={rec['truth_collisions']} sim_collisions="
              f"{rec.get('sim_collisions')} dur={rec['duration_s']}s", flush=True)
        try:
            post("/stop", {})
            post("/sim/reset", {"x": 0.0, "y": 0.0, "yaw_deg": 0.0})
        except Exception:  # noqa: BLE001
            pass
    n = len(runs)
    ok = sum(1 for r in runs if r["arrived"])
    lat = [v for r in runs for v in r["lateral_errors"]]
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": " ".join([sys.executable] + sys.argv),
        "sim_only": True,
        "map": "single anchored map (anchoring.py); no unanchored map used",
        "config": {"arrive_xy_m": ARRIVE_XY_M, "arrive_yaw_deg": ARRIVE_YAW_DEG,
                   "lateral_tol_m": TRACK_LAT_TOL, "max_replans": MAX_REPLANS,
                   "vmax": VMAX, "wmax": WMAX, "step_s": STEP_S},
        "runs": runs,
        "summary": {
            "runs": n, "arrived": ok,
            "completion_rate": round(ok / max(1, n), 3),
            "final_xy_err_median": round(float(np.median(
                [r["final_xy_err"] for r in runs if r["final_xy_err"] is not None])), 3)
            if any(r["final_xy_err"] is not None for r in runs) else None,
            "lateral_median": round(float(np.median(lat)), 3) if lat else None,
            "lateral_p90": round(float(np.percentile(lat, 90)), 3) if lat else None,
            "lateral_max": round(float(np.max(lat)), 3) if lat else None,
            "truth_collision_ticks": sum(r["truth_collisions"] for r in runs),
            "truth_clearance_min": min(
                [r["truth_clearance_min"] for r in runs
                 if r["truth_clearance_min"] is not None], default=None),
        },
    }
    if args.bias_deg is not None:
        try:
            put("/sim/params", params_orig)  # noqa: F821
        except Exception:  # noqa: BLE001
            pass
    tag = ("drift" if "drift" in str(base_map) else "clean") + (
        "_bias" if args.bias_deg is not None else "")
    (OUT / f"closed_loop_{tag}.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[closed-loop] wrote", OUT / f"closed_loop_{tag}.json")


if __name__ == "__main__":
    main()
