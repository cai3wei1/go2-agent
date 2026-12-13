"""
fast_probe.py -- 快速原理验证器（瞬间移动版，不驱动机器人走路）。

做什么：
  1. 在（可缩放的）累积地图上做规划，得到路径；
  2. 沿路径每 `--teleport_step` 米取一个位姿，模拟"瞬间移动"到该位姿，形成轨迹；
  3. 在每个位姿上用仿真器自己的碰撞判定（world.collides）检查是否与真值家具/墙重叠；
  4. 汇总：规划成功率、轨迹长度、碰撞点数、耗时（秒级）。

与 closed_loop.py 的区别：不调动作、不等走路、不需要 8800 在跑；测的是"地图→路径→几何
可行"这条原理，不含运动控制与跟踪误差。

用法：
  python fast_probe.py --scale 2.0 --inflation 0.5
输出：
  out/fast_probe_scale{k}_infl{inf}.json（含每个目标的 trajectory）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent.parent
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

DATA = HERE / "data"
OUT = HERE / "out"


def scale_xy(x, y, cx, cy, k):
    return (cx + k * (x - cx), cy + k * (y - cy))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--inflation", type=float, default=0.50)
    ap.add_argument("--check_step_m", type=float, default=0.05,
                    help="collision-check sampling step")
    ap.add_argument("--teleport_step_m", type=float, default=0.25,
                    help="spacing of the teleport waypoints that form the trajectory")
    ap.add_argument("--map", default="data/map_clean.npz")
    args = ap.parse_args()

    t_start = time.time()
    K = float(args.scale)
    os.environ["GO2_SIM_SCENE_SCALE"] = str(K)

    from apps.sim.replicacad import load_scene
    from apps.sim.world import Pose
    import closed_loop as CL

    world = load_scene("apt_0", verbose=False)
    spawn = (world.spawn.x, world.spawn.y)
    wxs = [v for wl in world.walls for v in (wl.x1, wl.x2)]
    wys = [v for wl in world.walls for v in (wl.y1, wl.y2)]
    CX, CY = 0.5 * (min(wxs) + max(wxs)), 0.5 * (min(wys) + max(wys))

    pts0 = np.load(HERE / args.map)["points"]
    pts = pts0.copy()
    pts[:, 0] = CX + K * (pts0[:, 0] - CX)
    pts[:, 1] = CY + K * (pts0[:, 1] - CY)

    goals_raw = json.loads((DATA / "bench_goals.json").read_text(encoding="utf-8"))
    goals = [scale_xy(float(q[0]), float(q[1]), CX, CY, K)
             for q in goals_raw["goals"]]

    manual_raw = json.loads(
        (DATA / "manual_walls_merged.json").read_text(encoding="utf-8"))["walls"]
    manual = [(scale_xy(w["a"][0], w["a"][1], CX, CY, K),
               scale_xy(w["b"][0], w["b"][1], CX, CY, K)) for w in manual_raw]
    truth = [((w.x1, w.y1), (w.x2, w.y2)) for w in world.walls]

    pl = CL.make_raw_planner(pts, inflation_m=args.inflation, walls=truth + manual)
    pl.set_start(float(spawn[0]), float(spawn[1]))

    results = []
    for i, goal in enumerate(goals):
        t0 = time.time()
        plan = pl.plan_to(goal[0], goal[1])
        path = [(float(x), float(y)) for x, y in (plan.path or [])]
        rec = {"goal": i, "xy": [round(goal[0], 2), round(goal[1], 2)],
               "plan_ok": bool(plan.ok), "reason": plan.reason,
               "path_points": len(path),
               "plan_ms": round((time.time() - t0) * 1000, 1)}
        if not path:
            rec.update({"trajectory": [], "samples": 0,
                        "collision_samples": None, "collision_free": None})
            results.append(rec)
            continue

        # ---- dense sampling for the collision check ----------------------
        checks = []
        for a, b in zip(path, path[1:]):
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            n = max(1, int(math.ceil(d / args.check_step_m)))
            yaw = math.atan2(b[1] - a[1], b[0] - a[0])
            for k in range(n):
                t = k / n
                checks.append((a[0] + t * (b[0] - a[0]),
                               a[1] + t * (b[1] - a[1]), yaw))
        hits = []
        for x, y, yaw in checks:
            reason = world.collides(Pose(x, y, yaw))
            if reason:
                hits.append([round(x, 2), round(y, 2), reason])

        # ---- teleport waypoints = the recorded trajectory -----------------
        traj = [[round(spawn[0], 3), round(spawn[1], 3), 0.0]]
        for a, b in zip(path, path[1:]):
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            n = max(1, int(round(d / args.teleport_step_m)))
            yaw_deg = round(math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])), 1)
            for k in range(1, n + 1):
                t = k / n
                traj.append([round(a[0] + t * (b[0] - a[0]), 3),
                             round(a[1] + t * (b[1] - a[1]), 3), yaw_deg])

        rec.update({
            "path": [[round(x, 2), round(y, 2)] for x, y in path],
            "trajectory": traj,
            "trajectory_points": len(traj),
            "path_length_m": round(sum(math.hypot(b[0] - a[0], b[1] - a[1])
                                       for a, b in zip(path, path[1:])), 2),
            "samples": len(checks),
            "collision_samples": len(hits),
            "collision_free": not hits,
            "first_collisions": hits[:5],
        })
        results.append(rec)

    elapsed = round(time.time() - t_start, 2)
    summary = {
        "scale": K, "inflation_m": args.inflation,
        "method": "teleport trajectory: plan on the map, then step along the path in "
                  f"{args.teleport_step_m} m jumps; collisions checked with "
                  "world.collides() at " + f"{args.check_step_m} m spacing",
        "scene_bounds_m": [round(min(wxs), 2), round(max(wxs), 2),
                           round(min(wys), 2), round(max(wys), 2)],
        "layout_centre": [round(CX, 2), round(CY, 2)],
        "spawn": [round(spawn[0], 2), round(spawn[1], 2)],
        "cloud_points": int(len(pts)),
        "goal_count": len(goals),
        "plans_ok": sum(1 for r in results if r["plan_ok"]),
        "collision_free_paths": sum(1 for r in results
                                    if r.get("collision_free") is True),
        "total_trajectory_points": sum(r.get("trajectory_points", 0) for r in results),
        "elapsed_s": elapsed,
        "results": results,
    }
    OUT.mkdir(exist_ok=True)
    out_path = OUT / f"fast_probe_scale{K:g}_infl{args.inflation:g}.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"},
                     ensure_ascii=False, indent=2))
    for r in results:
        print(f"  goal{r['goal']}: plan={r['plan_ok']} len={r.get('path_length_m')}m "
              f"traj_pts={r.get('trajectory_points')} "
              f"collisions={r.get('collision_samples')}")


if __name__ == "__main__":
    main()
