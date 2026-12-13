"""07_planning_clean_map.py -- the same A* test on a CLEAN (fresh, low-drift) map.

Probe 06 showed 2 of 5 goals unreachable at the calibration radius on the LIVE map, but
it could not say whether that is the room's geometry or the 56-minute-old map's smear.
This probe builds the same room's map from scratch with the simulator's own LidarSim
(no odometry error, short tour), then runs the identical grid/inflation/A* code.  If
the clean map reaches all goals at the diagonal radius, then navigation geometry is
fine and map freshness is the limiting factor.

Read-only with respect to the running services; reuses probe 06's functions.

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/lidar_nav/probe/07_planning_clean_map.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/student/go2-agent")
from apps.sim.lidar import LidarSim  # noqa: E402
from apps.sim.params import LidarParams  # noqa: E402
from apps.sim.seed import default_room  # noqa: E402
from apps.sim.world import Pose  # noqa: E402

PROBE = Path(__file__).resolve().parent
OUT = PROBE / "out"
OUT.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location(
    "probe06", PROBE / "06_planning_feasibility.py")
p6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p6)

START = (-0.704, 1.596)
GOALS = p6.GOALS


def main() -> None:
    report: dict = {"probe": "07_planning_clean_map"}
    text: list[str] = []

    def say(s: str = "") -> None:
        text.append(s)

    # A short walk that sees the room: 8 points on an ellipse facing outward, plus a
    # second ring at 90 degrees, 10 scans each.  Clean poses: odom == true.
    sim = LidarSim(default_room(), LidarParams(), random.Random(20260101))
    poses = []
    for ring, (rx, ry) in ((0, (1.4, 0.9)), (1, (2.6, 1.6))):
        for i in range(8):
            a = 2.0 * math.pi * i / 8.0
            x, y = rx * math.cos(a), ry * math.sin(a)
            yaw = a if ring == 0 else a
            poses.append(Pose(x, y, yaw))
    for rep in range(10):
        for pose in poses:
            sim.scan(pose, pose, rep * 0.1)
    cloud = sim.points_world()
    report["clean_map"] = {"poses": len(poses), "scans": 10 * len(poses),
                           "voxels": int(len(cloud))}
    say(f"== Clean map: {10*len(poses)} scans from {len(poses)} poses -> "
        f"{len(cloud)} voxels ==")

    band = cloud[(cloud[:, 2] >= p6.OBS_Z[0]) & (cloud[:, 2] <= p6.OBS_Z[1])]
    report["obstacle_band_points"] = int(len(band))
    say(f"  collision band {p6.OBS_Z}: {len(band)} points")
    say(f"  start {START}")
    say()

    results = []
    for res in (0.05, 0.10):
        grid = p6.build_grid(band[:, :2], res)
        free_frac = float((grid["dist"] > 0).mean())
        say(f"  grid {res:.2f} m: {grid['W']}x{grid['H']}, free {100*free_frac:.1f}%")
        for inflation in (0.28, 0.405, 0.50):
            rows = []
            for gx, gy in GOALS:
                r = p6.astar(grid, START, (gx, gy), inflation)
                r["goal"] = [gx, gy]
                rows.append(r)
            n_ok = sum(1 for r in rows if r.get("ok"))
            say(f"    inflation {inflation:.2f} m: {n_ok}/{len(rows)} goals")
            for r in rows:
                if r.get("ok"):
                    say(f"      goal {r['goal']}: path {r['path_m']:.2f} m "
                        f"ratio {r['ratio']:.2f} snap {r['snap_goal_m']:.2f}")
                else:
                    say(f"      goal {r['goal']}: FAILED ({r.get('reason')})")
            results.append({"res": res, "inflation": inflation,
                            "free_frac": round(free_frac, 3), "rows": rows})
    report["planning"] = results
    report["note"] = ("clean map has no odometry smear; compare with probe 06 for the "
                      "live-map result on the same goals/inflations")
    (OUT / "07_planning_clean_map.txt").write_text("\n".join(text) + "\n",
                                                  encoding="utf-8")
    (OUT / "07_planning_clean_map.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
