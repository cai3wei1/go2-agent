"""09_clean_tour_object_coverage.py -- per-object coverage on a full clean tour map.

Answers the DESIGN.md question "does each object get enough points to fit a box?" for a
map built by a trajectory that actually covers the room (16 poses, 160 scans, clean
odometry), rather than for the single-pose scan (probe 02 E1) or for the current live
map (probe 03, which never saw the east side).

Reuses apps.sim and probe 02's truth-association helper.  Read-only.

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/lidar_nav/probe/09_clean_tour_object_coverage.py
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
    "probe02", PROBE / "02_offline_scan.py")
p2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p2)


def main() -> None:
    report: dict = {"probe": "09_clean_tour_object_coverage"}
    text: list[str] = []

    def say(s: str = "") -> None:
        text.append(s)

    world = default_room()
    sim = LidarSim(world, LidarParams(), random.Random(20260101))
    poses = []
    for ring, (rx, ry) in ((0, (1.4, 0.9)), (1, (2.6, 1.6))):
        for i in range(8):
            a = 2.0 * math.pi * i / 8.0
            poses.append(Pose(rx * math.cos(a), ry * math.sin(a), a))
    for rep in range(10):
        for pose in poses:
            sim.scan(pose, pose, rep * 0.1)
    cloud = sim.points_world()
    report["map"] = {"poses": len(poses), "scans": 160, "voxels": int(len(cloud)),
                     "outside_wall_box": p2.outside_stats(cloud)}
    say(f"== Clean tour map: {len(cloud)} voxels; outside wall box "
        f"{report['map']['outside_wall_box']['outside_frac']*100:.2f}% ==")
    say()
    cov = p2.per_object_coverage(cloud, world, delta=0.08)
    report["objects"] = cov
    say(f"  {'object':10s} {'kind':7s} {'pts':>5s} {'zspan':>6s} {'zlayers':>8s} "
        f"{'xy extent (m)':>24s}")
    for o in cov:
        if not o.get("points"):
            say(f"  {o['id']:10s} {o['kind']:7s} {0:5d}   MISSED"
                + (" (no geometry: closed door)" if o.get("note") else ""))
            continue
        say(f"  {o['id']:10s} {o['kind']:7s} {o['points']:5d} {o['z_span']:6.2f} "
            f"{o['z_layers_occupied']:3d}/{o['z_layers_expected']:<3d} "
            f"x{o['xy_observed']['x']} y{o['xy_observed']['y']}")
    seen = [o for o in cov if o.get("points", 0) >= 30]
    report["summary"] = {"with_ge_30_points": len(seen), "objects": len(cov)}
    say()
    say(f"  objects with >= 30 associated points: {len(seen)}/{len(cov)}")
    say("  (association uses ground truth boxes inflated by 0.08 m; a real detector "
        "does not get this help, so treat this as an upper bound on coverage)")
    (OUT / "09_clean_tour_object_coverage.txt").write_text(
        "\n".join(text) + "\n", encoding="utf-8")
    (OUT / "09_clean_tour_object_coverage.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
