"""10_single_scan_object_coverage.py -- how few points a SINGLE scan gives each object.

The plugin never sees a single scan (the endpoint serves the accumulated map), but this
separates "the map has enough points for a box" from "one scan would".  It also reports
the simulator's angular sampling, because that is what sets the per-scan density:
1.0 degree azimuth, 8 elevation lines spread over -7..52 degrees (8.43 degrees apart).

Reuses probe 02's per-object associator.  Read-only.

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/lidar_nav/probe/10_single_scan_object_coverage.py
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
    report: dict = {"probe": "10_single_scan_object_coverage"}
    text: list[str] = []

    def say(s: str = "") -> None:
        text.append(s)

    p = LidarParams()
    elev = [p.elev_min_deg + (p.elev_max_deg - p.elev_min_deg) * i / (p.elev_steps - 1)
            for i in range(p.elev_steps)]
    report["sampling"] = {
        "azimuth_step_deg": p.azimuth_step_deg,
        "elev_steps": p.elev_steps, "elevations_deg": [round(e, 2) for e in elev],
        "vertical_step_deg": round(elev[1] - elev[0], 2),
        "rays_per_scan": int(round(360.0 / p.azimuth_step_deg)) * p.elev_steps,
        "horizontal_spacing_m": {str(r): round(r * math.radians(p.azimuth_step_deg), 3)
                                 for r in (2, 4, 6)},
        "vertical_spacing_m": {str(r): round(r * math.radians(elev[1] - elev[0]), 3)
                               for r in (2, 4, 6)},
    }
    say("== Simulator angular sampling (what sets per-scan density) ==")
    say(f"  {report['sampling']}")
    say()

    world = default_room()
    for name, pose in (("spawn(0,0,0)", Pose(0.0, 0.0, 0.0)),
                       ("live_true(-0.704,1.596,96.38deg)",
                        Pose(-0.704, 1.596, math.radians(456.38)))):
        sim = LidarSim(world, LidarParams(), random.Random(20260101))
        added = sim.scan(pose, pose, 0.0)
        cloud = sim.points_world()
        cov = p2.per_object_coverage(cloud, world, delta=0.08)
        report.setdefault("poses", {})[name] = {
            "voxels": int(added), "objects": cov}
        say(f"== One scan from {name}: {added} voxels total ==")
        say(f"  {'object':10s} {'kind':7s} {'pts':>4s} {'zspan':>6s}")
        for o in cov:
            if not o.get("points"):
                say(f"  {o['id']:10s} {o['kind']:7s} {0:4d}   MISSED")
                continue
            say(f"  {o['id']:10s} {o['kind']:7s} {o['points']:4d} {o['z_span']:6.2f}")
        seen = [o for o in cov if o.get("points", 0) > 0]
        report["poses"][name]["objects_seen"] = len(seen)
        say(f"  objects with any point: {len(seen)}/{len(cov)}")
        say()

    (OUT / "10_single_scan_object_coverage.txt").write_text(
        "\n".join(text) + "\n", encoding="utf-8")
    (OUT / "10_single_scan_object_coverage.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
