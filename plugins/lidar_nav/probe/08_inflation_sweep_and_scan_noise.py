"""08_inflation_sweep_and_scan_noise.py -- two remaining numbers for DESIGN.md.

(1) Inflation sweep: probes 06/07 showed 0.405 m reaches every goal on a clean map but
    0.50 m does not, because the robot can legitimately stand 0.22 m from a table leg.
    Sweep the fine range to see where the room stops being traversable.
(2) Scan-level noise: one clean scan, distance from each of its voxels to the nearest
    true surface (the simulator's own boxes).  That separates sensor/voxelisation noise
    from the accumulation smear, which probe 03 measured on the live map.

Read-only; reuses the A* code from probe 06.

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/lidar_nav/probe/08_inflation_sweep_and_scan_noise.py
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
from apps.sim.world import Pose, World  # noqa: E402

PROBE = Path(__file__).resolve().parent
OUT = PROBE / "out"
OUT.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location(
    "probe06", PROBE / "06_planning_feasibility.py")
p6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p6)

START = (-0.704, 1.596)
GOALS = p6.GOALS


def dist_to_box(p: np.ndarray, box) -> np.ndarray:
    c, s = math.cos(-box.angle), math.sin(-box.angle)
    dx, dy = p[:, 0] - box.cx, p[:, 1] - box.cy
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    ex = np.maximum(np.abs(lx) - box.hx, 0.0)
    ey = np.maximum(np.abs(ly) - box.hy, 0.0)
    ez = np.maximum.reduce([np.maximum(box.z0 - p[:, 2], 0.0),
                            np.maximum(p[:, 2] - box.z1, 0.0),
                            np.zeros(len(p))])
    return np.sqrt(ex * ex + ey * ey + ez * ez)


def clean_map() -> np.ndarray:
    sim = LidarSim(default_room(), LidarParams(), random.Random(20260101))
    poses = []
    for ring, (rx, ry) in ((0, (1.4, 0.9)), (1, (2.6, 1.6))):
        for i in range(8):
            a = 2.0 * math.pi * i / 8.0
            poses.append(Pose(rx * math.cos(a), ry * math.sin(a), a))
    for rep in range(10):
        for pose in poses:
            sim.scan(pose, pose, rep * 0.1)
    return sim.points_world()


def main() -> None:
    report: dict = {"probe": "08_inflation_sweep_and_scan_noise"}
    text: list[str] = []

    def say(s: str = "") -> None:
        text.append(s)

    # -- (1) inflation sweep on a clean map ---------------------------------
    cloud = clean_map()
    band = cloud[(cloud[:, 2] >= p6.OBS_Z[0]) & (cloud[:, 2] <= p6.OBS_Z[1])]
    say(f"== Clean map: {len(cloud)} voxels, collision band {len(band)} points ==")
    for res in (0.05, 0.10):
        grid = p6.build_grid(band[:, :2], res)
        say(f"  grid {res:.2f} m, start {START}")
        for inflation in (0.40, 0.42, 0.44, 0.45, 0.46, 0.48, 0.50):
            rows = []
            for gx, gy in GOALS:
                r = p6.astar(grid, START, (gx, gy), inflation)
                r["goal"] = [gx, gy]
                rows.append(r)
            n_ok = sum(1 for r in rows if r.get("ok"))
            fails = [r.get("reason") for r in rows if not r.get("ok")]
            say(f"    inflation {inflation:.2f}: {n_ok}/5 goals"
                + (f"  failures: {set(fails)}" if fails else ""))
            report.setdefault("inflation_sweep", []).append(
                {"res": res, "inflation": inflation, "ok": n_ok,
                 "fails": [r.get("reason") for r in rows if not r.get("ok")]})
    say()

    # -- (2) single-scan noise relative to truth -----------------------------
    world = World()
    world.walls, world.objects = default_room().walls, default_room().objects
    world.invalidate()
    sim = LidarSim(world, LidarParams(), random.Random(4242))
    pose = Pose(0.0, 0.0, 0.0)
    sim.scan(pose, pose, 0.0)
    pts = sim.points_world()
    boxes = world.boxes()
    dmin = np.full(len(pts), np.inf)
    for b in boxes:
        dmin = np.minimum(dmin, dist_to_box(pts, b))
    report["single_scan_noise"] = {
        "voxels": int(len(pts)),
        "points_z_above_0.10": int((pts[:, 2] >= 0.10).sum()),
        "dist_p50_m": round(float(np.median(dmin)), 4),
        "dist_p90_m": round(float(np.percentile(dmin, 90)), 4),
        "dist_p99_m": round(float(np.percentile(dmin, 99)), 4),
        "dist_max_m": round(float(dmin.max()), 4),
        "frac_within_0.05m": round(float((dmin <= 0.05).mean()), 4),
        "frac_within_0.10m": round(float((dmin <= 0.10).mean()), 4),
        "frac_within_0.15m": round(float((dmin <= 0.15).mean()), 4),
        "unique_z_values": int(np.unique(np.round(pts[:, 2], 3)).size),
    }
    say("== One clean scan vs truth (the noise floor before accumulation) ==")
    say(f"  {len(pts)} voxels; distance to nearest true box: "
        f"p50={report['single_scan_noise']['dist_p50_m']} "
        f"p90={report['single_scan_noise']['dist_p90_m']} "
        f"max={report['single_scan_noise']['dist_max_m']} m")
    say(f"  within 0.05 m: {report['single_scan_noise']['frac_within_0.05m']*100:.1f}%"
        f"; within 0.10 m: {report['single_scan_noise']['frac_within_0.10m']*100:.1f}%"
        f"; within 0.15 m: {report['single_scan_noise']['frac_within_0.15m']*100:.1f}%")
    say("  (a single scan is a 0.05 m voxel quantisation of the exact boxes: "
        "range noise 0.015 m cannot move a point by more than one voxel)")
    say(f"  unique z values in one scan: {report['single_scan_noise']['unique_z_values']}")

    (OUT / "08_inflation_sweep_and_scan_noise.txt").write_text(
        "\n".join(text) + "\n", encoding="utf-8")
    (OUT / "08_inflation_sweep_and_scan_noise.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
