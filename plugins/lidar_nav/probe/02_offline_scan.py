"""02_offline_scan.py -- controlled experiments with the simulator's own lidar code.

Why offline: the live map (probe 01) was accumulated over a 56-minute session in
which the robot drove 2.4 m and turned 456 deg, so it cannot answer "what does ONE
scan look like", nor can it isolate the cause of the points outside the room.  This
script drives `apps.sim.lidar.LidarSim` directly with the *same* code the running
service uses, so the experiments are causal and repeatable (fixed RNG seed), and it
uses the simulator's ground truth for object association.

It does NOT start, stop or touch the running services.  Pure in-process.

Experiments
  E1  one scan from two poses: how many voxels does a single scan produce?
  E2  idle scans: repeated scans from the same pose (does the map keep growing?)
  E3  causal test of the "outside the room" points: accumulate with a deliberate odom
      yaw error eps, measure how far outside the room's outer wall box the map spills
      and what fraction of points lands there.  Sweep eps = 0 .. 14.79 deg, the last
      being the yaw error measured live in probe 01.
  E4  a clean tour of 8 poses: how many points does each ground-truth object get, and
      is that enough to fit a bounding box?  (coverage by object, z span, surface cells)

Outputs: out/02_offline_scan.txt / .json

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/lidar_nav/probe/02_offline_scan.py
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/student/go2-agent")

from apps.sim.params import LidarParams  # noqa: E402
from apps.sim.seed import default_room  # noqa: E402
from apps.sim.lidar import LidarSim  # noqa: E402
from apps.sim.world import FLOOR_Z_IN_BODY, Pose  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

WALL_T = 0.12
ROOM_INNER = (-4.44, 4.44, -2.94, 2.94)
ROOM_OUTER = (-4.56, 4.56, -3.06, 3.06)
# Currently measured live yaw error (probe 01): true - odom, degrees.
LIVE_YAW_ERROR_DEG = 14.79


def fresh(params: LidarParams | None = None, seed: int = 20260101) -> LidarSim:
    return LidarSim(default_room(), params or LidarParams(), random.Random(seed))


def ext(a: np.ndarray) -> dict:
    if a.size == 0:
        return {}
    return {ax: [round(float(a[:, i].min()), 3), round(float(a[:, i].max()), 3)]
            for i, ax in enumerate("xyz")}


def outside_stats(world: np.ndarray) -> dict:
    x0, x1, y0, y1 = ROOM_OUTER
    out = ~((world[:, 0] >= x0) & (world[:, 0] <= x1) &
            (world[:, 1] >= y0) & (world[:, 1] <= y1))
    n_out = int(out.sum())
    d = np.maximum.reduce([
        np.maximum(x0 - world[:, 0], world[:, 0] - x1),
        np.maximum(y0 - world[:, 1], world[:, 1] - y1)])
    return {"points": int(len(world)), "outside_outer_box": n_out,
            "outside_frac": round(n_out / max(1, len(world)), 4),
            "max_excursion_m": round(float(d.max()), 3) if len(world) else None,
            "p99_excursion_m": round(float(np.percentile(d, 99)), 3) if len(world) else None}


def point_in_box_inflated(p: np.ndarray, box, delta: float) -> np.ndarray:
    """Boolean mask of points inside a rotated Box, inflated by delta on all axes."""
    c, s = math.cos(-box.angle), math.sin(-box.angle)
    dx = p[:, 0] - box.cx
    dy = p[:, 1] - box.cy
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    return ((np.abs(lx) <= box.hx + delta) & (np.abs(ly) <= box.hy + delta) &
            (p[:, 2] >= box.z0 - delta) & (p[:, 2] <= box.z1 + delta))


def per_object_coverage(world_pts: np.ndarray, world, delta: float = 0.08) -> list[dict]:
    """Associate map points to ground-truth objects and describe the coverage."""
    out = []
    for obj in world.objects:
        boxes = obj.boxes()
        if not boxes:
            out.append({"id": obj.id or obj.kind, "kind": obj.kind, "points": 0,
                        "note": "no boxes (open door)"})
            continue
        mask = np.zeros(len(world_pts), dtype=bool)
        for b in boxes:
            mask |= point_in_box_inflated(world_pts, b, delta)
        sub = world_pts[mask]
        # Bounding footprint of the object's parts (local axis-aligned in object frame)
        xs0 = min(b.cx - b.hx * abs(math.cos(b.angle)) for b in boxes)
        # use catalog footprint instead of the analytic union to avoid angle ambiguity
        from apps.sim import catalog
        fx0, fx1, fy0, fy1 = catalog.get(obj.kind).footprint()
        truth_size = (round(fx1 - fx0, 3), round(fy1 - fy0, 3))
        rec = {
            "id": obj.id or obj.kind, "kind": obj.kind,
            "truth_xy": [obj.x, obj.y],
            "truth_footprint_m": truth_size,
            "truth_height_m": round(catalog.get(obj.kind).height(), 3),
            "points": int(len(sub)),
        }
        if len(sub):
            rec["z_observed"] = [round(float(sub[:, 2].min()), 3),
                                 round(float(sub[:, 2].max()), 3)]
            rec["z_span"] = round(rec["z_observed"][1] - rec["z_observed"][0], 3)
            _e = ext(sub)
            rec["xy_observed"] = {"x": _e["x"], "y": _e["y"]}
            # Number of distinct 0.05 m surface cells: a crude "is the shape sampled"
            rec["unique_voxels"] = int(len({
                (round(float(p[0]) / 0.05), round(float(p[1]) / 0.05),
                 round(float(p[2]) / 0.05)) for p in sub}))
            # Height coverage: how many 5 cm z layers have points (of the truth height)
            zl = np.unique(np.round(sub[:, 2] / 0.05).astype(int))
            rec["z_layers_occupied"] = int(len(zl))
            rec["z_layers_expected"] = int(round(catalog.get(obj.kind).height() / 0.05))
        out.append(rec)
    return out


def main() -> None:
    report: dict = {"probe": "02_offline_scan", "room_inner": ROOM_INNER,
                    "room_outer": ROOM_OUTER, "live_yaw_error_deg": LIVE_YAW_ERROR_DEG}
    text: list[str] = []

    def say(s: str = "") -> None:
        text.append(s)

    world = default_room()
    # ---------------------------------------------------------------- E1
    say("== E1. One scan vs the accumulated map ==")
    e1 = {}
    for name, pose in (("spawn(0,0,0)", Pose(0.0, 0.0, 0.0)),
                       ("live_true(-0.704,1.596,96.38deg)",
                        Pose(-0.704, 1.596, math.radians(456.38)))):
        sim = fresh()
        added = sim.scan(pose, pose, 0.0)
        pts = sim.points_world()
        body = sim.points_body(pose)
        e1[name] = {
            "voxels_added_first_scan": int(added),
            "map_voxels_total": int(len(pts)),
            "world_extent": ext(pts),
            "body_extent": ext(body),
            "z_hist": {str(v): int((np.round(pts[:, 2], 2) == v).sum())
                       for v in np.unique(np.round(pts[:, 2], 2))[:8]},
        }
        say(f"  {name}: first scan added {added} voxels; map total {len(pts)}")
        say(f"    world {ext(pts)}")
        say(f"    body  {ext(body)}")
        report.setdefault("E1", {})[name] = e1[name]
    say()

    # ---------------------------------------------------------------- E2
    say("== E2. Repeated scans from the same (idle) pose ==")
    sim = fresh()
    pose = Pose(0.0, 0.0, 0.0)
    counts = []
    for i in range(120):
        added = sim.scan(pose, pose, i / 10.0)
        if i in (0, 1, 2, 5, 10, 20, 50, 100, 119):
            counts.append((i + 1, len(sim._voxels), added))
    report["E2"] = [{"scan": s, "voxels": v, "added": a} for s, v, a in counts]
    for s, v, a in counts:
        say(f"  after scan {s:3d}: voxels={v:6d} (added {a})")
    say("  Interpretation: scan 1 covers what this pose can see; later idle scans "
        "add almost nothing because the map is a deduplicated voxel set.")
    say()

    # ---------------------------------------------------------------- E3
    say("== E3. Causal test: how far outside the room does a yaw error push points? ==")
    pose_true = Pose(-0.704, 1.596, math.radians(456.38))
    e3 = []
    for eps_deg in (0.0, 0.5, 2.0, 5.0, 10.0, 14.79):
        sim = fresh(seed=7)
        pose_odom = Pose(pose_true.x, pose_true.y,
                         pose_true.yaw - math.radians(eps_deg))
        for k in range(3):
            sim.scan(pose_true, pose_odom, k / 10.0)
        w = sim.points_world()
        st = outside_stats(w)
        st["yaw_error_deg"] = eps_deg
        st["points"] = int(len(w))
        # The prediction from geometry: a point at range d is displaced d*sin(eps).
        st["predicted_displacement_at_6m_m"] = round(6.0 * math.sin(math.radians(eps_deg)), 3)
        e3.append(st)
        say(f"  eps={eps_deg:5.2f} deg: {st['outside_outer_box']}/{st['points']} "
            f"({100*st['outside_frac']:.1f}%) outside the wall box, "
            f"max excursion {st['max_excursion_m']} m "
            f"(predicted at 6 m: {st['predicted_displacement_at_6m_m']} m)")
    report["E3"] = e3
    say("  This isolates the mechanism: the map is built with the BELIEVED pose "
        "(apps/sim/lidar.py:203 `_to_world(body, odom_pose)`), so a heading error "
        "rotates every stored point about the robot, and old points keep that error "
        "forever (decay_s=0).")
    say()

    # ---------------------------------------------------------------- E4
    say("== E4. Clean tour (no odom error): per-object coverage ==")
    sim = fresh(seed=11)
    tour = []
    for i in range(8):
        a = 2.0 * math.pi * i / 8.0
        x, y = 1.4 * math.cos(a), 0.9 * math.sin(a)
        yaw = math.atan2(-y, -x)          # face the room centre
        tour.append(Pose(x, y, yaw))
    for rep in range(5):
        for pose in tour:
            sim.scan(pose, pose, rep * 0.1)
    w = sim.points_world()
    report["E4"] = {"poses": len(tour), "scans": 5 * len(tour),
                    "map_voxels": int(len(w)),
                    "outside": outside_stats(w),
                    "objects": per_object_coverage(w, world)}
    say(f"  {5*len(tour)} scans from {len(tour)} poses -> {len(w)} voxels; "
        f"outside wall box {report['E4']['outside']['outside_frac']*100:.2f}%")
    say(f"  {'object':10s} {'kind':7s} {'pts':>5s} {'zspan':>6s} {'zlay':>5s} "
        f"{'xy extent (m)':>22s}")
    for o in report["E4"]["objects"]:
        if not o.get("points"):
            say(f"  {o['id']:10s} {o['kind']:7s} {0:5d}   MISSED")
            continue
        say(f"  {o['id']:10s} {o['kind']:7s} {o['points']:5d} {o['z_span']:6.2f} "
            f"{o['z_layers_occupied']:3d}/{o['z_layers_expected']:<3d} "
            f"x{o['xy_observed']['x']} y{o['xy_observed']['y']}")
    (OUT / "02_offline_scan.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    (OUT / "02_offline_scan.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
