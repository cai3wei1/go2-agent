"""03_live_map_vs_truth.py -- score the LIVE accumulated map against simulator truth.

The plugin will consume exactly this map, so this is the feasibility measurement that
matters: for every ground-truth object, how many points did the live map actually
capture, are they enough to fit an oriented bounding box, and how badly is the map
smeared by odometry?  Also: where does the plugin get the robot pose from?

Read-only GETs against 127.0.0.1:8800 plus the simulator's own truth code imported in
process (apps.sim.world / apps.sim.catalog).  Never writes to the services.

Outputs: out/03_live_map_vs_truth.txt / .json

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/lidar_nav/probe/03_live_map_vs_truth.py
"""
from __future__ import annotations

import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/student/go2-agent")
from apps.sim import catalog  # noqa: E402
from apps.sim.world import World  # noqa: E402

BASE = "http://127.0.0.1:8800"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

FLOOR_Z_IN_BODY = 0.30
WALL_T = 0.12
ROOM_INNER = (-4.44, 4.44, -2.94, 2.94)
DELTA = 0.08  # association tolerance, metres (voxel 0.05 + range noise 0.015)


def get(path: str):
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def dist_to_box(p: np.ndarray, box) -> np.ndarray:
    """Signed-free Euclidean distance from each point to a rotated box."""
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


def inside_box(p: np.ndarray, box, delta: float = DELTA) -> np.ndarray:
    c, s = math.cos(-box.angle), math.sin(-box.angle)
    dx, dy = p[:, 0] - box.cx, p[:, 1] - box.cy
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    return ((np.abs(lx) <= box.hx + delta) & (np.abs(ly) <= box.hy + delta) &
            (p[:, 2] >= box.z0 - delta) & (p[:, 2] <= box.z1 + delta))


def pca_obb_xy(pts: np.ndarray) -> dict:
    """PCA oriented bounding box in the ground plane, from object-associated points."""
    xy = pts[:, :2]
    mean = xy.mean(axis=0)
    d = xy - mean
    cov = d.T @ d / max(1, len(d) - 1)
    w, v = np.linalg.eigh(cov)
    major = v[:, int(np.argmax(w))]
    yaw = math.atan2(major[1], major[0])
    c, s = math.cos(-yaw), math.sin(-yaw)
    lx = d[:, 0] * c - d[:, 1] * s
    ly = d[:, 0] * s + d[:, 1] * c
    # Percentile extents resist the few stray smeared points.
    ext = {
        "length_p95_p05": float(np.percentile(lx, 95) - np.percentile(lx, 5)),
        "width_p95_p05": float(np.percentile(ly, 95) - np.percentile(ly, 5)),
        "length_max": float(lx.max() - lx.min()),
        "width_max": float(ly.max() - ly.min()),
        "center": [float(mean[0]), float(mean[1])],
        "yaw_deg": math.degrees(yaw),
        "eig_ratio": float(max(w) / max(1e-9, min(w))),
    }
    return ext


def main() -> None:
    report: dict = {"probe": "03_live_map_vs_truth"}
    text: list[str] = []

    def say(s: str = "") -> None:
        text.append(s)

    # -- fetch ------------------------------------------------------------
    god = get("/sim/god?limit=300000")
    world_d = get("/sim/world")
    status = get("/status")
    body = get("/lidar/points?limit=300000")
    tele = status.get("telemetry", {})
    report["status_telemetry_keys"] = sorted(tele.keys())
    report["status_telemetry_subset"] = {
        k: tele[k] for k in ("position", "rpy", "body_height", "sport_mode", "mode",
                             "velocity") if k in tele}
    report["god_pose"] = {"true": god.get("true"), "odom": god.get("odom"),
                          "yaw_error_deg": god.get("yaw_error_deg")}
    report["god_stats"] = god.get("stats")
    report["lidar_status"] = god.get("lidar")

    cloud = np.asarray(god.get("cloud") or [], dtype=float)
    bod = np.asarray(body.get("points") or [], dtype=float)
    report["map"] = {"world_points": len(cloud), "body_points": len(bod),
                     "body_total": body.get("total"),
                     "body_frame": body.get("frame")}
    say("== Live map and pose sources ==")
    say(f"  /sim/god cloud (world frame): {len(cloud)} points")
    say(f"  /lidar/points (body frame)  : {body.get('total')} points, "
        f"frame={body.get('frame')!r}")
    say(f"  pose via GET /status -> telemetry keys: {report['status_telemetry_keys']}")
    say(f"  position/rpy = {report['status_telemetry_subset'].get('position')} / "
        f"{report['status_telemetry_subset'].get('rpy')}")
    say(f"  true={god.get('true')} odom={god.get('odom')} "
        f"yaw_error={god.get('yaw_error_deg')} deg")
    say()

    # -- map fidelity: distance of every point to the nearest truth surface
    world = World()
    world.load_dict(world_d)
    boxes = world.boxes()
    # The floor is a plane, not a box, so leaving z=0 in would score every floor
    # point as "far from any surface" and overstate the smear.  Score what is above it.
    solid = cloud[cloud[:, 2] >= 0.10]
    dmin = np.full(len(solid), np.inf)
    for b in boxes:
        dmin = np.minimum(dmin, dist_to_box(solid, b))
    report["map_fidelity"] = {
        "boxes": len(boxes),
        "points_total": int(len(cloud)),
        "points_scored_above_floor": int(len(solid)),
        "floor_points_excluded": int(len(cloud) - len(solid)),
        "frac_within_0.05m": round(float((dmin <= 0.05).mean()), 4),
        "frac_within_0.10m": round(float((dmin <= 0.10).mean()), 4),
        "frac_within_0.20m": round(float((dmin <= 0.20).mean()), 4),
        "frac_within_0.50m": round(float((dmin <= 0.50).mean()), 4),
        "frac_beyond_0.50m": round(float((dmin > 0.50).mean()), 4),
        "p50_m": round(float(np.median(dmin)), 3),
        "p90_m": round(float(np.percentile(dmin, 90)), 3),
        "p99_m": round(float(np.percentile(dmin, 99)), 3),
        "max_m": round(float(dmin.max()), 3),
    }
    # Ground-truth sanity: how many collidable boxes does each seed object have?
    report["truth_box_counts"] = {
        (o.id or o.kind): len(o.boxes()) for o in world.objects}
    report["truth_objects_with_zero_boxes"] = [
        (o.id or o.kind) for o in world.objects if not o.boxes()]
    say("== Map fidelity: distance from every map point to the nearest true box ==")
    say(f"  {json.dumps(report['map_fidelity'])}")
    say()

    # -- per-object coverage / OBB feasibility
    say("== Per-object coverage in the LIVE map (truth-associated, +-0.08 m) ==")
    hdr = (f"  {'id':10s} {'kind':7s} {'pts':>5s} {'nn_med':>7s} {'zspan':>6s} "
           f"{'truth_size':>13s} {'pca_size(p95)':>16s} {'ctr_err':>8s} "
           f"{'yaw_err':>8s}")
    say(hdr)
    objects_out = []
    for obj in world.objects:
        obs = obj.boxes()
        if not obs:
            continue
        mask = np.zeros(len(cloud), dtype=bool)
        for b in obs:
            mask |= inside_box(cloud, b)
        sub = cloud[mask]
        ent = catalog.get(obj.kind)
        fx0, fx1, fy0, fy1 = ent.footprint()
        truth_size = (fx1 - fx0, fy1 - fy0)
        rec = {"id": obj.id or obj.kind, "kind": obj.kind,
               "truth_boxes": len(obs),
               "truth_xy": [obj.x, obj.y], "truth_yaw_deg": math.degrees(obj.yaw),
               "truth_size_m": [round(truth_size[0], 3), round(truth_size[1], 3)],
               "truth_height_m": round(ent.height(), 3),
               "points": int(len(sub))}
        if len(sub) >= 10:
            # nearest-neighbour spacing inside the object's own points
            from scipy.spatial import cKDTree
            uxy = np.unique(sub[:, :2], axis=0)   # collapse vertical stacks
            tree = cKDTree(uxy)
            dd, _ = tree.query(uxy, k=2)
            nn = dd[:, 1] if len(uxy) > 1 else np.zeros(1)
            o = pca_obb_xy(sub)
            # footprint centre in world, from catalog local bounds
            lx = (fx0 + fx1) / 2.0
            ly = (fy0 + fy1) / 2.0
            c_, s_ = math.cos(obj.yaw), math.sin(obj.yaw)
            tc = (obj.x + lx * c_ - ly * s_, obj.y + lx * s_ + ly * c_)
            ctr_err = math.hypot(o["center"][0] - tc[0], o["center"][1] - tc[1])
            dyaw = (o["yaw_deg"] - math.degrees(obj.yaw) + 45.0) % 90.0 - 45.0
            rec.update({
                "nn_median_m": round(float(np.median(nn)), 3),
                "z_observed": [round(float(sub[:, 2].min()), 3),
                               round(float(sub[:, 2].max()), 3)],
                "pca": {k: o[k] for k in ("length_p95_p05", "width_p95_p05",
                                          "length_max", "width_max", "yaw_deg",
                                          "eig_ratio")},
                "center": [round(o["center"][0], 3), round(o["center"][1], 3)],
                "center_error_m": round(ctr_err, 3),
                "yaw_error_deg_mod90": round(dyaw, 2),
                "size_p95_error_m": [round(o["length_p95_p05"] - truth_size[0], 3),
                                     round(o["width_p95_p05"] - truth_size[1], 3)],
            })
            say(f"  {rec['id']:10s} {rec['kind']:7s} {rec['points']:5d} "
                f"{rec['nn_median_m']:7.3f} {rec['z_observed'][1]-rec['z_observed'][0]:6.2f} "
                f"{truth_size[0]:.2f}x{truth_size[1]:.2f}   "
                f"{o['length_p95_p05']:.2f}x{o['width_p95_p05']:.2f}       "
                f"{ctr_err:8.2f} {dyaw:8.1f}")
        else:
            say(f"  {rec['id']:10s} {rec['kind']:7s} {rec['points']:5d}   "
                f"<-- too few points to fit a box")
        objects_out.append(rec)
    report["objects"] = objects_out
    say()

    # -- how many objects would even be discovered (count with enough points)
    enough = [o for o in objects_out if o["points"] >= 30]
    report["object_counts"] = {
        "truth_objects": len(objects_out),
        "with_any_points": sum(1 for o in objects_out if o["points"] > 0),
        "with_ge_30_points": len(enough),
        "with_ge_100_points": sum(1 for o in objects_out if o["points"] >= 100),
    }
    say(f"== Discovery potential: {report['object_counts']} ==")
    say()

    # -- dense-object separability (DBSCAN eps sanity)
    say("== Point spacing (chooses DBSCAN eps) ==")
    band = cloud[(cloud[:, 2] >= 0.20) & (cloud[:, 2] <= 0.95)]  # world z inside safety band
    if len(band) > 10:
        from scipy.spatial import cKDTree
        uxy = np.unique(band[:, :2], axis=0)
        tree = cKDTree(uxy)
        dd, _ = tree.query(uxy, k=2)
        nn = dd[:, 1] if len(uxy) > 1 else np.zeros(1)
        report["_unique_xy_cells"] = int(len(uxy))
        report["spacing"] = {
            "band_points": int(len(band)),
            "unique_xy_cells": int(len(uxy)),
            "nn_p10": round(float(np.percentile(nn, 10)), 3),
            "nn_median": round(float(np.median(nn)), 3),
            "nn_p90": round(float(np.percentile(nn, 90)), 3),
        }
        say(f"  obstacle-band points world z in [0.20,0.95]: {len(band)}")
        say(f"  2-D nearest-neighbour distance: p10={report['spacing']['nn_p10']} "
            f"median={report['spacing']['nn_median']} p90={report['spacing']['nn_p90']} m")
    say()

    report["note"] = ("live map is the accumulated, odometry-smeared map measured in "
                      "probe 01; association uses ground truth, so these are an upper "
                      "bound on what unguided clustering can achieve")
    (OUT / "03_live_map_vs_truth.txt").write_text("\n".join(text) + "\n",
                                                 encoding="utf-8")
    (OUT / "03_live_map_vs_truth.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
