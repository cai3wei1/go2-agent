"""04_clustering_feasibility.py -- choose DBSCAN / OBB parameters from measurements.

Question this answers: on the LIVE map (smeared, 42k voxels), can Euclidean/DBSCAN
clustering recover the ground-truth objects, and how sensitive is it to eps and
min_samples?  It also compares PCA oriented boxes with OpenCV minAreaRect on the
same clusters, so the DESIGN.md OBB choice is based on data rather than preference.

Ground truth comes from apps.sim.world + apps.sim.catalog, imported in process.
Read-only GETs; nothing is written to the services.

Outputs: out/04_clustering_feasibility.txt / .json

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/lidar_nav/probe/04_clustering_feasibility.py
"""
from __future__ import annotations

import json
import math
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

sys.path.insert(0, "/home/student/go2-agent")
from apps.sim import catalog  # noqa: E402
from apps.sim.world import World  # noqa: E402

BASE = "http://127.0.0.1:8800"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

WALL_T = 0.12
ROOM_INNER = (-4.44, 4.44, -2.94, 2.94)


def get(path: str):
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def truth_obb(obj) -> dict:
    """Ground-truth oriented footprint of one SimObject, from the catalog."""
    ent = catalog.get(obj.kind)
    if ent is None:
        return {}
    fx0, fx1, fy0, fy1 = ent.footprint()
    lx, ly = (fx0 + fx1) / 2.0, (fy0 + fy1) / 2.0
    c, s = math.cos(obj.yaw), math.sin(obj.yaw)
    return {"id": obj.id or obj.kind, "kind": obj.kind,
            "center": (obj.x + lx * c - ly * s, obj.y + lx * s + ly * c),
            "size": (fx1 - fx0, fy1 - fy0), "yaw_deg": math.degrees(obj.yaw),
            "height": ent.height()}


def wall_gap_table(world) -> list[dict]:
    """Horizontal gap between each object's footprint and the nearest room wall face."""
    out = []
    for obj in world.objects:
        ent = catalog.get(obj.kind)
        if ent is None:
            continue
        fx0, fx1, fy0, fy1 = ent.footprint()
        pts = []
        for lx in (fx0, fx1):
            for ly in (fy0, fy1):
                c, s = math.cos(obj.yaw), math.sin(obj.yaw)
                pts.append((obj.x + lx * c - ly * s, obj.y + lx * s + ly * c))
        gap = min(min(p[0] - ROOM_INNER[0], ROOM_INNER[1] - p[0],
                      p[1] - ROOM_INNER[2], ROOM_INNER[3] - p[1]) for p in pts)
        out.append({"id": obj.id or obj.kind, "kind": obj.kind,
                    "wall_gap_m": round(gap, 3)})
    return out


def pca_obb(pts: np.ndarray) -> dict:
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
    return {"yaw_deg": math.degrees(yaw),
            "size": (float(lx.max() - lx.min()), float(ly.max() - ly.min())),
            "size_p95": (float(np.percentile(lx, 95) - np.percentile(lx, 5)),
                         float(np.percentile(ly, 95) - np.percentile(ly, 5)))}


def rect_obb(pts: np.ndarray) -> dict:
    xy = pts[:, :2].astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(xy)
    # Normalise to a length >= width convention, yaw of the long axis.
    if w < h:
        w, h = h, w
        ang += 90.0
    return {"center": (float(cx), float(cy)), "yaw_deg": ang,
            "size": (float(w), float(h))}


def main() -> None:
    report: dict = {"probe": "04_clustering_feasibility"}
    text: list[str] = []

    def say(s: str = "") -> None:
        text.append(s)

    god = get("/sim/god?limit=300000")
    world_d = get("/sim/world")
    cloud = np.asarray(god["cloud"], dtype=float)
    world = World()
    world.load_dict(world_d)
    objs = [truth_obb(o) for o in world.objects if o.boxes()]
    report["truth_objects"] = objs
    report["truth_box_counts"] = {(o.id or o.kind): len(o.boxes()) for o in world.objects}
    report["truth_objects_with_zero_boxes"] = [
        (o.id or o.kind) for o in world.objects if not o.boxes()]

    say("== Ground truth bookkeeping ==")
    say(f"  seed objects: {len(world.objects)}; objects with collidable boxes: "
        f"{len(objs)}; no boxes: {report['truth_objects_with_zero_boxes']} "
        f"(the closed door is one: catalog.get('door') is None, and "
        f"world.SimObject.boxes() returns [] before reaching its door branch)")
    for o in objs:
        say(f"    {o['id']:10s} {o['kind']:7s} centre=({o['center'][0]:.2f},"
            f"{o['center'][1]:.2f}) size={o['size'][0]:.2f}x{o['size'][1]:.2f} "
            f"yaw={o['yaw_deg']:.1f} height={o['height']:.2f}")
    say()

    # -- wall proximity: the reason plain DBSCAN cannot just be run on everything
    gaps = wall_gap_table(world)
    report["wall_gaps"] = gaps
    say("== Object-to-wall gap (why wall removal must come before clustering) ==")
    for g in sorted(gaps, key=lambda g: g["wall_gap_m"]):
        flag = "  <-- within one 0.05 voxel + tolerance, DBSCAN will merge with wall" \
            if g["wall_gap_m"] < 0.15 else ""
        say(f"  {g['id']:10s} gap={g['wall_gap_m']:.3f} m{flag}")
    say()

    # -- preprocessing: drop the floor, keep everything above it
    solid = cloud[(cloud[:, 2] >= 0.10) & (cloud[:, 2] <= 2.45)]
    report["preprocess"] = {"map_points": int(len(cloud)),
                            "points_used": int(len(solid))}
    say(f"== Clustering input: world z in [0.10, 2.45] -> {len(solid)} points "
        f"(floor and ceiling removed) ==")

    # Match criterion: cluster centre inside the truth footprint inflated by 0.30 m,
    # and at least 15 points.  That is deliberately generous; it measures whether a
    # cluster lands on an object, not how accurate the fit is.
    results = []
    for eps in (0.08, 0.10, 0.12, 0.15, 0.20):
        for min_samples in (3, 5, 10):
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(
                solid[:, :2])
            uniq = [u for u in np.unique(labels) if u != -1]
            clusters = []
            for u in uniq:
                pts = solid[labels == u]
                if len(pts) < 15:
                    continue
                cen = pts[:, :2].mean(axis=0)
                matched = []
                for o in objs:
                    c = o["center"]
                    half = (o["size"][0] / 2.0 + 0.30, o["size"][1] / 2.0 + 0.30)
                    dx, dy = cen[0] - c[0], cen[1] - c[1]
                    a = math.radians(-o["yaw_deg"])
                    lx = dx * math.cos(a) - dy * math.sin(a)
                    ly = dx * math.sin(a) + dy * math.cos(a)
                    if abs(lx) <= half[0] and abs(ly) <= half[1]:
                        matched.append(o["id"])
                clusters.append({"n": int(len(pts)), "centre": [round(float(cen[0]), 2),
                                                               round(float(cen[1]), 2)],
                                 "z": [round(float(pts[:, 2].min()), 2),
                                       round(float(pts[:, 2].max()), 2)],
                                 "matched": matched})
            clusters.sort(key=lambda c: -c["n"])
            found = set(m for c in clusters for m in c["matched"])
            merged = [c for c in clusters if len(c["matched"]) >= 2]
            res = {"eps": eps, "min_samples": min_samples,
                   "clusters_ge15": len(clusters),
                   "noise_frac": round(float((labels == -1).mean()), 3),
                   "objects_found": sorted(found),
                   "objects_found_count": len(found),
                   "clusters_merged_multiple_objects": len(merged),
                   "largest_cluster": clusters[0]["n"] if clusters else 0,
                   "clusters": clusters[:12]}
            results.append(res)
    report["dbscan_sweep"] = results
    say(f"  {'eps':>4s} {'min_s':>5s} {'clusters':>8s} {'noise%':>6s} "
        f"{'objs found':>10s} {'merged':>6s} {'largest':>8s}")
    for r in results:
        say(f"  {r['eps']:4.2f} {r['min_samples']:5d} {r['clusters_ge15']:8d} "
            f"{100*r['noise_frac']:5.1f}% {r['objects_found_count']:10d} "
            f"{r['clusters_merged_multiple_objects']:6d} {r['largest_cluster']:8d}")
    say()

    # -- OBB method comparison on a mid-range setting
    best = [r for r in results if r["eps"] == 0.12 and r["min_samples"] == 5][0]
    labels = DBSCAN(eps=0.12, min_samples=5).fit_predict(solid[:, :2])
    say("== OBB method comparison on eps=0.12, min_samples=5 ==")
    say(f"  {'object':10s} {'pts':>4s} {'method':7s} {'yaw_err':>8s} "
        f"{'L_err':>7s} {'W_err':>7s}")
    cmp_rows = []
    for o in objs:
        # points associated with the object's truth footprint (+0.20 m)
        d = solid[:, :2]
        dx, dy = d[:, 0] - o["center"][0], d[:, 1] - o["center"][1]
        a = math.radians(-o["yaw_deg"])
        lx = dx * math.cos(a) - dy * math.sin(a)
        ly = dx * math.sin(a) + dy * math.cos(a)
        m = ((np.abs(lx) <= o["size"][0] / 2 + 0.20) &
             (np.abs(ly) <= o["size"][1] / 2 + 0.20))
        pts = solid[m]
        if len(pts) < 20:
            say(f"  {o['id']:10s} {len(pts):4d}  -- too few points")
            continue
        for name, fn in (("PCA", pca_obb), ("minRect", rect_obb)):
            b = fn(pts)
            dyaw = (b["yaw_deg"] - o["yaw_deg"] + 45.0) % 90.0 - 45.0
            size = b.get("size_p95", b.get("size"))
            le = size[0] - o["size"][0]
            we = size[1] - o["size"][1]
            say(f"  {o['id']:10s} {len(pts):4d} {name:7s} {dyaw:8.1f} "
                f"{le:7.2f} {we:7.2f}")
            cmp_rows.append({"id": o["id"], "method": name, "points": int(len(pts)),
                             "yaw_err_deg": round(float(dyaw), 2),
                             "length_err_m": round(float(le), 3),
                             "width_err_m": round(float(we), 3)})
    report["obb_comparison"] = cmp_rows
    say()

    report["note"] = ("association for the OBB comparison uses ground truth, so these "
                      "are optimistic; the DBSCAN sweep uses no truth for clustering")
    (OUT / "04_clustering_feasibility.txt").write_text("\n".join(text) + "\n",
                                                      encoding="utf-8")
    (OUT / "04_clustering_feasibility.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
