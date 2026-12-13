"""05_wall_removal_then_clustering.py -- the pipeline DBSCAN needs to work at all.

Probe 04 showed the decisive fact: plain DBSCAN on the LIVE map puts ~28,700 of 39,000
points into ONE cluster, because the odometry-smeared walls are continuous and every
object near a wall is connected to it.  So the design cannot be "voxel downsample ->
DBSCAN"; something must remove the room shell first.

This probe measures the candidate: detect long straight lines in the tall-point band
(walls are the only long structures; the room has 4 outer walls + 1 partition),
remove points within `wt` of those lines, then run DBSCAN on what is left and compare
against ground truth.  Also reports minAreaRect OBB errors on the recovered clusters.

Read-only; output to out/05_*.txt/.json

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/lidar_nav/probe/05_wall_removal_then_clustering.py
"""
from __future__ import annotations

import json
import math
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import DBSCAN

sys.path.insert(0, "/home/student/go2-agent")
from apps.sim import catalog  # noqa: E402
from apps.sim.world import World  # noqa: E402

BASE = "http://127.0.0.1:8800"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

RES = 0.05
WALL_BAND = (0.80, 2.40)   # tall structures only: walls + the tallest furniture
WALL_THRESH = 0.12         # points this close to a detected line count as wall


def get(path: str):
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def truth_objs(world) -> list[dict]:
    out = []
    for o in world.objects:
        ent = catalog.get(o.kind)
        if ent is None:
            continue
        fx0, fx1, fy0, fy1 = ent.footprint()
        lx, ly = (fx0 + fx1) / 2.0, (fy0 + fy1) / 2.0
        c, s = math.cos(o.yaw), math.sin(o.yaw)
        out.append({"id": o.id or o.kind, "kind": o.kind,
                    "center": (o.x + lx * c - ly * s, o.y + lx * s + ly * c),
                    "size": (fx1 - fx0, fy1 - fy0),
                    "yaw_deg": math.degrees(o.yaw), "height": ent.height()})
    return out


def seg_dist(pts: np.ndarray, a, b) -> np.ndarray:
    """Distance from points to the segment a-b (vectorised)."""
    ab = np.array(b) - np.array(a)
    L2 = float(ab @ ab)
    if L2 <= 1e-12:
        return np.linalg.norm(pts - np.array(a), axis=1)
    t = ((pts - np.array(a)) @ ab) / L2
    t = np.clip(t, 0.0, 1.0)
    proj = np.array(a) + t[:, None] * ab
    return np.linalg.norm(pts - proj, axis=1)


def merge_segments(segs: list[dict]) -> list[dict]:
    """Merge collinear/nearby Hough segments into longer lines."""
    lines: list[dict] = []
    for s in segs:
        ang = math.atan2(s["b"][1] - s["a"][1], s["b"][0] - s["a"][0])
        placed = False
        for ln in lines:
            dang = abs((ang - ln["angle"] + math.pi / 2) % math.pi - math.pi / 2)
            if dang > math.radians(5.0):
                continue
            # perpendicular distance of both endpoints to the existing line
            d1 = abs(math.sin(ln["angle"]) * (s["a"][0] - ln["a"][0]) -
                     math.cos(ln["angle"]) * (s["a"][1] - ln["a"][1]))
            d2 = abs(math.sin(ln["angle"]) * (s["b"][0] - ln["a"][0]) -
                     math.cos(ln["angle"]) * (s["b"][1] - ln["a"][1]))
            if d1 < 0.10 and d2 < 0.10:
                ln["segs"].append(s)
                placed = True
                break
        if not placed:
            lines.append({"angle": ang, "a": s["a"], "segs": [s]})
    out = []
    for ln in lines:
        allpts = [p for s in ln["segs"] for p in (s["a"], s["b"])]
        # order along the line direction
        d = (math.cos(ln["angle"]), math.sin(ln["angle"]))
        allpts.sort(key=lambda p: (p[0] - ln["a"][0]) * d[0] + (p[1] - ln["a"][1]) * d[1])
        a, b = allpts[0], allpts[-1]
        out.append({"a": a, "b": b, "angle_deg": math.degrees(ln["angle"]),
                    "length": math.hypot(b[0] - a[0], b[1] - a[1]),
                    "n_segments": len(ln["segs"])})
    return out


def footprint_contains(center, obj, pad: float = 0.30) -> bool:
    dx, dy = center[0] - obj["center"][0], center[1] - obj["center"][1]
    a = math.radians(-obj["yaw_deg"])
    lx = dx * math.cos(a) - dy * math.sin(a)
    ly = dx * math.sin(a) + dy * math.cos(a)
    return (abs(lx) <= obj["size"][0] / 2 + pad and
            abs(ly) <= obj["size"][1] / 2 + pad)


def main() -> None:
    report: dict = {"probe": "05_wall_removal_then_clustering",
                    "res": RES, "wall_band": WALL_BAND, "wall_thresh": WALL_THRESH}
    text: list[str] = []

    def say(s: str = "") -> None:
        text.append(s)

    god = get("/sim/god?limit=300000")
    world_d = get("/sim/world")
    cloud = np.asarray(god["cloud"], dtype=float)
    world = World()
    world.load_dict(world_d)
    objs = truth_objs(world)
    solid = cloud[(cloud[:, 2] >= 0.10) & (cloud[:, 2] <= 2.45)]
    say(f"== Input: live map {len(cloud)} points; above floor -> {len(solid)} ==")

    # -- 1. rasterise the tall band and find lines
    band = cloud[(cloud[:, 2] >= WALL_BAND[0]) & (cloud[:, 2] <= WALL_BAND[1])]
    x0, y0 = band[:, 0].min() - 0.5, band[:, 1].min() - 0.5
    H = int((band[:, 1].max() - y0) / RES) + 2
    Wd = int((band[:, 0].max() - x0) / RES) + 2
    img = np.zeros((H, Wd), dtype=np.uint8)
    ij = ((band[:, 0] - x0) / RES).astype(int)
    ik = ((band[:, 1] - y0) / RES).astype(int)
    img[np.clip(ik, 0, H - 1), np.clip(ij, 0, Wd - 1)] = 255
    report["wall_band_points"] = int(len(band))
    report["image_shape"] = [H, Wd]
    segs_raw = cv2.HoughLinesP(img, 1, np.pi / 180, threshold=40,
                               minLineLength=int(1.2 / RES),
                               maxLineGap=int(0.12 / RES))
    say(f"  tall band z in {WALL_BAND}: {len(band)} points -> {H}x{Wd} image at "
        f"{RES} m; HoughLinesP segments: {0 if segs_raw is None else len(segs_raw)}")
    if segs_raw is None:
        report["lines"] = []
        (OUT / "05_wall_removal_then_clustering.txt").write_text(
            "\n".join(text + ["  no lines found"]) + "\n", encoding="utf-8")
        return
    segs = []
    for s in segs_raw:
        ax, ay, bx, by = s[0]
        segs.append({"a": (float(x0 + ax * RES), float(y0 + ay * RES)),
                     "b": (float(x0 + bx * RES), float(y0 + by * RES))})
    lines = [ln for ln in merge_segments(segs) if ln["length"] >= 1.2]
    lines.sort(key=lambda l: -l["length"])
    report["lines"] = [{"a": [round(l["a"][0], 2), round(l["a"][1], 2)],
                        "b": [round(l["b"][0], 2), round(l["b"][1], 2)],
                        "angle_deg": round(l["angle_deg"], 1),
                        "length": round(l["length"], 2),
                        "n_segments": l["n_segments"]} for l in lines]
    say(f"  merged into {len(lines)} lines (length >= 1.2 m):")
    for l in lines:
        say(f"    angle={l['angle_deg']:6.1f} deg length={l['length']:5.2f} m "
            f"from ({l['a'][0]:6.2f},{l['a'][1]:6.2f}) to "
            f"({l['b'][0]:6.2f},{l['b'][1]:6.2f})")
    say()

    # -- 2. remove points near those lines
    dmin = np.full(len(solid), np.inf)
    for l in lines:
        dmin = np.minimum(dmin, seg_dist(solid[:, :2], l["a"], l["b"]))
    wall_mask = dmin < WALL_THRESH
    kept = solid[~wall_mask]
    report["wall_removal"] = {
        "wall_points": int(wall_mask.sum()),
        "kept_points": int(len(kept)),
        "removed_frac": round(float(wall_mask.mean()), 3),
    }
    say(f"== Wall removal at {WALL_THRESH} m: removed {int(wall_mask.sum())} "
        f"({100*wall_mask.mean():.1f}%), kept {len(kept)} ==")
    # Which truth object points survive?  Adjacent-to-wall objects lose some.
    say("  per-object surviving points (truth association +-0.10 m):")
    for o in objs:
        dx, dy = solid[:, 0] - o["center"][0], solid[:, 1] - o["center"][1]
        a = math.radians(-o["yaw_deg"])
        lx = dx * math.cos(a) - dy * math.sin(a)
        ly = dx * math.sin(a) + dy * math.cos(a)
        m = ((np.abs(lx) <= o["size"][0] / 2 + 0.10) &
             (np.abs(ly) <= o["size"][1] / 2 + 0.10))
        before = int(m.sum())
        after = int((m & ~wall_mask).sum())
        say(f"    {o['id']:10s} {before:5d} -> {after:5d}"
            + ("   (>=90% lost)" if before and after < 0.1 * before else ""))
    say()

    # -- 3. DBSCAN sweep on the wall-removed points
    sweep = []
    for eps in (0.08, 0.10, 0.12, 0.15, 0.20):
        labels = DBSCAN(eps=eps, min_samples=5).fit_predict(kept[:, :2])
        clusters = []
        for u in np.unique(labels):
            if u == -1:
                continue
            pts = kept[labels == u]
            if len(pts) < 20:
                continue
            cen = pts[:, :2].mean(axis=0)
            matched = [o["id"] for o in objs if footprint_contains(cen, o)]
            clusters.append({"n": int(len(pts)),
                             "centre": [round(float(cen[0]), 2),
                                        round(float(cen[1]), 2)],
                             "z": [round(float(pts[:, 2].min()), 2),
                                   round(float(pts[:, 2].max()), 2)],
                             "matched": matched})
        clusters.sort(key=lambda c: -c["n"])
        found = set(m for c in clusters for m in c["matched"])
        sweep.append({"eps": eps, "clusters": len(clusters),
                      "noise_frac": round(float((labels == -1).mean()), 3),
                      "objects_found": sorted(found),
                      "objects_found_count": len(found),
                      "clusters_matched": sum(1 for c in clusters if c["matched"]),
                      "largest": clusters[0]["n"] if clusters else 0,
                      "detail": clusters[:15]})
    report["dbscan_after_wall_removal"] = sweep
    say(f"== DBSCAN after wall removal ==")
    say(f"  {'eps':>4s} {'clusters>=20':>12s} {'noise%':>6s} {'objs found':>10s} "
        f"{'largest':>8s}")
    for r in sweep:
        say(f"  {r['eps']:4.2f} {r['clusters']:12d} {100*r['noise_frac']:5.1f}% "
            f"{r['objects_found_count']:10d} {r['largest']:8d}")
    say()

    # -- 4. minAreaRect OBB on the best setting
    best = [r for r in sweep if r["eps"] == 0.12][0]
    say("== OBB (cv2.minAreaRect) on wall-removed clusters, eps=0.12 ==")
    labels = DBSCAN(eps=0.12, min_samples=5).fit_predict(kept[:, :2])
    say(f"  {'truth id':10s} {'cluster pts':>11s} {'ctr err':>7s} {'yaw err':>7s} "
        f"{'L err':>6s} {'W err':>6s} {'H err':>6s}")
    rows = []
    for o in objs:
        best_c = None
        for u in np.unique(labels):
            if u == -1:
                continue
            pts = kept[labels == u]
            if len(pts) < 20:
                continue
            cen = pts[:, :2].mean(axis=0)
            if footprint_contains(cen, o):
                if best_c is None or len(pts) > len(kept[labels == best_c]):
                    best_c = u
        if best_c is None:
            say(f"  {o['id']:10s} {'--':>11s}   not recovered")
            continue
        pts = kept[labels == best_c]
        xy = pts[:, :2].astype(np.float32)
        (cx, cy), (w, h), ang = cv2.minAreaRect(xy)
        if w < h:
            w, h, ang = h, w, ang + 90.0
        dyaw = (ang - o["yaw_deg"] + 45.0) % 90.0 - 45.0
        ctr = math.hypot(cx - o["center"][0], cy - o["center"][1])
        le, we = w - o["size"][0], h - o["size"][1]
        he = float(pts[:, 2].max() - pts[:, 2].min()) + 0.10 - o["height"]
        say(f"  {o['id']:10s} {len(pts):11d} {ctr:7.2f} {dyaw:7.1f} "
            f"{le:6.2f} {we:6.2f} {he:6.2f}")
        rows.append({"id": o["id"], "points": int(len(pts)),
                     "center_error_m": round(ctr, 3),
                     "yaw_error_deg": round(float(dyaw), 2),
                     "length_error_m": round(float(le), 3),
                     "width_error_m": round(float(we), 3),
                     "height_error_m": round(he, 3),
                     "rect_center": [round(float(cx), 2), round(float(cy), 2)],
                     "rect_size": [round(float(w), 2), round(float(h), 2)],
                     "rect_yaw_deg": round(float(ang), 1)})
    report["obb_rows"] = rows
    (OUT / "05_wall_removal_then_clustering.txt").write_text("\n".join(text) + "\n",
                                                            encoding="utf-8")
    (OUT / "05_wall_removal_then_clustering.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
