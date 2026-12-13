"""bench_map.py -- stage 3 benchmark: multi-frame semantic map, clean vs drifting maps.

What it does, on the CACHED per-pose captures from stage 2 (or by capturing them again
with `--recapture`, so it also runs from zero):

  1. BUILD FRAMES: each `POST /sim/reset` pose in `data/capture_*.npz` gives one
     perception frame (its per-pose point cloud).  Clean frames are per-pose corrected
     to the truth frame; drift frames stay in the odometry frame and are aligned for
     scoring with the same wall fit as stage 2 (D16).
  2. FUSION: feed all frames through `semantic_map.SemanticMap` in order and score the
     final map against the 10 ground-truth objects:
       - duplicate-entry rate (same object ending up as 2+ entries), extra entries,
         wrong-merge rate (one entry claiming 2+ different objects), unmatched entries;
       - map fidelity (centre / size / yaw errors) vs a single-pass perception on the
         merged map (the stage-2 numbers);
       - persistence round-trip (save -> load -> compare).
  3. DYNAMICS: an object is removed from a repeated-viewpoint sequence, and another is
     added; report how many perception frames the map takes to go stale / drop it / add
     and confirm it.
  4. QUERY PERFORMANCE: 1000-entry synthetic map, median/p90 latency of query_all,
     query_near, query_by_kind, query_at.

Only simulation.  No real-robot data is involved.

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/lidar_nav/bench_map.py --dataset all
    myenv/bin/python plugins/lidar_nav/bench_map.py --dataset all --recapture

Outputs: plugins/lidar_nav/out/map_metrics.json / map_metrics.md
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import bench as B  # noqa: E402
import perception as P  # noqa: E402
from semantic_map import MAP_SCHEMA_VERSION, MapConfig, SemanticMap  # noqa: E402

DATA = HERE / "data"
OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

TRASH_TARGET = "trash"
ADD_TARGET_XY = (-3.0, -0.8)     # verified free of truth objects and far from walls
DYNAMICS_REMOVE_FRAME = 5
DYNAMICS_ADD_FRAME = 3
DYNAMICS_LEN = 18


# ---------------------------------------------------------------------------
# capture reuse / from-zero capture
# ---------------------------------------------------------------------------

def _select_poses(max_poses: int = 10):
    world, truth = B.load_truth()
    poses, info = B.select_poses(world, truth, max_poses=max_poses)
    return world, truth, poses, info


def ensure_captures(args) -> tuple[list[dict], list[dict], bool]:
    """Load cached captures; capture them if missing (or --recapture)."""
    world, truth, poses, _ = _select_poses(args.max_poses)
    svc = B.service_available()
    params_orig = B.http_get("/sim/params").get("params") if svc else None
    captured = False
    clean_rec = drift_rec = None

    if B.CLEAN_CAPTURE.exists() and not args.recapture:
        clean_rec = B.load_capture(B.CLEAN_CAPTURE)
    else:
        if not svc:
            raise SystemExit(f"no cached {B.CLEAN_CAPTURE} and 8800 unreachable")
        clean_rec = B._capture_round("clean", poses, copy.deepcopy(params_orig),
                                     args.settle, B.CLEAN_CAPTURE)
        captured = True
    if B.DRIFT_CAPTURE.exists() and not args.recapture:
        drift_rec = B.load_capture(B.DRIFT_CAPTURE)
    else:
        if not svc:
            raise SystemExit(f"no cached {B.DRIFT_CAPTURE} and 8800 unreachable")
        drift_rec = B._capture_drift_ramp(poses, params_orig, args.settle,
                                          B.DRIFT_CAPTURE)
        captured = True
    if captured and svc:
        try:
            B.http_put("/sim/params", params_orig)
            B.http_post("/sim/reset", {"x": 0.0, "y": 0.0, "yaw_deg": 0.0})
            print("[restore] simulator params restored; map reset at spawn")
        except Exception as exc:  # noqa: BLE001
            print(f"[restore] WARNING {type(exc).__name__}: {exc}")
    return clean_rec, drift_rec, captured


# ---------------------------------------------------------------------------
# per-pose frames
# ---------------------------------------------------------------------------

def clean_frames(records: list[dict]) -> list[tuple[np.ndarray, tuple[float, float, float]]]:
    """One world-frame, truth-aligned point cloud per reset pose (stage-2 method)."""
    frames = []
    for r in records:
        world = P.body_to_world(
            r["body"], P.Pose(float(r["odom"][0]), float(r["odom"][1]),
                              float(r["odom"][2])))
        t = (float(r["true"][0]), float(r["true"][1]))
        pts = B._rot_about(world, float(r["eps_rad"]), t)
        pose = (t[0], t[1], float(r["true"][2]))
        frames.append((pts, pose))
    return frames


def drift_frames(records: list[dict]) -> list[tuple[np.ndarray, tuple[float, float, float]]]:
    """One odometry-frame point cloud per reset pose (what the driver stored)."""
    frames = []
    for r in records:
        pts = P.body_to_world(
            r["body"], P.Pose(float(r["odom"][0]), float(r["odom"][1]),
                              float(r["odom"][2])))
        frames.append((pts, (float(r["odom"][0]), float(r["odom"][1]),
                             float(r["odom"][2]))))
    return frames


# ---------------------------------------------------------------------------
# frame sequence -> semantic map
# ---------------------------------------------------------------------------

def cumulative_frames(frames):
    """Turn per-pose clouds into the growing accumulated map the plugin actually sees.

    The driver's `/lidar/points` returns the whole accumulated map (stage 1), so at
    perception cycle k the robot sees the union of the first k per-pose clouds, not one
    disjoint scan.  Dedupe to 5 cm so the frame sizes match the server's voxel set.
    """
    acc = []
    out = []
    for pts, pose in frames:
        acc.append(pts)
        merged = P.dedupe_voxels(np.concatenate(acc, axis=0), 0.05)
        out.append((merged, pose))
    return out


def run_frames(frames, cfg: P.PerceptionConfig, map_cfg: MapConfig,
               wall_use: bool = True,
               forced: Optional[dict[int, np.ndarray]] = None
               ) -> tuple[SemanticMap, list[dict]]:
    """Feed the growing map after each reset pose through perception + map."""
    smap = SemanticMap(map_cfg)
    reports = []
    cum = cumulative_frames(frames)
    for i, (pts, pose) in enumerate(cum):
        data = forced[i] if forced and i in forced else pts
        dets, diag = P.perceive_world(data, cfg)
        rep = smap.update(dets, pose=pose, now=float(i) * 0.5,
                          wall_lines=diag.wall_lines if wall_use else None)
        rep["frame"] = i
        rep["n_points"] = int(len(data))
        rep["n_detections"] = int(len(dets))
        rep["n_wall_lines"] = int(diag.n_wall_lines)
        reports.append(rep)
    return smap, reports


# ---------------------------------------------------------------------------
# scoring the map against ground truth
# ---------------------------------------------------------------------------

def _transform_xy_yaw(x: float, y: float, yaw: float, align: Optional[dict]
                      ) -> tuple[float, float, float]:
    if align is None:
        return x, y, yaw
    th, dx, dy = align["theta_rad"], align["dx"], align["dy"]
    c, s = math.cos(th), math.sin(th)
    return c * x - s * y + dx, s * x + c * y + dy, yaw + th


def _entry_claims(o, cxy: tuple[float, float], truth: list[B.TruthObject],
                  pad: float = 0.15) -> list[str]:
    """Which truth object(s) does an entry represent?

    Strict on purpose: a chair pushed against a table (centre distance 0.90 m) must not
    be counted as "claiming" the table, or adjacency would look like a wrong merge.
    Centre inside the truth footprint (+0.15 m) or within 0.45 m of its centre.
    """
    out = []
    for t in truth:
        if (B._in_footprint(cxy[0], cxy[1], t, pad) or
                math.hypot(t.center[0] - cxy[0], t.center[1] - cxy[1]) <= 0.45):
            out.append(t.id)
    return out


def evaluate_map(smap: SemanticMap, truth: list[B.TruthObject],
                 align: Optional[dict]) -> dict[str, Any]:
    """Duplicate / wrong-merge / unmatched + fidelity of the late-stage map."""
    # correctness is scored on CONFIRMED entries (what the map asserts); tentative
    # entries are reported separately -- a fragment that never got a second sighting
    # is not yet part of the map.
    all_objects = list(smap.objects.values())
    tentative = sum(1 for o in all_objects if o.status == "tentative")
    stale = sum(1 for o in all_objects if o.status == "stale")
    entries = []
    for o in all_objects:
        if o.status != "confirmed":
            continue
        cx, cy, yaw = _transform_xy_yaw(o.center[0], o.center[1], o.yaw_rad, align)
        cxy = (cx, cy)
        entries.append({"id": o.id, "status": o.status, "kind": o.kind,
                        "subkind": o.subkind, "seen_count": o.seen_count,
                        "center": cxy, "yaw": yaw,
                        "size": tuple(o.size), "confidence": o.confidence,
                        "n_points": o.n_points})

    claims = [_entry_claims(e, e["center"], truth) for e in entries]
    truth_claims: dict[str, list[str]] = {t.id: [] for t in truth}
    for e, cl in zip(entries, claims):
        for tid in cl:
            truth_claims[tid].append(e["id"])

    claimed_truth = [tid for tid, ids in truth_claims.items() if ids]
    duplicate_ids = [tid for tid in claimed_truth if len(truth_claims[tid]) >= 2]
    extra_entries = sum(max(0, len(truth_claims[tid]) - 1) for tid in claimed_truth)
    wrong_merge = [e["id"] for e, cl in zip(entries, claims) if len(cl) >= 2]
    unmatched = [e["id"] for e, cl in zip(entries, claims) if not cl]

    # one-to-one matching for fidelity (nearest centre within 0.70 m)
    pairs = []
    for i, e in enumerate(entries):
        for t in truth:
            d = math.hypot(e["center"][0] - t.center[0],
                           e["center"][1] - t.center[1])
            if d <= 0.70:
                pairs.append((d, i, t))
    pairs.sort(key=lambda p: (p[0], p[1], p[2].id))
    used_e, used_t, matches = set(), set(), []
    for d, i, t in pairs:
        if i in used_e or t.id in used_t:
            continue
        used_e.add(i)
        used_t.add(t.id)
        matches.append((i, t))

    centre, size_l, size_w, size_h, yaw_err = [], [], [], [], []
    yaw_rel = []
    classes = ["cube", "chair", "table", "other"]
    matrix = {t: {q: 0 for q in classes} for t in classes}
    class_correct = 0
    per_object = []
    for i, t in matches:
        e = entries[i]
        ce = math.hypot(e["center"][0] - t.center[0], e["center"][1] - t.center[1])
        centre.append(ce)
        size_l.append(e["size"][0] - t.size[0])
        size_w.append(e["size"][1] - t.size[1])
        size_h.append(e["size"][2] - t.size[2])
        dyaw = B._wrap90_deg(e["yaw"] - t.yaw_rad)
        yaw_err.append(dyaw)
        matrix[t.cls][e["kind"]] = matrix[t.cls].get(e["kind"], 0) + 1
        if e["kind"] == t.cls:
            class_correct += 1
        truth_aspect = max(t.size[0], t.size[1]) / max(1e-6, min(t.size[0], t.size[1]))
        reliable = truth_aspect >= 1.2
        if reliable:
            yaw_rel.append(dyaw)
        per_object.append({
            "truth_id": t.id, "truth_kind": t.kind, "truth_class": t.cls,
            "entry_id": e["id"], "pred_class": e["kind"],
            "pred_subkind": e["subkind"], "status": e["status"],
            "seen_count": e["seen_count"], "n_points": e["n_points"],
            "center_error_m": round(ce, 3),
            "size_error_lwh_m": [round(size_l[-1], 3), round(size_w[-1], 3),
                                 round(size_h[-1], 3)],
            "yaw_error_deg": round(dyaw, 2), "yaw_reliable": reliable,
            "pred_center": [round(e["center"][0], 2), round(e["center"][1], 2)],
            "pred_size_lwh_m": [round(v, 2) for v in e["size"]],
        })

    return {
        "entries_total": len(entries),
        "entries_confirmed": len(entries),
        "entries_tentative": tentative,
        "entries_stale": stale,
        "truth_observed": len(claimed_truth),
        "truth_with_entry": len(used_t),
        "missed_ids": [t.id for t in truth if t.id not in used_t],
        "duplicate_truth_ids": duplicate_ids,
        "duplicate_entry_rate": (round(len(duplicate_ids) / max(1, len(claimed_truth)), 3)
                                 if claimed_truth else None),
        "extra_entries": extra_entries,
        "wrong_merge_entry_ids": wrong_merge,
        "wrong_merge_rate": (round(len(wrong_merge) / max(1, len(entries)), 3)
                             if entries else None),
        "unmatched_entry_ids": unmatched,
        "unmatched_entry_rate": (round(len(unmatched) / max(1, len(entries)), 3)
                                 if entries else None),
        "entries": [{
            "id": e["id"], "kind": e["kind"], "subkind": e["subkind"],
            "status": e["status"], "seen_count": e["seen_count"],
            "center": [round(e["center"][0], 3), round(e["center"][1], 3)],
            "size_lwh": [round(v, 3) for v in e["size"]],
            "yaw_deg": round(math.degrees(e["yaw"]), 2),
            "claims": claims[i],
        } for i, e in enumerate(entries)],
        "center_error_m": B._stats(centre),
        "size_error_l_m": B._stats(size_l),
        "size_error_w_m": B._stats(size_w),
        "size_error_h_m": B._stats(size_h),
        "size_abs_error_l_m": B._abs_stats(size_l),
        "size_abs_error_w_m": B._abs_stats(size_w),
        "size_abs_error_h_m": B._abs_stats(size_h),
        "yaw_error_reliable_deg": B._abs_stats(yaw_rel),
        "n_yaw_reliable": len(yaw_rel),
        "class_correct": class_correct,
        "class_total": len(matches),
        "class_accuracy": (round(class_correct / len(matches), 3)
                           if matches else None),
        "confusion_matrix": matrix,
        "per_object": per_object,
    }


def single_pass_reference(points: np.ndarray, truth, align,
                          cfg: P.PerceptionConfig) -> dict:
    dets, _ = P.perceive_world(points, cfg)
    return B.evaluate(dets, truth, align)


# ---------------------------------------------------------------------------
# dynamics: removal and addition
# ---------------------------------------------------------------------------

def _remove_object_points(points: np.ndarray, obj: B.TruthObject,
                          pad: float = 0.15) -> np.ndarray:
    c, s = math.cos(-obj.yaw_rad), math.sin(-obj.yaw_rad)
    dx = points[:, 0] - obj.center[0]
    dy = points[:, 1] - obj.center[1]
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    inside = ((np.abs(lx) <= obj.size[0] / 2 + pad) &
              (np.abs(ly) <= obj.size[1] / 2 + pad) &
              (points[:, 2] <= obj.size[2] + pad))
    return points[~inside]


def _best_frame_for_object(frames, obj: B.TruthObject) -> int:
    best_i, best_n = 0, -1
    for i, (pts, _) in enumerate(frames):
        c, s = math.cos(-obj.yaw_rad), math.sin(-obj.yaw_rad)
        dx = pts[:, 0] - obj.center[0]
        dy = pts[:, 1] - obj.center[1]
        lx = dx * c - dy * s
        ly = dx * s + dy * c
        n = int(((np.abs(lx) <= obj.size[0] / 2 + 0.10) &
                 (np.abs(ly) <= obj.size[1] / 2 + 0.10)).sum())
        if n > best_n:
            best_i, best_n = i, n
    return best_i


def _sample_box_surfaces(center, size, yaw_rad, step: float = 0.05
                         ) -> np.ndarray:
    """Lidar-like points on a box's four side faces and top (for the 'appear' test)."""
    L, W, H = size
    cx, cy = center
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    pts = []
    nx = max(2, int(L / step) + 1)
    ny = max(2, int(W / step) + 1)
    nz = max(2, int(H / step) + 1)
    for k in range(nz):
        z = H * k / (nz - 1)
        for t in np.linspace(-L / 2, L / 2, nx):
            for w in (-W / 2, W / 2):
                pts.append((t, w, z))
        for w in np.linspace(-W / 2, W / 2, ny):
            for t in (-L / 2, L / 2):
                pts.append((t, w, z))
    for t in np.linspace(-L / 2, L / 2, nx):
        for w in np.linspace(-W / 2, W / 2, ny):
            pts.append((t, w, H))
    arr = np.asarray(pts, dtype=float)
    out = np.empty_like(arr)
    out[:, 0] = cx + arr[:, 0] * c - arr[:, 1] * s
    out[:, 1] = cy + arr[:, 0] * s + arr[:, 1] * c
    out[:, 2] = arr[:, 2]
    return out


def dynamics(frames, truth: list[B.TruthObject], align: Optional[dict],
             cfg: P.PerceptionConfig, map_cfg: MapConfig) -> dict[str, Any]:
    """Removal and addition latency, in perception frames."""
    matches = [t for t in truth if t.id == TRASH_TARGET]
    if not matches:
        return {"skipped": f"no object with id {TRASH_TARGET!r} in this scene"}
    trash = matches[0]
    idx = _best_frame_for_object(frames, trash)
    base = np.asarray(frames[idx][0], dtype=float)
    pose = frames[idx][1]
    removed_pts = _remove_object_points(base, trash)
    n_removed = int(len(base) - len(removed_pts))

    # ---- removal: same viewpoint repeated; object vanishes at frame 5
    seq = [base] * DYNAMICS_REMOVE_FRAME + [removed_pts] * (DYNAMICS_LEN
                                                            - DYNAMICS_REMOVE_FRAME)
    smap = SemanticMap(map_cfg)
    stale_latency = removed_latency = None
    entry_trace = []
    for i, pts in enumerate(seq):
        dets, diag = P.perceive_world(pts, cfg)
        smap.update(dets, pose=pose, now=float(i) * 0.5, wall_lines=diag.wall_lines)
        live = [o for o in smap.objects.values()
                if o.status != "stale" and _entry_claims(
                    o, _transform_xy_yaw(o.center[0], o.center[1], o.yaw_rad, align)[:2],
                    [trash])]
        any_entry = [o for o in smap.objects.values()
                     if _entry_claims(o, _transform_xy_yaw(o.center[0], o.center[1],
                                                           o.yaw_rad, align)[:2],
                                      [trash])]
        entry_trace.append({"frame": i, "live_entries": len(live),
                            "entries": len(any_entry)})
        if i >= DYNAMICS_REMOVE_FRAME:
            if stale_latency is None and not live:
                stale_latency = i - DYNAMICS_REMOVE_FRAME + 1
            if removed_latency is None and not any_entry:
                removed_latency = i - DYNAMICS_REMOVE_FRAME + 1
    removal = {"frame_index": idx, "points_removed": n_removed,
               "stale_latency_frames": stale_latency,
               "removed_latency_frames": removed_latency,
               "trace": entry_trace}

    # ---- addition: new object appears at a free spot at frame 3
    new_size = (0.50, 0.50, 0.80)
    new_pts = _sample_box_surfaces(ADD_TARGET_XY, new_size, 0.0)
    combined = np.vstack([base, new_pts])
    seq = [base] * DYNAMICS_ADD_FRAME + [combined] * (DYNAMICS_LEN
                                                      - DYNAMICS_ADD_FRAME)
    smap = SemanticMap(map_cfg)
    confirmed_latency = None
    add_trace = []
    for i, pts in enumerate(seq):
        dets, diag = P.perceive_world(pts, cfg)
        smap.update(dets, pose=pose, now=float(i) * 0.5, wall_lines=diag.wall_lines)
        near = [o for o in smap.objects.values()
                if o.status != "stale" and
                math.hypot(o.center[0] - ADD_TARGET_XY[0],
                           o.center[1] - ADD_TARGET_XY[1]) <= 0.55]
        add_trace.append({"frame": i,
                          "entries_near_target": len(near),
                          "confirmed_near_target": sum(1 for o in near
                                                       if o.status == "confirmed")})
        if i >= DYNAMICS_ADD_FRAME and confirmed_latency is None:
            if any(o.status == "confirmed" for o in near):
                confirmed_latency = i - DYNAMICS_ADD_FRAME + 1
    addition = {"frame_index": idx, "target_xy": list(ADD_TARGET_XY),
                "new_object_size_lwh": list(new_size),
                "confirmed_latency_frames": confirmed_latency,
                "trace": add_trace}
    return {"removal": removal, "addition": addition,
            "note": ("same-viewpoint repetition isolates map dynamics from viewpoint "
                     "coverage; the removal point cloud is the real frame with the "
                     "trash bin's points deleted (pad 0.15 m); the addition point "
                     "cloud is the real frame plus box-surface samples at a free spot")}


# ---------------------------------------------------------------------------
# query performance (synthetic 1000-entry map)
# ---------------------------------------------------------------------------

def synthetic_map(n: int = 1000, seed: int = 0) -> SemanticMap:
    rng = np.random.default_rng(seed)
    cfg_map = MapConfig()
    cfg_map.confirm_hits = 1
    cfg_map.consolidate = False      # keep exactly n entries for the perf measurement
    smap = SemanticMap(cfg_map)
    kinds = ["cube", "chair", "table", "other"]
    dets = []
    for i in range(n):
        x = float(rng.uniform(-15.0, 15.0))
        y = float(rng.uniform(-15.0, 15.0))
        L = float(rng.uniform(0.25, 1.6))
        W = float(rng.uniform(0.20, L))
        H = float(rng.uniform(0.20, 1.80))
        box = P.OrientedBox(center=(x, y, H / 2.0), size=(L, W, H),
                            yaw_rad=float(rng.uniform(-math.pi / 2, math.pi / 2)),
                            z0=0.0, z1=H)
        dets.append(P.Detection(box=box, kind=str(rng.choice(kinds)),
                                subkind=None, confidence=0.8, n_points=50))
    smap.update(dets, pose=None, now=0.0)
    return smap


def _time_query(fn, iters: int) -> dict[str, Any]:
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e6)
    a = np.asarray(times)
    return {"iters": iters, "median_us": round(float(np.median(a)), 2),
            "p90_us": round(float(np.percentile(a, 90)), 2),
            "max_us": round(float(a.max()), 2)}


def query_performance(n_entries: int = 1000) -> dict[str, Any]:
    smap = synthetic_map(n_entries)
    res = {
        "entries": len(smap.objects),
        "query_all": _time_query(lambda: smap.query_all(), 2000),
        "query_near": _time_query(lambda: smap.query_near(0.0, 0.0, 5.0), 2000),
        "query_by_kind": _time_query(lambda: smap.query_by_kind("other"), 2000),
        "query_at": _time_query(lambda: smap.query_at(1.0, 1.0), 2000),
        "nearest": _time_query(lambda: smap.nearest(0.0, 0.0, max_distance=5.0),
                               2000),
    }
    return res


# ---------------------------------------------------------------------------
# persistence round-trip
# ---------------------------------------------------------------------------

def persistence_roundtrip(smap: SemanticMap) -> dict[str, Any]:
    path = OUT / "_map_roundtrip.json"
    smap.save(path)
    loaded = SemanticMap.load(path)
    ids_a = sorted(o.id for o in smap.query_all(True, True))
    ids_b = sorted(o.id for o in loaded.query_all(True, True))
    max_dc = 0.0
    for oid in ids_a:
        if oid in loaded.objects:
            a = smap.objects[oid].center
            b = loaded.objects[oid].center
            max_dc = max(max_dc, math.hypot(a[0] - b[0], a[1] - b[1]))
    path.unlink(missing_ok=True)
    return {"schema": MAP_SCHEMA_VERSION, "saved": path.name, "entries": len(ids_a),
            "reloaded_entries": len(ids_b), "ids_match": ids_a == ids_b,
            "max_center_diff_m": round(max_dc, 6)}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["clean", "drift", "all"], default="all")
    ap.add_argument("--settle", type=float, default=10.0)
    ap.add_argument("--max-poses", type=int, default=10)
    ap.add_argument("--recapture", action="store_true")
    ap.add_argument("--queries", type=int, default=1000,
                    help="entries for the query-performance synthetic map")
    args = ap.parse_args()

    t_start = time.time()
    clean_rec, drift_rec, captured = ensure_captures(args)
    world, truth = B.load_truth()
    print(f"[truth] {len(truth)} objects with geometry; closed door excluded (D15)")

    cfg = P.PerceptionConfig()
    map_cfg = MapConfig()
    results: dict[str, Any] = {
        "manifest": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "command": " ".join([sys.executable] + sys.argv),
            "sim_only": True,
            "dataset": args.dataset,
            "captured_now": captured,
            "truth_objects": [o.id for o in truth],
            "excluded_from_truth": ["door-north (no geometry in this build; D15)"],
            "map_config": {k: v for k, v in map_cfg.__dict__.items()},
            "schema": MAP_SCHEMA_VERSION,
            "dynamics": {
                "remove_object": TRASH_TARGET,
                "remove_frame": DYNAMICS_REMOVE_FRAME,
                "add_frame": DYNAMICS_ADD_FRAME,
                "add_target_xy": list(ADD_TARGET_XY),
            },
        }
    }

    sets: list[tuple[str, list[dict], list[tuple], Optional[dict]]] = []
    if args.dataset in ("clean", "all") and clean_rec is not None:
        frames = clean_frames(clean_rec)
        merged = B.build_clean_map(clean_rec)
        sets.append(("clean", clean_rec, frames, None))
        results["clean_reference_map_points"] = int(len(merged))
        results["clean_alignment"] = B.estimate_room_alignment(merged)
    if args.dataset in ("drift", "all") and drift_rec is not None:
        frames = drift_frames(drift_rec)
        merged = B.build_drift_map(drift_rec)
        align = B.estimate_room_alignment(merged)
        sets.append(("drift", drift_rec, frames, align))
        results["drift_reference_map_points"] = int(len(merged))
        results["drift_alignment"] = align

    for name, records, frames, align in sets:
        t0 = time.time()
        smap, reports = run_frames(frames, cfg, map_cfg, wall_use=True)
        ev = evaluate_map(smap, truth, align)
        merged_points = (B.build_clean_map(records) if name == "clean"
                         else B.build_drift_map(records))
        ref = single_pass_reference(merged_points, truth, align, cfg)
        dyn = dynamics(frames, truth, align, cfg, map_cfg)
        results[name] = {
            "frames": len(frames),
            "sensor_updates": [{"frame": r["frame"], "detections": r["n_detections"],
                                "entries": r["entries_total"],
                                "confirmed": r["entries_confirmed"],
                                "new_ids": r["new_ids"],
                                "removed_ids": r["removed_ids"]} for r in reports],
            "map": ev,
            "single_pass_reference": {
                "n_detections": ref["n_detections"],
                "n_matched": ref["n_matched_one_to_one"],
                "missed_ids": ref["missed_ids"],
                "center_error_m": ref["center_error_m"],
                "size_abs_error_l_m": ref["size_abs_error_l_m"],
                "size_abs_error_w_m": ref["size_abs_error_w_m"],
                "size_abs_error_h_m": ref["size_abs_error_h_m"],
                "yaw_error_reliable_deg": ref["yaw_error_reliable_deg"],
                "class_accuracy": ref["class_accuracy"],
                "false_alarms": len(ref["false_alarms"]),
            },
            "dynamics": dyn,
            "persistence": persistence_roundtrip(smap),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"[{name}] frames={len(frames)} entries={ev['entries_total']} "
              f"confirmed={ev['entries_confirmed']} matched={ev['truth_with_entry']}/"
              f"{len(truth)} dup_truth={ev['duplicate_truth_ids']} "
              f"wrong_merge={len(ev['wrong_merge_entry_ids'])} "
              f"unmatched={len(ev['unmatched_entry_ids'])} "
              f"center_median={ev['center_error_m']['median']} m")
        print(f"[{name}] reference single-pass: matched={ref['n_matched_one_to_one']} "
              f"center_median={ref['center_error_m']['median']} m")
        d = dyn
        if "skipped" in d:
            # The dynamics test needs a specific object that the hand-built room had.
            # In a scanned scene it may not exist; say so rather than crash.
            print(f"[{name}] dynamics: skipped ({d['skipped']})")
        else:
            print(f"[{name}] dynamics: "
                  f"removal stale={d['removal']['stale_latency_frames']} frames, "
                  f"removed={d['removal']['removed_latency_frames']} frames; "
                  f"addition confirmed={d['addition']['confirmed_latency_frames']} frames")

    qp = query_performance(args.queries)
    results["query_performance"] = qp
    print(f"[query] {qp['entries']} entries: query_all "
          f"{qp['query_all']['median_us']} us, query_near "
          f"{qp['query_near']['median_us']} us, query_at "
          f"{qp['query_at']['median_us']} us (median)")

    # a persistence round-trip on the synthetic 1000-entry map as well
    results["persistence_1000"] = persistence_roundtrip(synthetic_map(args.queries))
    results["meta"] = {"total_s": round(time.time() - t_start, 1)}
    (OUT / "map_metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(results)
    print(f"[done] {OUT/'map_metrics.json'} and {OUT/'map_metrics.md'} "
          f"({results['meta']['total_s']} s)")


def write_markdown(results: dict) -> None:
    L = ["# bench_map.py 输出（自动生成，数字与 out/map_metrics.json 一致）", "",
         f"- generated_at: {results['manifest']['generated_at']}",
         f"- command: `{results['manifest']['command']}`", ""]
    qp = results.get("query_performance") or {}
    for name in ("clean", "drift"):
        if name not in results:
            continue
        r = results[name]
        ev = r["map"]
        ref = r["single_pass_reference"]
        L += [f"## {name}", "",
              f"- frames: {r['frames']}",
              f"- map entries total/confirmed: {ev['entries_total']} / "
              f"{ev['entries_confirmed']} (tentative {ev['entries_tentative']})",
              f"- truth with entry: {ev['truth_with_entry']}/10; missed: "
              f"{ev['missed_ids']}",
              f"- duplicate-entry rate: {ev['duplicate_entry_rate']} "
              f"(truth ids {ev['duplicate_truth_ids']}); extra entries "
              f"{ev['extra_entries']}",
              f"- wrong-merge rate: {ev['wrong_merge_rate']} "
              f"(entries {ev['wrong_merge_entry_ids']})",
              f"- unmatched entries: {len(ev['unmatched_entry_ids'])} "
              f"(rate {ev['unmatched_entry_rate']})",
              f"- map centre error mean/median/p90/max: "
              f"{ev['center_error_m']['mean']} / {ev['center_error_m']['median']} / "
              f"{ev['center_error_m']['p90']} / {ev['center_error_m']['max']} m",
              f"- map |L|/|W|/|H| median: "
              f"{ev['size_abs_error_l_m']['median']} / "
              f"{ev['size_abs_error_w_m']['median']} / "
              f"{ev['size_abs_error_h_m']['median']} m",
              f"- map yaw |err| reliable: n={ev['n_yaw_reliable']} "
              f"median={ev['yaw_error_reliable_deg']['median']} "
              f"max={ev['yaw_error_reliable_deg']['max']} deg",
              f"- map class accuracy: {ev['class_accuracy']} "
              f"({ev['class_correct']}/{ev['class_total']})",
              f"- reference single-pass: matched {ref['n_matched']}, centre median "
              f"{ref['center_error_m']['median']} m, |L|/|W|/|H| median "
              f"{ref['size_abs_error_l_m']['median']} / "
              f"{ref['size_abs_error_w_m']['median']} / "
              f"{ref['size_abs_error_h_m']['median']} m",
              ("- dynamics: skipped (" + str(r['dynamics'].get('skipped')) + ")"
               if "skipped" in r['dynamics'] else
               f"- dynamics: removal stale latency "
               f"{r['dynamics']['removal']['stale_latency_frames']} frames, removed "
               f"latency {r['dynamics']['removal']['removed_latency_frames']} frames; "
               f"addition confirmed latency "
               f"{r['dynamics']['addition']['confirmed_latency_frames']} frames"),
              f"- persistence: entries {r['persistence']['entries']}, ids match "
              f"{r['persistence']['ids_match']}", ""]
        L.append("per-object:")
        L.append("")
        L.append("| truth id | entry | pred | status | seen | c_err(m) | yaw_err(deg) |"
                 " L/W/H err (m) |")
        L.append("|---|---|---|---|---|---|---|---|")
        for o in ev["per_object"]:
            se = o["size_error_lwh_m"]
            L.append(f"| {o['truth_id']} | {o['entry_id']} | {o['pred_class']} | "
                     f"{o['status']} | {o['seen_count']} | {o['center_error_m']} | "
                     f"{o['yaw_error_deg']}{'' if o['yaw_reliable'] else '*'}"
                     f" | {se[0]:+.2f}/{se[1]:+.2f}/{se[2]:+.2f} |")
        L.append("")
    if qp:
        L += ["## query performance", "",
              f"- entries: {qp['entries']}",
              "",
              "| query | median (us) | p90 (us) | max (us) |",
              "|---|---|---|---|"]
        for k in ("query_all", "query_near", "query_by_kind", "query_at", "nearest"):
            q = qp.get(k)
            if q:
                L.append(f"| {k} | {q['median_us']} | {q['p90_us']} | {q['max_us']} |")
        L.append("")
    L += ["## persistence 1000-entry round-trip", "",
          json.dumps(results.get("persistence_1000"), ensure_ascii=False), ""]
    (OUT / "map_metrics.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
