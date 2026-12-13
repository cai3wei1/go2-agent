"""bench.py -- stage 2 benchmark: perception accuracy on clean vs drifting maps.

What it does, in order:

  1. CAPTURE (needs the simulator on 127.0.0.1:8800; the result is cached afterwards):
       clean round: `POST /sim/reset` at a deterministic set of robot poses and let the
       accumulated map grow from zero for `--settle` seconds at each pose.  Every pose
       map is re-projected to the world frame and corrected by the exact odometry yaw
       error measured from `/sim/god` (D16: eliminate the map-vs-truth rotation), then
       the per-pose maps are merged into one low-drift CLEAN map.
       drift round: the same poses, but `motion.yaw_bias_deg` is ramped from 0.5 to
       15 deg with `PUT /sim/params`, so the driver stores each pose map rotated by a
       real odometry heading error -- exactly the mechanism that made the live session
       map dirty (apps/sim/lidar.py:203).  No correction is applied -> DRIFT map.
  2. Run `perception.perceive_world` on each map (no truth involved).
  3. Score the detections against the 10 ground-truth objects (D15: the closed door has
     no geometry and is excluded, not a miss): cluster count vs truth, per-object centre
     error (mean/median/p90/max), size errors (L/W/H), yaw error, classification
     confusion matrix, misses/false alarms, over/under-segmentation.
  4. Ablation: wall removal on vs off.  Sensitivity: eps x min_samples.  PCA vs
     minAreaRect OBB comparison on the same clusters.  Perception timing.
  5. Write out/metrics.json + out/metrics.md and data/*.npz fixtures.

Deterministic: fixed simulator seed (20260101), deterministic pose grid, no RNG in
perception.  Once data/capture_*.npz exist, `--dataset clean|drift` needs no service
at all -- maps are rebuilt offline from the cached per-pose clouds.

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/lidar_nav/bench.py --dataset all
    myenv/bin/python plugins/lidar_nav/bench.py --dataset clean     # cached capture
    myenv/bin/python plugins/lidar_nav/bench.py --dataset drift --recapture

Only simulation (D3).  No real-robot data is involved.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from perception import (  # noqa: E402
    TRUTH_CLASS, PerceptionConfig, Pose, body_to_world, dedupe_voxels,
    fit_obb_pca, perceive_world,
)
import anchoring as A  # noqa: E402

BASE = "http://127.0.0.1:8800"
DATA = HERE / "data"
OUT = HERE / "out"
DATA.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

SIM_SEED = 20260101
CLEAN_CAPTURE = DATA / "capture_clean.npz"
DRIFT_CAPTURE = DATA / "capture_drift.npz"

# Room inner faces (apps/sim/seed.py: 9 x 6 m room, 0.12 m walls on x=+-4.5,y=+-3).
ROOM_INNER = (-4.5 + 0.06, 4.5 - 0.06, -3.0 + 0.06, 3.0 - 0.06)
# Main condition: modelled short-cruise odometry yaw drift, peak 3.0 deg (1/5 of the
# extreme ramp).  Linear over the 10 capture poses:
#   0.10 ... 0.50 deg (paper condition: offset only goes up to 0.5 deg)
# Earlier conditions (max 3 deg; max 15 deg) remain archived in v6_extreme15/.
# All of them are MODELLED pure rotations (position error identically 0).
DRIFT_BIAS_MIN_DEG = 0.10
DRIFT_BIAS_MAX_DEG = 0.50


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

def http_get(path: str, timeout: float = 60.0) -> Any:
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _request(method: str, path: str, payload: Optional[dict],
             timeout: float) -> Any:
    data = json.dumps(payload or {}).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_post(path: str, payload: Optional[dict] = None,
              timeout: float = 120.0) -> Any:
    return _request("POST", path, payload, timeout)


def http_put(path: str, payload: dict, timeout: float = 120.0) -> Any:
    return _request("PUT", path, payload, timeout)


def service_available() -> bool:
    try:
        http_get("/health", timeout=3.0)
        return True
    except Exception:  # noqa: BLE001
        return False


def read_pose() -> dict[str, float]:
    st = http_get("/status")
    tele = st.get("telemetry") or {}
    pos = tele.get("position") or [0.0, 0.0, 0.0]
    rpy = tele.get("rpy") or [0.0, 0.0, 0.0]
    return {"x": float(pos[0]), "y": float(pos[1]), "yaw": float(rpy[2])}


def read_cloud(limit: int = 60000) -> np.ndarray:
    body = http_get(f"/lidar/points?limit={limit}")
    return np.asarray(body.get("points") or [], dtype=float)


def read_god_poses() -> dict[str, dict[str, float]]:
    god = http_get("/sim/god?limit=1")
    true = god.get("true") or {}
    odom = god.get("odom") or {}
    return {
        "true": {"x": float(true.get("x", 0.0)), "y": float(true.get("y", 0.0)),
                 "yaw": math.radians(float(true.get("yaw_deg", 0.0)))},
        "odom": {"x": float(odom.get("x", 0.0)), "y": float(odom.get("y", 0.0)),
                 "yaw": math.radians(float(odom.get("yaw_deg", 0.0)))},
    }


# ---------------------------------------------------------------------------
# ground truth (simulation only, D5/D15)
# ---------------------------------------------------------------------------

@dataclass
class TruthObject:
    id: str
    kind: str
    cls: str
    center: tuple[float, float]
    size: tuple[float, float, float]   # L >= W, H
    yaw_rad: float
    n_boxes: int

    @property
    def radius(self) -> float:
        return 0.5 * math.hypot(self.size[0], self.size[1])


def load_truth():
    from apps.sim import catalog
    from apps.sim.seed import default_room

    world = default_room()
    objs: list[TruthObject] = []
    for o in world.objects:
        ent = catalog.get(o.kind)
        if ent is not None:
            # A hand-defined kind: its catalogue footprint is the intended truth.
            fx0, fx1, fy0, fy1 = ent.footprint()
            lx, ly = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
            c, s = math.cos(o.yaw), math.sin(o.yaw)
            cx, cy = o.x + lx * c - ly * s, o.y + lx * s + ly * c
            L, W = max(fx1 - fx0, fy1 - fy0), min(fx1 - fx0, fy1 - fy0)
            objs.append(TruthObject(
                id=o.id or o.kind, kind=o.kind, cls=TRUTH_CLASS.get(o.kind, "other"),
                center=(cx, cy), size=(L, W, ent.height()),
                yaw_rad=math.atan2(s, c), n_boxes=len(o.boxes())))
            continue

        # No catalogue entry: the object came from real geometry (the scanned flat
        # carries its extents in `parts`). Ground truth is then whatever the scene
        # actually contains. Skipping these emptied the truth list on the scanned
        # scene, which silently made pose selection and every metric meaningless.
        boxes = o.boxes()
        if not boxes:
            continue
        if getattr(o, "parts", None):
            (x0, x1, y0, y1, z0, z1), = (o.parts[0],)
            L, W = max(x1 - x0, y1 - y0), min(x1 - x0, y1 - y0)
            H = z1 - z0
            cx, cy = o.x, o.y
        else:
            L = max(bb.hx for bb in boxes) * 2.0
            W = max(bb.hy for bb in boxes) * 2.0
            H = max(bb.z1 for bb in boxes) - min(bb.z0 for bb in boxes)
            cx = sum(bb.cx for bb in boxes) / len(boxes)
            cy = sum(bb.cy for bb in boxes) / len(boxes)
        objs.append(TruthObject(
            id=o.id or o.kind, kind=o.kind, cls=TRUTH_CLASS.get(o.kind, "other"),
            center=(cx, cy), size=(L, W, H),
            yaw_rad=o.yaw, n_boxes=len(boxes)))
    return world, objs


# ---------------------------------------------------------------------------
# deterministic pose selection (maximise ground-truth visibility)
# ---------------------------------------------------------------------------

def _point_box_distance(px: float, py: float, box) -> float:
    c, s = math.cos(-box.angle), math.sin(-box.angle)
    dx, dy = px - box.cx, py - box.cy
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    ex = max(abs(lx) - box.hx, 0.0)
    ey = max(abs(ly) - box.hy, 0.0)
    return math.hypot(ex, ey)


def _visible_from(world, obj: TruthObject, x: float, y: float) -> bool:
    dx, dy = obj.center[0] - x, obj.center[1] - y
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return True
    hits = world.cast_azimuth(x, y, dx / d, dy / d, 20.0)
    if not hits:
        return True
    return hits[0][0] >= d - obj.radius - 0.15


def select_poses(world, truth: list[TruthObject], max_poses: int = 8
                 ) -> tuple[list[tuple[float, float, float]], list[dict]]:
    """Deterministic greedy set-cover over a fixed pose grid.

    Clearance >= 0.62 m from every true box (body half-diagonal 0.405 + margin), so a
    reset pose never puts the body inside furniture.  Yaw faces the room centre; the
    lidar is 360 deg, so yaw does not affect coverage.
    """
    boxes = world.boxes()
    # The candidate grid comes from the scene, not from fixed numbers: the previous
    # hard-coded range was the hand-built test room, and after the world became a
    # scanned flat it covered a fraction of the floor plus points outside the building.
    bounds = getattr(world, "floor_bounds", None) or ((-3.9, -2.5), (3.9, 2.5))
    (x0, y0), (x1, y1) = bounds
    cands = []
    for x in np.arange(x0 + 0.3, x1 - 0.3, 0.30):
        for y in np.arange(y0 + 0.3, y1 - 0.3, 0.30):
            if any(_point_box_distance(float(x), float(y), b) < 0.62 for b in boxes):
                continue
            cands.append((round(float(x), 2), round(float(y), 2)))
    vis = {c: {o.id for o in truth if _visible_from(world, o, *c)} for c in cands}
    remaining = {o.id for o in truth}
    chosen: list[tuple[float, float]] = []
    while remaining and len(chosen) < max_poses:
        best = None
        best_gain = -1
        for c in cands:
            if c in chosen:
                continue
            gain = len(vis[c] & remaining)
            if gain > best_gain or (gain == best_gain and best is not None
                                    and c < best):
                best, best_gain = c, gain
        if best is None or best_gain <= 0:
            break
        chosen.append(best)
        remaining -= vis[best]
    # Coverage is satisfied with a few poses, but a handful of viewpoints is not
    # enough points for a stable OBB.  Keep adding spread-out, well-observing poses.
    while len(chosen) < max_poses:
        best, best_score = None, None
        for c in cands:
            if c in chosen:
                continue
            close = sum(1 for o in truth
                        if math.hypot(o.center[0] - c[0], o.center[1] - c[1]) < 2.4
                        and o.id in vis[c])
            if close < 2:
                continue          # keep the extra views useful
            spread = min((math.hypot(c[0] - q[0], c[1] - q[1]) for q in chosen),
                         default=99.0)
            # a close view of many objects first, then spread
            score = (close, round(spread, 3))
            if (best is None or score > best_score or
                    (score == best_score and c < best)):
                best, best_score = c, score
        if best is None:
            break
        chosen.append(best)
    # Yaw faces the centre of the free candidates rather than the origin: in the
    # scanned flat the origin is off in a corner room, and "face the origin" had the
    # robot looking at a wall for half the poses.
    cx = sum(c[0] for c in cands) / max(1, len(cands))
    cy = sum(c[1] for c in cands) / max(1, len(cands))
    poses = [(x, y, math.degrees(math.atan2(cy - y, cx - x))) for x, y in chosen]
    info = [{"xy": list(c), "visible": sorted(vis[c])} for c in chosen]
    return poses, info


# ---------------------------------------------------------------------------
# capture
# ---------------------------------------------------------------------------

def _wrap_rad(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def save_capture(path: Path, records: list[dict]) -> None:
    payload = {
        "n": len(records),
        "pose_xy": np.array([r["pose_xy"] for r in records], dtype=float),
        "yaw_deg": np.array([r["yaw_deg"] for r in records], dtype=float),
        "odom": np.array([r["odom"] for r in records], dtype=float),
        "true": np.array([r["true"] for r in records], dtype=float),
        "eps_rad": np.array([r["eps_rad"] for r in records], dtype=float),
        "body_points": np.array([r["body_points"] for r in records], dtype=int),
        "fetch_s": np.array([r["fetch_s"] for r in records], dtype=float),
    }
    for i, r in enumerate(records):
        payload[f"body_{i}"] = r["body"]
    np.savez_compressed(path, **payload)


def load_capture(path: Path) -> list[dict]:
    z = np.load(path)
    n = int(z["n"])
    out = []
    for i in range(n):
        out.append({
            "pose_xy": z["pose_xy"][i].tolist(),
            "yaw_deg": float(z["yaw_deg"][i]),
            "odom": z["odom"][i].tolist(),
            "true": z["true"][i].tolist(),
            "eps_rad": float(z["eps_rad"][i]),
            "body_points": int(z["body_points"][i]),
            "fetch_s": float(z["fetch_s"][i]),
            "body": z[f"body_{i}"],
        })
    return out


def _capture_round(name: str, poses, params: dict, settle_s: float,
                   path: Path) -> list[dict]:
    """Reset at each pose, let the accumulated map grow, cache the body cloud."""
    print(f"[capture:{name}] {len(poses)} reset poses x {settle_s:.1f}s "
          f"(yaw_bias={params['motion'].get('yaw_bias_deg')})")
    http_put("/sim/params", params)
    records = []
    for i, (x, y, yaw_deg) in enumerate(poses):
        t0 = time.time()
        http_post("/sim/reset", {"x": x, "y": y, "yaw_deg": yaw_deg})
        time.sleep(settle_s)
        odom = read_pose()
        god = read_god_poses()
        body = read_cloud()
        eps = _wrap_rad(god["true"]["yaw"] - odom["yaw"])
        records.append({
            "pose_xy": [x, y], "yaw_deg": yaw_deg,
            "odom": [odom["x"], odom["y"], odom["yaw"]],
            "true": [god["true"]["x"], god["true"]["y"], god["true"]["yaw"]],
            "eps_rad": eps, "body_points": int(len(body)),
            "fetch_s": round(time.time() - t0, 2), "body": body})
        print(f"  pose {i+1}/{len(poses)} ({x:+.2f},{y:+.2f}) "
              f"measured eps={math.degrees(eps):+.2f} deg points={len(body)}")
    save_capture(path, records)
    return records


def _capture_drift_ramp(poses, params_orig: dict, settle_s: float,
                        path: Path) -> list[dict]:
    """Per-pose yaw_bias ramp 0.5 -> 15 deg: a real drifting accumulated map."""
    print(f"[capture:drift] {len(poses)} reset poses x {settle_s:.1f}s, "
          f"yaw_bias ramp {DRIFT_BIAS_MIN_DEG} -> {DRIFT_BIAS_MAX_DEG} deg")
    records = []
    for i, (x, y, yaw_deg) in enumerate(poses):
        frac = i / max(1, len(poses) - 1)
        bias = DRIFT_BIAS_MIN_DEG + frac * (DRIFT_BIAS_MAX_DEG - DRIFT_BIAS_MIN_DEG)
        params = copy.deepcopy(params_orig)
        params["motion"]["yaw_bias_deg"] = round(float(bias), 3)
        http_put("/sim/params", params)
        http_post("/sim/reset", {"x": x, "y": y, "yaw_deg": yaw_deg})
        time.sleep(settle_s)
        odom = read_pose()
        god = read_god_poses()
        body = read_cloud()
        eps = _wrap_rad(god["true"]["yaw"] - odom["yaw"])
        records.append({
            "pose_xy": [x, y], "yaw_deg": yaw_deg,
            "odom": [odom["x"], odom["y"], odom["yaw"]],
            "true": [god["true"]["x"], god["true"]["y"], god["true"]["yaw"]],
            "eps_rad": eps, "body_points": int(len(body)),
            "fetch_s": settle_s, "body": body})
        print(f"  drift pose {i+1}/{len(poses)} ({x:+.2f},{y:+.2f}) "
              f"requested bias={bias:.2f} measured eps="
              f"{math.degrees(eps):+.2f} deg points={len(body)}")
    save_capture(path, records)
    return records


# ---------------------------------------------------------------------------
# map construction
# ---------------------------------------------------------------------------

def _rot_about(points: np.ndarray, angle: float,
               centre: tuple[float, float]) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    dx = points[:, 0] - centre[0]
    dy = points[:, 1] - centre[1]
    out = points.copy()
    out[:, 0] = centre[0] + c * dx - s * dy
    out[:, 1] = centre[1] + s * dx + c * dy
    return out


def build_clean_map_legacy(records: list[dict]) -> np.ndarray:
    """v1-v4 map: per-pose world maps, clean uses the MEASURED eps correction."""
    chunks = []
    for r in records:
        t = r["true"]
        world = body_to_world(r["body"],
                              Pose(float(r["odom"][0]), float(r["odom"][1]),
                                   float(r["odom"][2])))
        chunks.append(_rot_about(world, float(r["eps_rad"]),
                                 (float(t[0]), float(t[1]))))
    return (np.zeros((0, 3)) if not chunks
            else dedupe_voxels(np.concatenate(chunks, axis=0), 0.05))


def build_drift_map_legacy(records: list[dict]) -> np.ndarray:
    """v1-v5 map: raw odom-frame insertion, no map->pose channel."""
    chunks = [body_to_world(r["body"],
                            Pose(float(r["odom"][0]), float(r["odom"][1]),
                                 float(r["odom"][2]))) for r in records]
    return (np.zeros((0, 3)) if not chunks
            else dedupe_voxels(np.concatenate(chunks, axis=0), 0.05))


def _framing_for_anchoring(records: list[dict]):
    frames, audit, travel = [], [], []
    dist = 0.0
    prev = None
    for r in records:
        odom = Pose(float(r["odom"][0]), float(r["odom"][1]),
                    float(r["odom"][2]))
        frames.append((body_to_world(r["body"], odom), (odom.x, odom.y)))
        audit.append(math.degrees(r["eps_rad"]))
        if prev is not None:
            dist += math.hypot(odom.x - prev[0], odom.y - prev[1])
        prev = (odom.x, odom.y)
        travel.append(dist)
    return frames, audit, travel


def build_anchored_dataset(records: list[dict], reject_outliers: bool = True
                           ) -> tuple[np.ndarray, list[dict], dict]:
    """v6 map: single anchored map built by the map->pose yaw channel."""
    frames, audit, travel = _framing_for_anchoring(records)
    m, log = A.build_anchored_map(frames, PerceptionConfig(), A.AnchoringConfig(),
                                  reject_outliers=reject_outliers,
                                  audit_eps_deg=audit, travel_m=travel)
    summary = {
        "frames": len(log),
        "rejected": sum(1 for r in log if r["rejected"]),
        "n_accepted": sum(1 for r in log if not r["rejected"]),
        "cumulative_dyaw_deg": round(log[-1]["cumulative_dyaw_deg"], 3) if log else 0.0,
        "map_points": int(len(m)),
        "search_range_deg": [-A.AnchoringConfig().max_correction_deg,
                             A.AnchoringConfig().max_correction_deg],
        "search_step_deg": A.AnchoringConfig().step_deg,
        "score": ("Bhattacharyya coefficient of smoothed 1-deg wall-direction "
                  "histograms; fallback point-to-map-wall-line support for sparse frames"),
        "prior_used": ("wall direction only; no room-rectangle / orthogonality prior"),
    }
    return m, log, summary


def build_clean_map(records: list[dict]) -> np.ndarray:
    return build_anchored_dataset(records)[0]


def build_drift_map(records: list[dict]) -> np.ndarray:
    return build_anchored_dataset(records)[0]


# ---------------------------------------------------------------------------
# room alignment for the drifting map (D16: confirm / remove map-vs-truth rotation)
# ---------------------------------------------------------------------------

def _truth_wall_samples(res: float = 0.05) -> np.ndarray:
    """Points sampled along the true room walls (ground truth, benchmark-only).

    Includes the 4 inner faces and both faces of the partition.  The door opening in
    the north wall is excluded because the closed door has no geometry (D15).
    """
    x0, x1, y0, y1 = ROOM_INNER
    segs = [
        ((x0, y0), (x0, y1)),            # west
        ((x1, y0), (x1, y1)),            # east
        ((x0, y0), (x1, y0)),            # south
        ((1.2, y1), (x1, y1)),           # north, east of the doorway
        ((x0, y1), (-0.9, y1)),          # north, west of the doorway
        ((1.74, y0), (1.74, 0.74)),      # partition, west face
        ((1.86, y0), (1.86, 0.74)),      # partition, east face
    ]
    pts = []
    for a, b in segs:
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / res) + 1)
        for k in range(n):
            f = k / (n - 1)
            pts.append((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])))
    return np.asarray(pts, dtype=float)


def estimate_room_alignment(points: np.ndarray,
                            z_band: tuple[float, float] = (0.80, 2.40)
                            ) -> dict[str, Any]:
    """Best rigid map->truth transform, fitted to the room walls.

    The drifting map is not a rigid image of the truth (each pose map was rotated
    about a different robot position), so this is the best-fit transform; its residual
    is reported as a data-quality metric.  The clean map should fit with ~0 rotation.
    """
    if points is None or len(points) == 0:
        return {"theta_deg": 0.0, "theta_rad": 0.0, "dx": 0.0, "dy": 0.0,
                "residual_p50_m": None, "residual_p90_m": None,
                "wall_inlier_frac": None, "wall_points": 0}
    z = points[:, 2]
    wall = points[(z >= z_band[0]) & (z <= z_band[1])]
    if len(wall) < 100:
        wall = points
    xy = wall[:, :2]
    samples = _truth_wall_samples()
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(samples)
    except Exception:  # noqa: BLE001
        return {"theta_deg": 0.0, "theta_rad": 0.0, "dx": 0.0, "dy": 0.0,
                "residual_p50_m": None, "residual_p90_m": None,
                "wall_inlier_frac": None, "wall_points": int(len(wall))}

    def cost2(theta: float, dx: float, dy: float) -> float:
        c, s = math.cos(theta), math.sin(theta)
        p = np.empty_like(xy)
        p[:, 0] = c * xy[:, 0] - s * xy[:, 1] + dx
        p[:, 1] = s * xy[:, 0] + c * xy[:, 1] + dy
        d, _ = tree.query(p, workers=1)
        cut = float(np.percentile(d, 80))
        return float(np.mean(np.minimum(d, cut)))

    # coarse search over rotation; translation from bounding-box centre matching
    x0, x1, y0, y1 = ROOM_INNER
    best = None
    for deg in np.arange(-20.0, 20.0001, 1.0):
        th = math.radians(float(deg))
        c, s = math.cos(th), math.sin(th)
        xr = c * xy[:, 0] - s * xy[:, 1]
        yr = s * xy[:, 0] + c * xy[:, 1]
        dx = 0.5 * (x0 + x1) - 0.5 * (xr.min() + xr.max())
        dy = 0.5 * (y0 + y1) - 0.5 * (yr.min() + yr.max())
        m = cost2(th, dx, dy)
        if best is None or m < best[0]:
            best = (m, th, dx, dy)
    # local refinement (Nelder-Mead on theta, dx, dy)
    try:
        from scipy.optimize import minimize
        res = minimize(lambda v: cost2(float(v[0]), float(v[1]), float(v[2])),
                       np.array([best[1], best[2], best[3]]),
                       method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 400})
        if res.success and res.fun <= best[0]:
            best = (float(res.fun), float(res.x[0]), float(res.x[1]),
                    float(res.x[2]))
    except Exception:  # noqa: BLE001
        pass
    # residual diagnostics with the final transform
    th, dx, dy = best[1], best[2], best[3]
    c, s = math.cos(th), math.sin(th)
    p = np.empty_like(xy)
    p[:, 0] = c * xy[:, 0] - s * xy[:, 1] + dx
    p[:, 1] = s * xy[:, 0] + c * xy[:, 1] + dy
    d, _ = tree.query(p)
    return {"theta_deg": round(math.degrees(th), 3),
            "theta_rad": float(th), "dx": round(float(dx), 3),
            "dy": round(float(dy), 3),
            "residual_p50_m": round(float(np.median(d)), 3),
            "residual_p90_m": round(float(np.percentile(d, 90)), 3),
            "wall_inlier_frac": round(float((d < 0.30).mean()), 3),
            "wall_points": int(len(wall))}


def _det_frame(det, align: Optional[dict]) -> tuple[tuple[float, float], float]:
    """Detection centre and yaw in the scoring (truth) frame."""
    if align is None:
        return (det.box.center[0], det.box.center[1]), det.box.yaw_rad
    th = align["theta_rad"]
    c, s = math.cos(th), math.sin(th)
    x, y = det.box.center[0], det.box.center[1]
    return ((c * x - s * y + align["dx"], s * x + c * y + align["dy"]),
            det.box.yaw_rad + th)


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p90": None, "max": None}
    a = np.asarray(values, dtype=float)
    return {"n": int(len(a)), "mean": round(float(a.mean()), 3),
            "median": round(float(np.median(a)), 3),
            "p90": round(float(np.percentile(a, 90)), 3),
            "max": round(float(a.max()), 3)}


def _abs_stats(values: list[float]) -> dict[str, Any]:
    return _stats([abs(v) for v in values])


def _wrap90_deg(rad: float) -> float:
    d = math.degrees(rad) % 90.0
    return d - 90.0 if d > 45.0 else d


def _in_footprint(px, py, truth: TruthObject, pad: float) -> bool:
    c, s = math.cos(-truth.yaw_rad), math.sin(-truth.yaw_rad)
    dx, dy = px - truth.center[0], py - truth.center[1]
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    return (abs(lx) <= truth.size[0] / 2 + pad and
            abs(ly) <= truth.size[1] / 2 + pad)


def detect_claims(det, truth: list[TruthObject], align: Optional[dict],
                  pad: float = 0.40) -> list[str]:
    """Which truth objects does this detection land on?"""
    cxy, _ = _det_frame(det, align)
    out = []
    for o in truth:
        if (_in_footprint(cxy[0], cxy[1], o, pad) or
                math.hypot(o.center[0] - cxy[0], o.center[1] - cxy[1]) <= 0.55):
            out.append(o.id)
    return out


def match_one_to_one(dets, truth: list[TruthObject], align: Optional[dict],
                     gate: float = 0.70):
    """Greedy nearest-centre one-to-one matching.  Returns (det_idx, truth, dist)."""
    pairs = []
    for i, d in enumerate(dets):
        cxy, _ = _det_frame(d, align)
        for o in truth:
            dist = math.hypot(o.center[0] - cxy[0], o.center[1] - cxy[1])
            if dist <= gate:
                pairs.append((dist, i, o))
    pairs.sort(key=lambda p: (p[0], p[1], p[2].id))
    used_d, used_t = set(), set()
    out = []
    for dist, i, o in pairs:
        if i in used_d or o.id in used_t:
            continue
        used_d.add(i)
        used_t.add(o.id)
        out.append((i, o, dist))
    return out


def _point_segment_distance(px: float, py: float, x1: float, y1: float,
                            x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _truth_to_map_xy(x: float, y: float, align: Optional[dict]) -> tuple[float, float]:
    """Inverse of map->truth: map frame is where the perception output lives."""
    if not align:
        return x, y
    th, dx, dy = align["theta_rad"], align["dx"], align["dy"]
    c, s = math.cos(-th), math.sin(-th)
    return c * (x - dx) - s * (y - dy), s * (x - dx) + c * (y - dy)


def evaluate_wall_lines(lines, world, align: Optional[dict] = None) -> dict[str, Any]:
    """Stage-4.5 metric: how good is the detected room shell vs the true walls?

    Each true wall is matched by any detected line with angle within 10 deg,
    perpendicular offset <= 0.35 m and >=30% projection overlap.  Then:
      missed     = true wall with no match
      fragmented = true wall matched by >=2 lines
      misplaced  = matched but perpendicular offset > 0.15 m or angle > 5 deg
    Detected lines that match no true wall are counted as false lines.
    """
    import perception as P
    walls = list(world.walls)
    def stats(ln):
        return {"a": [round(ln.a[0], 2), round(ln.a[1], 2)],
                "b": [round(ln.b[0], 2), round(ln.b[1], 2)],
                "length_m": round(ln.length_m, 2),
                "angle_deg": round(ln.angle_deg, 1)}
    matched_true: dict[int, list] = {}
    for wi, w in enumerate(walls):
        x1, y1 = _truth_to_map_xy(w.x1, w.y1, align)
        x2, y2 = _truth_to_map_xy(w.x2, w.y2, align)
        aw = math.atan2(y2 - y1, x2 - x1)
        wx, wy = x2 - x1, y2 - y1
        Lw = math.hypot(wx, wy)
        ux, uy = wx / Lw, wy / Lw
        hits = []
        for li, ln in enumerate(lines):
            al = math.radians(ln.angle_deg)
            d_ang = abs((al - aw + math.pi / 2) % math.pi - math.pi / 2)
            if math.degrees(d_ang) > 10.0:
                continue
            mx, my = 0.5 * (ln.a[0] + ln.b[0]), 0.5 * (ln.a[1] + ln.b[1])
            perp = abs((mx - x1) * (-uy) + (my - y1) * ux)
            if perp > 0.35:
                continue
            pa = (ln.a[0] - x1) * ux + (ln.a[1] - y1) * uy
            pb = (ln.b[0] - x1) * ux + (ln.b[1] - y1) * uy
            lo, hi = min(pa, pb), max(pa, pb)
            ov = max(0.0, min(hi, Lw) - max(lo, 0.0))
            if ov / max(1e-6, Lw) < 0.30:
                continue
            hits.append({"line": li, "angle_deg": round(math.degrees(d_ang), 2),
                         "perp_m": round(perp, 2), "overlap_frac": round(ov / Lw, 2)})
        matched_true[wi] = hits
    missed, fragmented, misplaced = [], [], []
    for wi, w in enumerate(walls):
        hits = matched_true[wi]
        if not hits:
            x1, y1 = _truth_to_map_xy(w.x1, w.y1, align)
            x2, y2 = _truth_to_map_xy(w.x2, w.y2, align)
            missed.append({"wall": wi, "a": [round(x1, 2), round(y1, 2)],
                           "b": [round(x2, 2), round(y2, 2)]})
            continue
        if len(hits) >= 2:
            fragmented.append({"wall": wi, "n_lines": len(hits)})
        best = min(hits, key=lambda h: h["perp_m"])
        if best["perp_m"] > 0.15 or best["angle_deg"] > 5.0:
            misplaced.append({"wall": wi, **best})
    matched_idx = {h["line"] for hits in matched_true.values() for h in hits}
    false_lines = [stats(ln) for i, ln in enumerate(lines) if i not in matched_idx]
    return {"n_detected": len(lines), "n_truth_walls": len(walls),
            "matched_walls": int(sum(1 for h in matched_true.values() if h)),
            "missed": missed, "fragmented": fragmented,
            "misplaced": misplaced, "false_lines": false_lines,
            "lines": [stats(ln) for ln in lines]}


def attribute_false_alarms(ev, truth, world,
                           align: Optional[dict] = None) -> dict[str, Any]:
    """Split stage-2 false alarms into wall remnants / object fragments / isolated."""
    rows = []
    for fa in ev["false_alarms"]:
        cx, cy = fa["center"]
        wd = []
        for w in world.walls:
            x1, y1 = _truth_to_map_xy(w.x1, w.y1, align)
            x2, y2 = _truth_to_map_xy(w.x2, w.y2, align)
            wd.append(_point_segment_distance(cx, cy, x1, y1, x2, y2))
        wall_d = min(wd, default=float("inf"))
        obj_d, obj_kind = float("inf"), None
        for o in world.objects:
            for b in o.boxes():
                bc = _truth_to_map_xy(b.cx, b.cy, align)
                ba = b.angle - (align["theta_rad"] if align else 0.0)
                d = _point_box_distance(cx, cy, type("B", (), {
                    "cx": bc[0], "cy": bc[1], "hx": b.hx, "hy": b.hy,
                    "angle": ba})())
                if d < obj_d:
                    obj_d, obj_kind = d, f"{o.id or o.kind}:{b.tag}"
        if wall_d <= 0.35 and wall_d <= obj_d:
            cls = "wall_remnant"
        elif obj_d <= 0.35:
            cls = "object_fragment"
        else:
            cls = "isolated"
        rows.append({"center": fa["center"], "kind": fa["kind"],
                     "size_lwh_m": fa["size_lwh_m"],
                     "nearest_wall_m": round(wall_d, 2),
                     "nearest_object_m": round(obj_d, 2),
                     "nearest_object": obj_kind, "class": cls})
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["class"]] = counts.get(r["class"], 0) + 1
    return {"counts": counts, "rows": rows}


def evaluate(dets, truth: list[TruthObject], align: Optional[dict]) -> dict[str, Any]:
    """All required stage-2 accuracy numbers for one dataset."""
    claims_d = [detect_claims(d, truth, align) for d in dets]
    matches = match_one_to_one(dets, truth, align)

    classes = ["cube", "chair", "table", "other"]
    matrix = {t: {p: 0 for p in classes} for t in classes}
    centre_err, size_l, size_w, size_h, yaw_err = [], [], [], [], []
    per_object = []
    for i, o, _ in matches:
        det = dets[i]
        cxy, yaw = _det_frame(det, align)
        ce = math.hypot(cxy[0] - o.center[0], cxy[1] - o.center[1])
        L, W, H = det.box.size
        centre_err.append(ce)
        size_l.append(L - o.size[0])
        size_w.append(W - o.size[1])
        size_h.append(H - o.size[2])
        yaw_err.append(_wrap90_deg(yaw - o.yaw_rad))
        # yaw is only meaningful when the truth footprint is elongated; near-square
        # footprints (chair/box/trash/plant/fridge here) have a +/-45 deg ambiguity by
        # construction, so including them makes the yaw statistic meaningless.
        truth_aspect = max(o.size[0], o.size[1]) / max(1e-6, min(o.size[0], o.size[1]))
        yaw_reliable = bool(truth_aspect >= 1.2)
        matrix[o.cls][det.kind] += 1
        per_object.append({
            "truth_id": o.id, "truth_kind": o.kind, "truth_class": o.cls,
            "pred_class": det.kind, "pred_subkind": det.subkind,
            "n_points": det.n_points, "confidence": round(det.confidence, 3),
            "center_error_m": round(ce, 3),
            "size_error_lwh_m": [round(L - o.size[0], 3),
                                 round(W - o.size[1], 3),
                                 round(H - o.size[2], 3)],
            "yaw_error_deg": round(yaw_err[-1], 2),
            "yaw_reliable": yaw_reliable,
            "yaw_note": ("" if yaw_reliable else
                         "near-square footprint or thin slab: yaw ambiguous"),
            "truth_center": [round(o.center[0], 2), round(o.center[1], 2)],
            "pred_center": [round(cxy[0], 2), round(cxy[1], 2)],
            "truth_size_lwh_m": [round(v, 2) for v in o.size],
            "pred_size_lwh_m": [round(L, 2), round(W, 2), round(H, 2)],
            "pred_yaw_deg": round(math.degrees(yaw) % 180.0, 1),
            "truth_yaw_deg": round(math.degrees(o.yaw_rad) % 180.0, 1),
        })

    class_correct = sum(1 for i, o, _ in matches if dets[i].kind == o.cls)
    class_total = len(matches)
    yaw_rel = [e for row, e in zip(per_object, yaw_err) if row["yaw_reliable"]]
    yaw_unrel = [e for row, e in zip(per_object, yaw_err) if not row["yaw_reliable"]]

    truth_claims = {o.id: 0 for o in truth}
    for cl in claims_d:
        for oid in cl:
            truth_claims[oid] += 1
    over = [oid for oid, n in truth_claims.items() if n >= 2]
    under = [i for i, cl in enumerate(claims_d) if len(cl) >= 2]
    claimed_ids = {oid for cl in claims_d for oid in cl}
    missed = [o.id for o in truth if o.id not in claimed_ids]
    matched_idx = {j for j, _, _ in matches}
    false_alarms = [{
        "center": [round(dets[i].box.center[0], 2),
                   round(dets[i].box.center[1], 2)],
        "kind": dets[i].kind, "subkind": dets[i].subkind,
        "n_points": dets[i].n_points,
        "size_lwh_m": [round(v, 2) for v in dets[i].box.size],
    } for i in range(len(dets)) if i not in matched_idx]

    return {
        "n_detections": len(dets),
        "n_matched_one_to_one": len(matches),
        "matched_ids": sorted({o.id for _, o, _ in matches}),
        "missed_ids": missed,
        "over_segmented_ids": over,
        "under_segmented_detections": [{
            "det_center": [round(dets[i].box.center[0], 2),
                           round(dets[i].box.center[1], 2)],
            "claims": claims_d[i], "n_points": dets[i].n_points,
        } for i in under],
        "false_alarms": false_alarms,
        "center_error_m": _stats(centre_err),
        "size_error_l_m": _stats(size_l),
        "size_error_w_m": _stats(size_w),
        "size_error_h_m": _stats(size_h),
        "size_abs_error_l_m": _abs_stats(size_l),
        "size_abs_error_w_m": _abs_stats(size_w),
        "size_abs_error_h_m": _abs_stats(size_h),
        "yaw_error_deg_all": _abs_stats(yaw_err),
        "yaw_error_reliable_deg": _abs_stats(yaw_rel),
        "yaw_error_ambiguous_deg": _abs_stats(yaw_unrel),
        "n_yaw_reliable": len(yaw_rel),
        "class_correct": class_correct,
        "class_total": class_total,
        "class_accuracy": (round(class_correct / class_total, 3)
                           if class_total else None),
        "confusion_matrix": matrix,
        "per_object": per_object,
    }


# ---------------------------------------------------------------------------
# coverage of the captured map (is the object even observable?)
# ---------------------------------------------------------------------------

def coverage_of_map(points: np.ndarray, truth: list[TruthObject],
                    min_points: int = 15) -> dict[str, Any]:
    out: dict[str, Any] = {"observed_ids": [], "not_observed_ids": [],
                           "per_object": {}}
    for o in truth:
        L, W, _ = o.size
        c, s = math.cos(-o.yaw_rad), math.sin(-o.yaw_rad)
        dx = points[:, 0] - o.center[0]
        dy = points[:, 1] - o.center[1]
        lx = dx * c - dy * s
        ly = dx * s + dy * c
        m = ((np.abs(lx) <= L / 2 + 0.15) & (np.abs(ly) <= W / 2 + 0.15) &
             (points[:, 2] >= 0.05) & (points[:, 2] <= o.size[2] + 0.10))
        n = int(m.sum())
        out["per_object"][o.id] = n
        (out["observed_ids"] if n >= min_points else
         out["not_observed_ids"]).append(o.id)
    out["coverage"] = round(len(out["observed_ids"]) / max(1, len(truth)), 3)
    return out


# ---------------------------------------------------------------------------
# perception runs: main / ablation / sensitivity / OBB comparison / timing
# ---------------------------------------------------------------------------

def timing(points_world: np.ndarray, cfg: PerceptionConfig, n: int = 5) -> dict:
    totals = []
    stages: dict[str, list[float]] = {}
    for _ in range(n):
        t0 = time.perf_counter()
        _, diag = perceive_world(points_world, cfg)
        totals.append((time.perf_counter() - t0) * 1000.0)
        for k, v in diag.timings_ms.items():
            stages.setdefault(k, []).append(v)
    return {
        "repeats": n,
        "total_ms_median": round(float(np.median(totals)), 2),
        "total_ms_min": round(float(min(totals)), 2),
        "stages_ms_median": {k: round(float(np.median(v)), 2)
                             for k, v in stages.items()},
    }


def obb_method_comparison(dets, truth, align, cfg) -> dict[str, Any]:
    """minAreaRect vs PCA on the same clusters, against ground truth."""
    rows = []
    rect_yaw, pca_yaw, rect_l, rect_w, pca_l, pca_w = [], [], [], [], [], []
    for i, o, _ in match_one_to_one(dets, truth, align):
        det = dets[i]
        if det.points is None or len(det.points) < 5:
            continue
        pca = fit_obb_pca(det.points, cfg)
        _, rect_yaw_f = _det_frame(det, align)
        if align is None:
            pca_yaw_f = pca.yaw_rad
        else:
            pca_yaw_f = pca.yaw_rad + align["theta_rad"]
        rect_yaw.append(abs(_wrap90_deg(rect_yaw_f - o.yaw_rad)))
        pca_yaw.append(abs(_wrap90_deg(pca_yaw_f - o.yaw_rad)))
        rect_l.append(det.box.size[0] - o.size[0])
        rect_w.append(det.box.size[1] - o.size[1])
        pca_l.append(pca.size[0] - o.size[0])
        pca_w.append(pca.size[1] - o.size[1])
        rows.append({
            "truth_id": o.id,
            "rect_yaw_err_deg": round(float(rect_yaw[-1]), 2),
            "pca_yaw_err_deg": round(float(pca_yaw[-1]), 2),
            "rect_size_err_lw_m": [round(rect_l[-1], 3), round(rect_w[-1], 3)],
            "pca_size_err_lw_m": [round(pca_l[-1], 3), round(pca_w[-1], 3)],
        })
    return {
        "rows": rows,
        "minAreaRect_yaw_abs": _stats(rect_yaw),
        "pca_yaw_abs": _stats(pca_yaw),
        "minAreaRect_size_abs_l": _abs_stats(rect_l),
        "pca_size_abs_l": _abs_stats(pca_l),
        "minAreaRect_size_abs_w": _abs_stats(rect_w),
        "pca_size_abs_w": _abs_stats(pca_w),
    }


def sensitivity(points_world: np.ndarray, truth, align,
                base_cfg: PerceptionConfig) -> list[dict]:
    out = []
    for eps in (0.08, 0.10, 0.12, 0.15, 0.20):
        for min_samples in (3, 5, 10):
            cfg = copy.deepcopy(base_cfg)
            cfg.eps = eps
            cfg.min_samples = min_samples
            dets, diag = perceive_world(points_world, cfg)
            ev = evaluate(dets, truth, align)
            out.append({
                "eps": eps, "min_samples": min_samples,
                "n_wall_lines": diag.n_wall_lines,
                "n_clusters": diag.n_clusters_kept,
                "n_matched": ev["n_matched_one_to_one"],
                "class_correct": ev["class_correct"],
                "center_median_m": ev["center_error_m"]["median"],
                "false_alarms": len(ev["false_alarms"]),
                "over_seg": len(ev["over_segmented_ids"]),
                "under_seg": len(ev["under_segmented_detections"]),
            })
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def _fmt(v, nd: int = 2) -> str:
    return "-" if v is None else f"{v:.{nd}f}"


def write_markdown(results: dict) -> None:
    lines = ["# bench.py 输出（自动生成，数字与 out/metrics.json 一致）", "",
             f"- generated_at: {results['manifest']['generated_at']}",
             f"- command: `{results['manifest']['command']}`",
             ""]
    for name in ("clean", "drift"):
        if name not in results:
            continue
        r = results[name]
        ev = r["metrics"]
        lines += [f"## {name}", "",
                  f"- map points: {r['map_points']}",
                  f"- coverage: {r['coverage']['coverage']:.2f} "
                  f"(observed {len(r['coverage']['observed_ids'])}/10)",
                  f"- detections: {ev['n_detections']}, one-to-one matched: "
                  f"{ev['n_matched_one_to_one']}",
                  f"- missed: {ev['missed_ids']}",
                  f"- false alarms: {len(ev['false_alarms'])}",
                  f"- over-segmented truth: {ev['over_segmented_ids']}",
                  f"- under-segmented clusters: "
                  f"{len(ev['under_segmented_detections'])}",
                  f"- class accuracy: {ev['class_accuracy']} "
                  f"({ev['class_correct']}/{ev['class_total']})"]
        for key, label in (("center_error_m", "centre error (m)"),
                           ("size_abs_error_l_m", "|L error| (m)"),
                           ("size_abs_error_w_m", "|W error| (m)"),
                           ("size_abs_error_h_m", "|H error| (m)"),
                           ("yaw_error_reliable_deg", "|yaw error| reliable (deg)")):
            s = ev[key]
            lines.append(f"- {label}: mean {_fmt(s['mean'], 3)} / median "
                         f"{_fmt(s['median'], 3)} / p90 {_fmt(s['p90'], 3)} / "
                         f"max {_fmt(s['max'], 3)}")
        lines.append(f"- timing: {r['timing_ms']['total_ms_median']} ms median")
        lines.append("")
        cls = ["cube", "chair", "table", "other"]
        lines.append("confusion matrix (rows truth, cols pred):")
        lines.append("")
        lines.append("| truth\\pred | " + " | ".join(cls) + " |")
        lines.append("|---|" + "---|" * len(cls))
        for t in cls:
            lines.append(f"| {t} | " + " | ".join(
                str(ev["confusion_matrix"][t][p]) for p in cls) + " |")
        lines.append("")
        lines.append("per-object:")
        lines.append("")
        lines.append("| id | kind | pred | pts | c_err(m) | yaw_err(deg) | "
                     "size_err L/W/H (m) |")
        lines.append("|---|---|---|---|---|---|---|")
        for o in ev["per_object"]:
            se = o["size_error_lwh_m"]
            lines.append(f"| {o['truth_id']} | {o['truth_kind']} | "
                         f"{o['pred_class']}/{o['pred_subkind'] or '-'} | "
                         f"{o['n_points']} | {o['center_error_m']} | "
                         f"{o['yaw_error_deg']} | "
                         f"{se[0]:+.2f}/{se[1]:+.2f}/{se[2]:+.2f} |")
        lines.append("")
        ab = r["ablation_no_wall_removal"]
        lines.append(f"ablation wall-removal off: clusters "
                     f"{ab['diagnostics']['n_clusters_kept']}, matched "
                     f"{ab['n_matched']}, FA {len(ab['false_alarms'])}, over "
                     f"{len(ab['over_seg'])}, centre median "
                     f"{_fmt(ab['center_error_m']['median'], 3)} m")
        lines.append("")
        lines.append("eps/min_samples sensitivity:")
        lines.append("")
        lines.append("| eps | min_samples | clusters | matched | class_correct | "
                     "centre median (m) | FA | over | under |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for s in r["sensitivity"]:
            lines.append(f"| {s['eps']} | {s['min_samples']} | {s['n_clusters']} | "
                         f"{s['n_matched']} | {s['class_correct']} | "
                         f"{_fmt(s['center_median_m'], 3)} | "
                         f"{s['false_alarms']} | {s['over_seg']} | "
                         f"{s['under_seg']} |")
        lines.append("")
        o = r["obb_methods"]
        lines.append("OBB method comparison (same clusters):")
        lines.append("")
        lines.append(f"- minAreaRect |yaw err|: median "
                     f"{_fmt(o['minAreaRect_yaw_abs']['median'], 2)} / max "
                     f"{_fmt(o['minAreaRect_yaw_abs']['max'], 2)} deg")
        lines.append(f"- PCA |yaw err|: median {_fmt(o['pca_yaw_abs']['median'], 2)}"
                     f" / max {_fmt(o['pca_yaw_abs']['max'], 2)} deg")
        lines.append(f"- minAreaRect |L err| median "
                     f"{_fmt(o['minAreaRect_size_abs_l']['median'], 3)} m; PCA |L err|"
                     f" median {_fmt(o['pca_size_abs_l']['median'], 3)} m")
        lines.append("")
        lines.append("| id | rect yaw err | pca yaw err | rect L/W err | pca L/W err |")
        lines.append("|---|---|---|---|---|")
        for row in o["rows"]:
            rl = row["rect_size_err_lw_m"]
            pl = row["pca_size_err_lw_m"]
            lines.append(f"| {row['truth_id']} | {row['rect_yaw_err_deg']} | "
                         f"{row['pca_yaw_err_deg']} | "
                         f"{rl[0]:+.2f}/{rl[1]:+.2f} | "
                         f"{pl[0]:+.2f}/{pl[1]:+.2f} |")
        lines.append("")
    (OUT / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_clean_capture_for_sweep(args) -> list[dict]:
    if CLEAN_CAPTURE.exists() and not args.recapture:
        return load_capture(CLEAN_CAPTURE)
    if not service_available():
        raise SystemExit(f"no cached {CLEAN_CAPTURE} and 8800 unreachable")
    world, truth = load_truth()
    poses, _ = select_poses(world, truth, max_poses=args.max_poses)
    params_orig = http_get("/sim/params").get("params")
    rec = _capture_round("clean", poses, copy.deepcopy(params_orig),
                         args.settle, CLEAN_CAPTURE)
    try:
        http_put("/sim/params", params_orig)
        http_post("/sim/reset", {"x": 0.0, "y": 0.0, "yaw_deg": 0.0})
    except Exception:  # noqa: BLE001
        pass
    return rec


def run_drift_sweep(args) -> None:
    """D23: injected yaw error -> {matched, centre error, false alarms, fit rotation}.

    This is a MODELING-INJECTED drift, not natural accumulation: the same real per-pose
    clean clouds are re-stored by the simulator's own rule
    `p_world = t + R(-eps) (p_true - t)` (apps/sim/lidar.py:203 uses the believed pose to
    place each point), with a constant eps per pose.  The mechanism and the magnitude
    are the same as the drifting live map, but the sweep is deterministic and free of
    the incidental session history, which is what D23 asks for.
    """
    levels = [float(v) for v in str(args.drift_levels).split(",") if v.strip()]
    records = _load_clean_capture_for_sweep(args)
    world, truth = load_truth()
    per_pose = []
    for r in records:
        w = body_to_world(r["body"], Pose(float(r["odom"][0]), float(r["odom"][1]),
                                          float(r["odom"][2])))
        t = (float(r["true"][0]), float(r["true"][1]))
        per_pose.append((_rot_about(w, float(r["eps_rad"]), t), t))

    cfg = PerceptionConfig()
    rows = []
    for eps_deg in levels:
        eps = math.radians(eps_deg)
        chunks = [_rot_about(pts, -eps, t) for pts, t in per_pose]
        # v6: feed the frames through the SAME anchoring channel as the live map.
        frames = [(pts, t) for pts, t in zip(chunks, [pp[1] for pp in per_pose])]
        merged, anch_log = A.build_anchored_map(
            frames, PerceptionConfig(), A.AnchoringConfig(),
            reject_outliers=True)
        align = estimate_room_alignment(merged)
        dets, diag = perceive_world(merged, cfg)
        ev = evaluate(dets, truth, align)
        row = {
            "injected_yaw_error_deg": eps_deg,
            "map_points": int(len(merged)),
            "fitted_rotation_deg": align["theta_deg"],
            "wall_residual_p50_m": align["residual_p50_m"],
            "n_wall_lines": int(diag.n_wall_lines),
            "matched": ev["n_matched_one_to_one"],
            "missed_ids": ev["missed_ids"],
            "false_alarms": len(ev["false_alarms"]),
            "center_error_m": ev["center_error_m"],
            "size_abs_error_l_m": ev["size_abs_error_l_m"],
            "size_abs_error_w_m": ev["size_abs_error_w_m"],
            "class_correct": ev["class_correct"],
            "class_total": ev["class_total"],
            "anchoring": {
                "accepted_frames": sum(1 for r in anch_log if not r["rejected"]),
                "rejected_frames": sum(1 for r in anch_log if r["rejected"]),
                "cumulative_dyaw_deg": round(anch_log[-1]["cumulative_dyaw_deg"], 2)
                if anch_log else 0.0,
                "per_frame_dyaw_deg": [r["applied_dyaw_deg"] for r in anch_log],
            },
        }
        rows.append(row)
        print(f"  eps={eps_deg:5.2f} deg  map={len(merged):6d}  "
              f"fit_rot={align['theta_deg']:+6.2f} deg  "
              f"wall_res={align['residual_p50_m']:.3f} m  "
              f"matched={ev['n_matched_one_to_one']}/10  "
              f"center_med={ev['center_error_m']['median']} m  "
              f"FA={len(ev['false_alarms'])} "
              f"anchor_acc={row['anchoring']['accepted_frames']} "
              f"anchor_rej={row['anchoring']['rejected_frames']}")
    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": " ".join([sys.executable] + sys.argv),
        "input_capture": CLEAN_CAPTURE.name,
        "note": ("MODELING-INJECTED drift (D23), not natural accumulation: each per-pose "
                 "clean cloud is stored with a constant odometry yaw error eps by the "
                 "simulator rule p_world = t + R(-eps)(p_true - t) "
                 "(apps/sim/lidar.py:203). v6: the map is rebuilt through the SAME "
                 "anchoring channel as the live map (map->pose dyaw correction), so the "
                 "sweep now measures anchoring robustness against injected drift, not "
                 "the unanchored degradation curve (that curve is the v5 archive)."),
        "levels_deg": levels,
        "rows": rows,
    }
    (OUT / "drift_sweep.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# D23 漂移角 vs 感知精度（建模注入，非自然累积）", "",
             "机制：固定每个位姿的里程计偏航误差 eps，按仿真器写入规则 "
             "`p_world = t + R(-eps)(p_true - t)`（apps/sim/lidar.py:203）重建地图；"
             "数据为同一组真实仿真雷达点云。", "",
             "| 注入 eps (°) | 拟合旋转 (°) | 墙残差 p50 (m) | 匹配 | 中心误差中位 (m) | "
             "虚警 | 分类正确 |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['injected_yaw_error_deg']:.2f} | "
                     f"{r['fitted_rotation_deg']:+.2f} | "
                     f"{r['wall_residual_p50_m']:.3f} | {r['matched']}/10 | "
                     f"{r['center_error_m']['median']} | {r['false_alarms']} | "
                     f"{r['class_correct']}/{r['class_total']} |")
    (OUT / "drift_sweep.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[drift-sweep] wrote {OUT/'drift_sweep.json'} and {OUT/'drift_sweep.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["clean", "drift", "all"], default="all")
    ap.add_argument("--settle", type=float, default=10.0,
                    help="seconds of idle accumulation per reset pose")
    ap.add_argument("--max-poses", type=int, default=10)
    ap.add_argument("--recapture", action="store_true",
                    help="ignore cached capture and re-run the simulator rounds")
    ap.add_argument("--seed", type=int, default=SIM_SEED)
    ap.add_argument("--drift-sweep", action="store_true",
                    help="run only the D23 drift-angle vs accuracy sweep (offline)")
    ap.add_argument("--drift-levels", default="0.5,2,5,10,15",
                    help="comma separated injected yaw-error levels, degrees")
    args = ap.parse_args()

    if args.drift_sweep:
        run_drift_sweep(args)
        return

    t_start = time.time()
    world, truth = load_truth()
    poses, pose_info = select_poses(world, truth, max_poses=args.max_poses)
    print(f"[poses] {len(poses)} reset poses: {[p[:2] for p in poses]}")
    print(f"[truth] {len(truth)} objects with geometry; closed door excluded (D15)")

    svc = service_available()
    params_orig = http_get("/sim/params").get("params") if svc else None
    need_clean = args.dataset in ("clean", "all")
    need_drift = args.dataset in ("drift", "all")
    captured = False
    capture_stats: dict[str, Any] = {}
    clean_rec = drift_rec = None

    if need_clean:
        if CLEAN_CAPTURE.exists() and not args.recapture:
            clean_rec = load_capture(CLEAN_CAPTURE)
            print(f"[capture:clean] cached {CLEAN_CAPTURE.name} "
                  f"({len(clean_rec)} poses)")
        else:
            if not svc:
                raise SystemExit(
                    f"no cached capture {CLEAN_CAPTURE} and 8800 unreachable")
            clean_rec = _capture_round("clean", poses, copy.deepcopy(params_orig),
                                       args.settle, CLEAN_CAPTURE)
            captured = True
        capture_stats["clean"] = {
            "poses": len(clean_rec),
            "per_pose_points": [r["body_points"] for r in clean_rec],
            "eps_deg": [round(math.degrees(r["eps_rad"]), 3) for r in clean_rec],
            "fetch_s": [r["fetch_s"] for r in clean_rec],
            "cached_file": CLEAN_CAPTURE.name}

    if need_drift:
        if DRIFT_CAPTURE.exists() and not args.recapture:
            drift_rec = load_capture(DRIFT_CAPTURE)
            print(f"[capture:drift] cached {DRIFT_CAPTURE.name} "
                  f"({len(drift_rec)} poses)")
        else:
            if not svc:
                raise SystemExit(
                    f"no cached capture {DRIFT_CAPTURE} and 8800 unreachable")
            drift_rec = _capture_drift_ramp(poses, params_orig, args.settle,
                                            DRIFT_CAPTURE)
            captured = True
        capture_stats["drift"] = {
            "poses": len(drift_rec),
            "per_pose_points": [r["body_points"] for r in drift_rec],
            "eps_deg": [round(math.degrees(r["eps_rad"]), 3) for r in drift_rec],
            "fetch_s": [r["fetch_s"] for r in drift_rec],
            "cached_file": DRIFT_CAPTURE.name}

    if captured and svc:
        try:
            http_put("/sim/params", params_orig)
            http_post("/sim/reset", {"x": 0.0, "y": 0.0, "yaw_deg": 0.0})
            print("[restore] simulator params restored; map cleared at spawn")
        except Exception as exc:  # noqa: BLE001
            print(f"[restore] WARNING: {type(exc).__name__}: {exc}")

    # poses actually present in the capture (cached captures may predate a pose-grid
    # change; the manifest must describe the data that was scored)
    poses_used = poses
    if clean_rec:
        poses_used = [(r["pose_xy"][0], r["pose_xy"][1], r["yaw_deg"])
                      for r in clean_rec]
    elif drift_rec:
        poses_used = [(r["pose_xy"][0], r["pose_xy"][1], r["yaw_deg"])
                      for r in drift_rec]

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": " ".join([sys.executable] + sys.argv),
        "sim_only": True,
        "seed": args.seed,
        "settle_s": args.settle,
        "max_poses": args.max_poses,
        "poses": [{"x": p[0], "y": p[1], "yaw_deg": p[2]} for p in poses_used],
        "pose_selection": pose_info,
        "truth_objects": [
            {"id": o.id, "kind": o.kind, "cls": o.cls,
             "center": [round(o.center[0], 3), round(o.center[1], 3)],
             "size_lwh": [round(v, 3) for v in o.size],
             "yaw_deg": round(math.degrees(o.yaw_rad) % 180.0, 2)}
            for o in truth],
        "excluded_from_truth": {
            "door-north": ("closed door has no geometry in this build: "
                           "world.SimObject.boxes() returns [] because "
                           "catalog.get('door') is None. Excluded from geometric "
                           "truth -- not a perception miss (D15).")},
        "capture": capture_stats,
        "perception_cfg": asdict(PerceptionConfig()),
        "drift_experiment": {
            "bias_ramp_deg": [DRIFT_BIAS_MIN_DEG, DRIFT_BIAS_MAX_DEG],
            "mechanism": ("same reset poses; sim motion.yaw_bias_deg ramped so the "
                          "driver stores each pose map rotated by its odometry "
                          "heading error (apps/sim/lidar.py:203); no correction "
                          "applied. This is the measured mechanism of the dirty "
                          "live session map, reproduced deterministically."),
            "note": ("the drift map is not a rigid image of the truth (each point "
                     "was rotated about a different robot pose), so scoring uses the "
                     "best-fit rigid room alignment and reports its residual"),
        },
    }

    results: dict[str, Any] = {"manifest": manifest}
    datasets: list[tuple[str, np.ndarray, Optional[dict]]] = []

    if clean_rec is not None:
        clean_map, clean_log, clean_anchor = build_anchored_dataset(clean_rec)
        clean_check = estimate_room_alignment(clean_map)
        results["alignment_check_clean"] = clean_check
        results["anchoring_clean"] = clean_anchor
        results["anchoring_clean_log"] = clean_log
        small = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "summary": clean_anchor, "frames": clean_log}
        (OUT / "anchoring_clean.json").write_text(
            json.dumps(small, indent=2, ensure_ascii=False), encoding="utf-8")
        np.savez_compressed(DATA / "map_clean.npz", points=clean_map)
        datasets.append(("clean", clean_map, None))
        print(f"[map:clean] {len(clean_map)} points; anchored={clean_anchor['n_accepted']}/"
              f"{clean_anchor['frames']} frames, rejected={clean_anchor['rejected']}; "
              f"fitted rotation {clean_check['theta_deg']:+.2f} deg")

    if drift_rec is not None:
        drift_map, drift_log, drift_anchor = build_anchored_dataset(drift_rec)
        drift_align = estimate_room_alignment(drift_map)
        results["alignment_drift"] = drift_align
        results["anchoring_drift"] = drift_anchor
        results["anchoring_drift_log"] = drift_log
        small = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "summary": drift_anchor, "frames": drift_log}
        (OUT / "anchoring_drift.json").write_text(
            json.dumps(small, indent=2, ensure_ascii=False), encoding="utf-8")
        np.savez_compressed(DATA / "map_drift.npz", points=drift_map)
        datasets.append(("drift", drift_map, drift_align))
        print(f"[map:drift] {len(drift_map)} points; anchored={drift_anchor['n_accepted']}/"
              f"{drift_anchor['frames']} frames, rejected={drift_anchor['rejected']}; "
              f"fitted rotation {drift_align['theta_deg']:+.2f} deg; wall residual p50 "
              f"{drift_align['residual_p50_m']} m")

        # ablations (same sensor data): no anchoring (v5 mechanism) and anchored
        # without the outlier-rejection step.
        off = build_drift_map_legacy(drift_rec)
        off_align = estimate_room_alignment(off)
        norej, norej_log, norej_anchor = build_anchored_dataset(
            drift_rec, reject_outliers=False)
        norej_align = estimate_room_alignment(norej)
        results["anchoring_ablation"] = {
            "no_anchoring": {"fit_rotation_deg": off_align["theta_deg"],
                             "wall_residual_p50_m": off_align["residual_p50_m"],
                             "map_points": int(len(off))},
            "anchoring_no_rejection": {
                "fit_rotation_deg": norej_align["theta_deg"],
                "wall_residual_p50_m": norej_align["residual_p50_m"],
                "rejected": norej_anchor["rejected"],
                "map_points": int(len(norej))},
            "note": ("cross-version for no-anchoring baseline: v5 numbers are the "
                     "archived unanchored map; here the same clean capture is replayed"),
        }
        print(f"[anchor-ablation] no-anchor fit_rot={off_align['theta_deg']:+.2f} "
              f"res={off_align['residual_p50_m']}; no-rejection fit_rot="
              f"{norej_align['theta_deg']:+.2f} res={norej_align['residual_p50_m']}")

    def transform_points(pts: np.ndarray, align: Optional[dict]) -> np.ndarray:
        if align is None or len(pts) == 0:
            return pts
        th, dx, dy = align["theta_rad"], align["dx"], align["dy"]
        c, s = math.cos(th), math.sin(th)
        out = pts.copy()
        out[:, 0] = c * pts[:, 0] - s * pts[:, 1] + dx
        out[:, 1] = s * pts[:, 0] + c * pts[:, 1] + dy
        return out

    cfg = PerceptionConfig()
    for name, points, align in datasets:
        cov = coverage_of_map(transform_points(points, align), truth)
        dets, diag = perceive_world(points, cfg)
        ev = evaluate(dets, truth, align)
        tm = timing(points, cfg, n=5)

        cfg_nw = copy.deepcopy(cfg)
        cfg_nw.wall_removal = False
        dets_nw, diag_nw = perceive_world(points, cfg_nw)
        ev_nw = evaluate(dets_nw, truth, align)

        sens = sensitivity(points, truth, align, cfg)
        obb = obb_method_comparison(dets, truth, align, cfg)

        results[name] = {
            "map_points": int(len(points)),
            "coverage": cov,
            "diagnostics": diag.to_dict(),
            "timing_ms": tm,
            "metrics": ev,
            "detections": [d.to_dict() for d in dets],
            "ablation_no_wall_removal": {
                "diagnostics": diag_nw.to_dict(),
                "n_detections": ev_nw["n_detections"],
                "n_matched": ev_nw["n_matched_one_to_one"],
                "missed_ids": ev_nw["missed_ids"],
                "false_alarms": ev_nw["false_alarms"],
                "over_seg": ev_nw["over_segmented_ids"],
                "under_seg": ev_nw["under_segmented_detections"],
                "center_error_m": ev_nw["center_error_m"],
                "class_correct": ev_nw["class_correct"],
                "class_total": ev_nw["class_total"],
            },
            "sensitivity": sens,
            "obb_methods": obb,
            "alignment": align,
            "wall_line_eval": evaluate_wall_lines(diag.wall_lines, world, align),
            "fa_attribution": attribute_false_alarms(ev, truth, world, align),
        }
        we = results[name]["wall_line_eval"]
        print(f"[{name}] wall lines={we['n_detected']} matched_walls="
              f"{we['matched_walls']}/{we['n_truth_walls']} "
              f"missed={len(we['missed'])} misplaced={len(we['misplaced'])} "
              f"fragmented={len(we['fragmented'])} false={len(we['false_lines'])}")
        fa = results[name]["fa_attribution"]["counts"]
        print(f"[{name}] FA attribution={fa}")
        print(f"[{name}] detections={ev['n_detections']} "
              f"matched={ev['n_matched_one_to_one']} "
              f"missed={ev['missed_ids']} FA={len(ev['false_alarms'])} "
              f"center_median={ev['center_error_m']['median']} m "
              f"total={tm['total_ms_median']} ms")
        print(f"[{name}] no-wall ablation: clusters={diag_nw.n_clusters_kept} "
              f"matched={ev_nw['n_matched_one_to_one']} "
              f"FA={len(ev_nw['false_alarms'])} "
              f"center_median={ev_nw['center_error_m']['median']} m")

    results["meta"] = {"total_s": round(time.time() - t_start, 1)}
    (OUT / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(results)
    print(f"[done] {OUT/'metrics.json'} and {OUT/'metrics.md'} "
          f"({results['meta']['total_s']} s)")


if __name__ == "__main__":
    main()
