"""perception.py -- stage 2: accumulated-point-cloud -> oriented semantic boxes.

Only this stage: take the driver's point cloud, put it in a fixed frame, remove the
room shell, cluster what is left and fit one oriented box per cluster.  No semantic
map, no planning, no agent adapter here (stages 3-6).

Provenance of every constant is measured, not guessed -- see plugins/lidar_nav/DESIGN.md
sections 2-4 and the probe scripts in plugins/lidar_nav/probe/:

  * `frame="body"` on GET /lidar/points is the ACCUMULATED map re-expressed in the
    current believed body frame, not a single scan (probe 01, DESIGN section 3).
    Re-projecting it with `p_world = t + R(yaw) p_body`, `z_world = z_body + 0.30`
    recovers the server's fixed world-frame map exactly (mm-level).
  * The floor is exactly z_world = 0 in simulation, so floor removal is a z threshold
    (`Z_MIN_WORLD = 0.05`); walls are 2.6 m high, so `Z_MAX_WORLD = 2.45`.
  * Naive DBSCAN on the raw map merges almost everything into one cluster because the
    room shell connects to every object touching it (probe 04: 28,696 of 39,074 points
    in one cluster).  Hough wall-line removal is therefore a required stage (probe 05).
  * 2-D nearest-neighbour spacing inside the map is exactly the 0.05 m voxel pitch, so
    DBSCAN eps must exceed 0.05*sqrt(2) ~ 0.071 m; 0.12 m is used.
  * `cv2.minAreaRect` beats PCA for yaw on partially observed objects (probe 04:
    chair yaw error 42.3 deg with PCA vs 0.1 deg with minAreaRect).

This module is pure geometry/numpy/cv2/sklearn.  It never talks to HTTP and never
imports project code, so it can be tested offline.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np
from sklearn.cluster import DBSCAN

# Where the floor sits in the body frame: z_world = z_body + FLOOR_Z_IN_BODY
# (apps/sim/world.py:36).  Used only by body_to_world/world_to_body.
FLOOR_Z_IN_BODY = 0.30

# Height band kept for perception, WORLD frame.
# Floor is exactly z=0 (probe 01/08); wall top is 2.6 m (apps/sim/seed.py:36).
Z_MIN_WORLD = 0.05
Z_MAX_WORLD = 2.45

# Wall extraction band.  v1-v4 used the tall band (0.80, 2.40) because the simulated
# sensor looked up to +52 deg.  The real L1 (v5) only sees up to +15.09 deg, so at 2 m
# it sees a wall only up to 0.2952 + 2*tan(15.09) = 0.83 m; the tall band is starved
# (measured: wall-band points 10,927 -> 1,459, Hough lines 8 -> 5; see METRICS 21).
# v5 therefore detects from a LOW band, which is visible at every range, and filters
# candidate lines by their support height (a real wall is also seen high somewhere).
LEGACY_WALL_BAND = (0.80, 2.40)     # v1-v4, kept for the archived numbers
WALL_BAND = (0.08, 0.60)            # v5 measured band (visible up to 0.60 m at 1.15 m)
WALL_MIN_LINE_M = 2.2               # measured: longest furniture edge 1.90 m (sofa)
WALL_SUPPORT_Z_MIN = 1.0            # a real wall is seen >=1 m high from >=2.6 m away
# Top-surface completion.  Measured: the v4 tabletop is split into two components even
# at DBSCAN eps 0.25 (seam between the ring swaths >0.25 m), while both halves have the
# same top height.  Joining same-height top points inside an aligned expanded box cannot
# be done by DBSCAN eps without swallowing neighbours, so it is an explicit step.
TOP_BAND_M = 0.12
TOP_EXPAND_L_M = 0.70
TOP_EXPAND_W_M = 0.50

# Voxel pitch of the source map (apps/sim/params.py:48).
VOXEL_M = 0.05

# Empirical class prototypes, from apps/sim/catalog.py footprints/heights (metres).
# L >= W.  These are the furniture actually measurable in the default room.
PROTOTYPES: dict[str, tuple[float, float, float]] = {
    "cube":  (0.42, 0.43, 0.35),   # catalog "box"
    "chair": (0.46, 0.46, 0.90),
    "table": (1.21, 0.81, 0.76),
}
OTHER_PROTOTYPES: dict[str, tuple[float, float, float]] = {
    "sofa":    (1.90, 0.85, 0.82),
    "cabinet": (0.92, 0.47, 1.84),
    "fridge":  (0.70, 0.75, 1.85),
    "plant":   (0.60, 0.56, 1.30),
    "trash":   (0.35, 0.32, 0.56),
    "person":  (0.24, 0.56, 1.72),
}

TARGET_CLASSES = ("cube", "chair", "table", "other")

# Truth kinds -> the task's 4 classes.  Used by bench.py as well.
TRUTH_CLASS = {
    "box": "cube", "chair": "chair", "table": "table",
    "sofa": "other", "cabinet": "other", "fridge": "other",
    "plant": "other", "trash": "other", "person": "other",
}


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

@dataclass
class PerceptionConfig:
    """Everything the pipeline can be tuned by, with its measured default."""

    z_min: float = Z_MIN_WORLD
    z_max: float = Z_MAX_WORLD

    wall_removal: bool = True
    wall_band: tuple[float, float] = WALL_BAND
    wall_res: float = VOXEL_M
    hough_threshold: int = 25
    hough_min_line_m: float = 1.0
    hough_max_gap_m: float = 0.12
    merge_angle_deg: float = 5.0
    merge_perp_m: float = 0.10
    wall_thresh_m: float = 0.12
    wall_min_line_m: float = WALL_MIN_LINE_M
    wall_support_z_min: float = WALL_SUPPORT_Z_MIN
    top_completion: bool = True

    eps: float = 0.12
    min_samples: int = 5
    min_cluster_points: int = 15

    size_trim_pct: tuple[float, float] = (2.0, 98.0)
    height_trim_pct: tuple[float, float] = (2.0, 98.0)
    # Reject wall remnants / floor slivers before classification.
    min_height_m: float = 0.10
    min_width_m: float = 0.15
    max_length_m: float = 2.60
    max_height_m: float = 2.10      # taller than any catalog furniture (1.85 m)


@dataclass(frozen=True)
class Pose:
    """Robot position/heading in the map frame (odom world frame)."""

    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class WallLine:
    a: tuple[float, float]
    b: tuple[float, float]
    angle_deg: float
    length_m: float
    n_segments: int = 1


@dataclass
class OrientedBox:
    """An oriented box standing on the floor, in the map/world frame."""

    center: tuple[float, float, float]   # cx, cy, z centre
    size: tuple[float, float, float]     # L >= W, H
    yaw_rad: float
    z0: float
    z1: float

    @property
    def yaw_deg(self) -> float:
        return math.degrees(self.yaw_rad)


@dataclass
class Detection:
    box: OrientedBox
    kind: str
    subkind: Optional[str]
    confidence: float
    n_points: int
    reasons: list[str] = field(default_factory=list)
    points: Optional[np.ndarray] = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind, "subkind": self.subkind,
            "confidence": round(self.confidence, 3),
            "n_points": int(self.n_points),
            "center": [round(v, 3) for v in self.box.center],
            "size": [round(v, 3) for v in self.box.size],
            "yaw_deg": round(self.box.yaw_deg, 1),
            "reasons": list(self.reasons),
        }


@dataclass
class PerceptionDiagnostics:
    map_points: int = 0
    after_height_crop: int = 0
    wall_points_removed: int = 0
    clustering_points: int = 0
    n_wall_lines: int = 0
    n_clusters_raw: int = 0
    n_clusters_kept: int = 0
    n_clusters_filtered: int = 0
    timings_ms: dict[str, float] = field(default_factory=dict)
    wall_lines: list[WallLine] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "map_points": self.map_points,
            "after_height_crop": self.after_height_crop,
            "wall_points_removed": self.wall_points_removed,
            "clustering_points": self.clustering_points,
            "n_wall_lines": self.n_wall_lines,
            "n_clusters_raw": self.n_clusters_raw,
            "n_clusters_kept": self.n_clusters_kept,
            "n_clusters_filtered": self.n_clusters_filtered,
            "timings_ms": {k: round(v, 2) for k, v in self.timings_ms.items()},
        }
        d["wall_lines"] = [
            {"a": [round(l.a[0], 3), round(l.a[1], 3)],
             "b": [round(l.b[0], 3), round(l.b[1], 3)],
             "angle_deg": round(l.angle_deg, 2),
             "length_m": round(l.length_m, 2)} for l in self.wall_lines]
        return d


# ---------------------------------------------------------------------------
# frame conversion / pre-processing
# ---------------------------------------------------------------------------

def body_to_world(points: np.ndarray, pose: Pose) -> np.ndarray:
    """p_world = t + R(yaw) p_body, z_world = z_body + FLOOR_Z_IN_BODY.

    This is the exact inverse of the server's `LidarSim.points_body`
    (apps/sim/lidar.py:318-332), so applying it recovers the stored map.
    """
    arr = np.asarray(points, dtype=float)
    if arr.size == 0:
        return arr.reshape(0, 3)
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    out = np.empty_like(arr)
    out[:, 0] = pose.x + arr[:, 0] * c - arr[:, 1] * s
    out[:, 1] = pose.y + arr[:, 0] * s + arr[:, 1] * c
    out[:, 2] = arr[:, 2] + FLOOR_Z_IN_BODY
    return out


def world_to_body(points: np.ndarray, pose: Pose) -> np.ndarray:
    """Inverse of body_to_world (used by the controller stage later)."""
    arr = np.asarray(points, dtype=float)
    if arr.size == 0:
        return arr.reshape(0, 3)
    c, s = math.cos(-pose.yaw), math.sin(-pose.yaw)
    d = arr[:, :2] - np.array([pose.x, pose.y])
    out = np.empty_like(arr)
    out[:, 0] = d[:, 0] * c - d[:, 1] * s
    out[:, 1] = d[:, 0] * s + d[:, 1] * c
    out[:, 2] = arr[:, 2] - FLOOR_Z_IN_BODY
    return out


def crop_height(points: np.ndarray, cfg: PerceptionConfig = PerceptionConfig()
                ) -> np.ndarray:
    """Keep points that can be furniture: above the floor and below the wall top."""
    arr = np.asarray(points, dtype=float)
    if arr.size == 0:
        return arr.reshape(0, 3)
    z = arr[:, 2]
    return arr[(z >= cfg.z_min) & (z <= cfg.z_max)]


def dedupe_voxels(points: np.ndarray, res: float = VOXEL_M) -> np.ndarray:
    """Collapse points to unique voxel centres (input is already voxelised)."""
    arr = np.asarray(points, dtype=float)
    if arr.size == 0:
        return arr.reshape(0, 3)
    keys = np.round(arr / res).astype(np.int64)
    _, keep = np.unique(keys, axis=0, return_index=True)
    return arr[np.sort(keep)]


# ---------------------------------------------------------------------------
# wall extraction
# ---------------------------------------------------------------------------

def _rasterize(points_xy: np.ndarray, res: float, pad: float = 0.5):
    x0 = float(points_xy[:, 0].min()) - pad
    y0 = float(points_xy[:, 1].min()) - pad
    w = int((points_xy[:, 0].max() - x0) / res) + 2
    h = int((points_xy[:, 1].max() - y0) / res) + 2
    img = np.zeros((h, w), dtype=np.uint8)
    ix = ((points_xy[:, 0] - x0) / res).astype(int)
    iy = ((points_xy[:, 1] - y0) / res).astype(int)
    img[np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)] = 255
    return img, x0, y0


def _merge_segments(segments: list[dict], angle_tol_deg: float,
                    perp_tol_m: float) -> list[WallLine]:
    """Group near-collinear Hough segments into one line each."""
    groups: list[dict] = []
    for seg in segments:
        ax, ay = seg["a"]
        bx, by = seg["b"]
        ang = math.atan2(by - ay, bx - ax)
        placed = False
        for g in groups:
            dang = abs((ang - g["angle"] + math.pi / 2) % math.pi - math.pi / 2)
            if math.degrees(dang) > angle_tol_deg:
                continue
            ga = g["a"]
            ca, cb = math.cos(g["angle"]), math.sin(g["angle"])
            # perpendicular distance of both endpoints to the group's line
            d1 = abs(-cb * (ax - ga[0]) + ca * (ay - ga[1]))
            d2 = abs(-cb * (bx - ga[0]) + ca * (by - ga[1]))
            if d1 <= perp_tol_m and d2 <= perp_tol_m:
                g["segs"].append(seg)
                placed = True
                break
        if not placed:
            groups.append({"angle": ang, "a": (ax, ay), "segs": [seg]})

    out: list[WallLine] = []
    for g in groups:
        pts = [p for s in g["segs"] for p in (s["a"], s["b"])]
        ca, sa = math.cos(g["angle"]), math.sin(g["angle"])
        pts.sort(key=lambda p: (p[0] - g["a"][0]) * ca + (p[1] - g["a"][1]) * sa)
        a, b = pts[0], pts[-1]
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        out.append(WallLine(a=a, b=b,
                            angle_deg=math.degrees(g["angle"]),
                            length_m=length, n_segments=len(g["segs"])))
    return out


def _line_support(arr: np.ndarray, line: WallLine, perp_m: float = 0.15
                  ) -> tuple[int, float]:
    """(support point count, max support height) for a candidate line."""
    a = np.asarray(line.a, dtype=float)
    b = np.asarray(line.b, dtype=float)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-9:
        return 0, 0.0
    u = d / L
    rel = arr[:, :2] - a
    t = rel @ u
    perp = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
    sup = (t >= -0.10) & (t <= L + 0.10) & (perp <= perp_m)
    n = int(sup.sum())
    return n, (float(arr[sup, 2].max()) if n else 0.0)


def extract_wall_lines(points_world: np.ndarray,
                       cfg: PerceptionConfig = PerceptionConfig()
                       ) -> list[WallLine]:
    """Find the room shell as long straight structures (v5: low band + height support).

    Why a low band: the real L1 sees upward only to +15.09 deg, so the height of wall
    it can see grows with range (measured curve in METRICS 21).  A low band is visible
    at every range and therefore keeps the shell continuous.  Furniture enters that
    band too, so each merged candidate must also (a) be at least `wall_min_line_m`
    long (longest furniture edge 1.90 m) and (b) have been seen at least
    `wall_support_z_min` high somewhere along its support, which requires a real wall
    at >=2.6 m range -- the measured geometry, not a per-object truth check.
    """
    arr = np.asarray(points_world, dtype=float)
    if arr.size == 0:
        return []
    z = arr[:, 2]
    band = arr[(z >= cfg.wall_band[0]) & (z <= cfg.wall_band[1])]
    if len(band) < 150:
        return []
    img, x0, y0 = _rasterize(band[:, :2], cfg.wall_res, pad=0.5)
    raw = cv2.HoughLinesP(
        img, 1, np.pi / 180.0,
        threshold=cfg.hough_threshold,
        minLineLength=max(2, int(cfg.hough_min_line_m / cfg.wall_res)),
        maxLineGap=max(1, int(cfg.hough_max_gap_m / cfg.wall_res)))
    if raw is None:
        return []
    segments = []
    # OpenCV builds differ here: some return (N, 1, 4) and some return (N, 4).
    # Normalise to rows of four so the plugin does not depend on the build it runs on.
    for px1, py1, px2, py2 in np.asarray(raw).reshape(-1, 4):
        segments.append({
            "a": (float(x0 + px1 * cfg.wall_res), float(y0 + py1 * cfg.wall_res)),
            "b": (float(x0 + px2 * cfg.wall_res), float(y0 + py2 * cfg.wall_res)),
        })
    lines = _merge_segments(segments, cfg.merge_angle_deg, cfg.merge_perp_m)
    out: list[WallLine] = []
    for line in lines:
        if line.length_m < cfg.wall_min_line_m:
            continue
        n_sup, z_max = _line_support(arr, line)
        if n_sup < 30 or z_max < cfg.wall_support_z_min:
            continue
        out.append(line)
    return out


def _distance_to_segment(xy: np.ndarray, a, b) -> np.ndarray:
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-12:
        return np.hypot(xy[:, 0] - ax, xy[:, 1] - ay)
    t = ((xy[:, 0] - ax) * dx + (xy[:, 1] - ay) * dy) / l2
    t = np.clip(t, 0.0, 1.0)
    px = ax + t * dx
    py = ay + t * dy
    return np.hypot(xy[:, 0] - px, xy[:, 1] - py)


def remove_wall_points(points_world: np.ndarray, lines: list[WallLine],
                       thresh_m: float = 0.12, extend_m: float = 0.40
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Split points into (kept, wall).  `wall` is a boolean mask.

    Segments are extended by `extend_m` along their direction before the distance
    test: Hough lines often stop at an occluder (furniture against a wall), and the
    wall continues behind it.  Extension removes those remnants without widening the
    perpendicular tolerance, so furniture standing in front of a wall is not eaten.
    """
    arr = np.asarray(points_world, dtype=float)
    if arr.size == 0 or not lines:
        return arr, np.zeros(len(arr), dtype=bool)
    dmin = np.full(len(arr), np.inf)
    for line in lines:
        ax, ay = line.a
        bx, by = line.b
        L = math.hypot(bx - ax, by - ay)
        if L > 1e-6:
            ux, uy = (bx - ax) / L, (by - ay) / L
            ax, ay = ax - ux * extend_m, ay - uy * extend_m
            bx, by = bx + ux * extend_m, by + uy * extend_m
        dmin = np.minimum(dmin, _distance_to_segment(arr[:, :2], (ax, ay),
                                                     (bx, by)))
    mask = dmin < thresh_m
    return arr[~mask], mask


# ---------------------------------------------------------------------------
# clustering and oriented boxes
# ---------------------------------------------------------------------------

def cluster_objects(points_world: np.ndarray,
                    cfg: PerceptionConfig = PerceptionConfig()
                    ) -> tuple[list[np.ndarray], int, np.ndarray]:
    """2-D DBSCAN on the ground plane.

    Returns (clusters, n_clusters_raw, labels).  Clusters kept are those with at
    least `cfg.min_cluster_points` points; a cluster is a slice of `points_world`.
    """
    arr = np.asarray(points_world, dtype=float)
    if len(arr) < cfg.min_samples:
        return [], 0, np.full(len(arr), -1, dtype=int)
    labels = DBSCAN(eps=cfg.eps, min_samples=cfg.min_samples).fit_predict(arr[:, :2])
    uniq = [int(u) for u in np.unique(labels) if u != -1]
    clusters = []
    for u in uniq:
        if int((labels == u).sum()) >= cfg.min_cluster_points:
            clusters.append(arr[labels == u])
    return clusters, len(uniq), labels


def _trimmed_along(proj: np.ndarray, pct: tuple[float, float]) -> tuple[float, float]:
    lo = float(np.percentile(proj, pct[0]))
    hi = float(np.percentile(proj, pct[1]))
    return lo, hi


def fit_obb_rect(cluster_world: np.ndarray,
                 cfg: PerceptionConfig = PerceptionConfig()) -> OrientedBox:
    """Oriented box via cv2.minAreaRect on the convex hull, with trimmed extents.

    The hull+minAreaRect gives a robust initial angle; the final L/W/centre come from
    percentile-trimmed projections along that rectangle's axes, so a few smeared
    points cannot stretch the box (measured need: DESIGN 4.5).
    """
    cluster = np.asarray(cluster_world, dtype=float)
    xy32 = cluster[:, :2].astype(np.float32)
    hull = cv2.convexHull(xy32)
    (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(hull)
    if rw < rh:
        rw, rh = rh, rw
        ang += 90.0
    th = math.radians(ang)
    ux, uy = math.cos(th), math.sin(th)
    vx, vy = -uy, ux
    dx = cluster[:, 0] - rcx
    dy = cluster[:, 1] - rcy
    pu = dx * ux + dy * uy
    pv = dx * vx + dy * vy
    lo_u, hi_u = _trimmed_along(pu, cfg.size_trim_pct)
    lo_v, hi_v = _trimmed_along(pv, cfg.size_trim_pct)
    length = hi_u - lo_u
    width = hi_v - lo_v
    if width > length:                      # keep L >= W
        length, width = width, length
        ux, uy, vx, vy = vx, vy, -ux, -uy
        ang += 90.0
        lo_u, hi_u, lo_v, hi_v = lo_v, hi_v, -hi_u, -lo_u
    cu = 0.5 * (lo_u + hi_u)
    cv = 0.5 * (lo_v + hi_v)
    cx = rcx + ux * cu + vx * cv
    cy = rcy + uy * cu + vy * cv
    th = math.atan2(uy, ux)
    th = (th + math.pi / 2.0) % math.pi - math.pi / 2.0      # (-90, 90]
    z = cluster[:, 2]
    z0 = float(np.percentile(z, cfg.height_trim_pct[0])) - 0.5 * VOXEL_M
    z1 = float(np.percentile(z, cfg.height_trim_pct[1])) + 0.5 * VOXEL_M
    z0 = max(0.0, z0)
    return OrientedBox(center=(float(cx), float(cy), float(0.5 * (z0 + z1))),
                       size=(float(length), float(width), float(z1 - z0)),
                       yaw_rad=th, z0=float(z0), z1=float(z1))


def fit_obb_pca(cluster_world: np.ndarray,
                cfg: PerceptionConfig = PerceptionConfig()) -> OrientedBox:
    """PCA oriented box -- kept ONLY for the required PCA vs minAreaRect comparison.

    Measured on truth-associated points (probe 04): PCA yaw errors up to 42 deg on
    near-square/partially-observed objects, minAreaRect <= 5.2 deg.  Not the default.
    """
    cluster = np.asarray(cluster_world, dtype=float)
    xy = cluster[:, :2]
    mean = xy.mean(axis=0)
    d = xy - mean
    cov = d.T @ d / max(1, len(d) - 1)
    w, v = np.linalg.eigh(cov)
    major = v[:, int(np.argmax(w))]
    th = math.atan2(major[1], major[0])
    ux, uy = math.cos(th), math.sin(th)
    vx, vy = -uy, ux
    pu = d[:, 0] * ux + d[:, 1] * uy
    pv = d[:, 0] * vx + d[:, 1] * vy
    lo_u, hi_u = _trimmed_along(pu, cfg.size_trim_pct)
    lo_v, hi_v = _trimmed_along(pv, cfg.size_trim_pct)
    length, width = hi_u - lo_u, hi_v - lo_v
    if width > length:
        length, width = width, length
        ux, uy, vx, vy = vx, vy, -ux, -uy
        lo_u, hi_u, lo_v, hi_v = lo_v, hi_v, -hi_u, -lo_u
    cu = 0.5 * (lo_u + hi_u)
    cv = 0.5 * (lo_v + hi_v)
    cx = mean[0] + ux * cu + vx * cv
    cy = mean[1] + uy * cu + vy * cv
    th = (math.atan2(uy, ux) + math.pi / 2.0) % math.pi - math.pi / 2.0
    z = cluster[:, 2]
    z0 = max(0.0, float(np.percentile(z, cfg.height_trim_pct[0])) - 0.5 * VOXEL_M)
    z1 = float(np.percentile(z, cfg.height_trim_pct[1])) + 0.5 * VOXEL_M
    return OrientedBox(center=(float(cx), float(cy), float(0.5 * (z0 + z1))),
                       size=(float(length), float(width), float(z1 - z0)),
                       yaw_rad=th, z0=float(z0), z1=float(z1))


# ---------------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------------

def _proto_score(size: tuple[float, float, float],
                 proto: tuple[float, float, float]) -> float:
    """1.0 for an exact prototype match, decaying with normalised dimension error."""
    scale = (0.35, 0.35, 0.45)
    e = math.sqrt(sum(((a - b) / s) ** 2 for a, b, s in zip(size, proto, scale))
                  / 3.0)
    return math.exp(-e)


def classify_box(box: OrientedBox, n_points: int, z_layers: Optional[int] = None,
                 seen_count: int = 1) -> tuple[str, Optional[str], float, list[str]]:
    """Rule-based cube/chair/table/other, with an interpretable confidence.

    Thresholds come from the catalog prototypes (cube 0.42x0.43x0.35, chair
    0.46x0.46x0.90, table 1.21x0.81x0.76) and were calibrated on the clean benchmark.
    Two things the first version got wrong and this fixes, both measured:

      * the 0.56 m trash bin fits the box footprint rule, so cube also needs H <= 0.32;
      * a sofa (1.90x0.85, but H observed as 0.60 from the front) fits the table height
        rule, so table additionally requires an aspect ratio (L/W) <= 1.9.

    A partially observed chair or table can come out as a thin slab (only one face was
    sampled).  Those get explicit fallbacks instead of being forced into `other`.
    Anything else is `other` with the nearest catalog sub-kind -- never forced.
    """
    L, W, H = box.size
    reasons: list[str] = []

    def add(s: str) -> None:
        reasons.append(s)

    kind: Optional[str] = None
    subkind: Optional[str] = None
    if max(L, W) <= 0.60 and H <= 0.32:
        kind = "cube"
        add(f"max footprint {max(L, W):.2f} <= 0.60 and H {H:.2f} <= 0.32 -> cube")
    elif L >= 0.95 and W >= 0.55 and 0.55 <= H <= 0.95 and L / max(W, 1e-6) <= 1.9:
        kind = "table"
        add(f"L {L:.2f} >= 0.95, W {W:.2f} >= 0.55, H {H:.2f} in [0.55,0.95], "
            f"L/W {L / max(W, 1e-6):.2f} <= 1.9 -> table")
    elif max(L, W) <= 0.75 and 0.55 <= H <= 1.15:
        kind = "chair"
        add(f"max footprint {max(L, W):.2f} <= 0.75 and H {H:.2f} in [0.55,1.15] "
            f"-> chair")
    elif W < 0.20 and 0.55 <= H <= 1.15:
        # one face only, thin slab: use the length to tell table from chair
        if L >= 0.75:
            kind = "table"
            add(f"thin slab (W {W:.2f}) with L {L:.2f} >= 0.75 and H {H:.2f} "
                f"-> partially observed table")
        elif 0.25 <= L <= 0.75:
            kind = "chair"
            add(f"thin slab (W {W:.2f}) with L {L:.2f} in [0.25,0.75] and "
                f"H {H:.2f} -> partially observed chair")
    if kind is None:
        kind = "other"
        best = min(OTHER_PROTOTYPES.items(),
                   key=lambda kv: math.dist((L, W, H), kv[1]))
        subkind = best[0]
        add(f"no cube/chair/table rule matched; nearest prototype {subkind} "
            f"{best[1][0]:.2f}x{best[1][1]:.2f}x{best[1][2]:.2f}")

    proto = (OTHER_PROTOTYPES[subkind] if kind == "other"
             else PROTOTYPES[kind])
    s_proto = _proto_score((L, W, H), proto)
    s_points = min(1.0, n_points / 50.0)
    if kind in ("table", "chair", "cube") and W < 0.20:
        s_proto *= 0.7             # thin slab: the second dimension was not measured
    if z_layers is not None and H > 0:
        s_height = min(1.0, z_layers / max(1.0, H / VOXEL_M))
    else:
        s_height = 0.5
    s_views = min(1.0, seen_count / 3.0)
    conf = 0.45 * s_proto + 0.20 * s_points + 0.20 * s_height + 0.15 * s_views
    add(f"confidence: proto={s_proto:.2f} points={s_points:.2f} "
        f"height={s_height:.2f} views={s_views:.2f}")
    return kind, subkind, float(min(1.0, max(0.0, conf))), reasons


# ---------------------------------------------------------------------------
# top level
# ---------------------------------------------------------------------------

def _complete_top(cluster: np.ndarray, kept: np.ndarray, box: OrientedBox,
                  cfg: PerceptionConfig) -> tuple[np.ndarray, OrientedBox]:
    """Join same-height top-surface points of an aligned, partially split object.

    Physical basis (measured, METRICS 21): the down-looking v4/v5 sensor samples a
    horizontal surface as disjoint ring swaths; the seam between swaths can be
    >0.25 m, so 2-D DBSCAN at the 0.05 m voxel pitch cannot bridge it without also
    merging neighbours.  Both halves of the table top have the same height and axis
    direction, so candidates are limited to the cluster's top band and an expanded,
    yaw-aligned box.  No truth data is used; the expansion is in units of the observed
    object size.
    """
    if not cfg.top_completion or len(cluster) < cfg.min_cluster_points:
        return cluster, box
    th = box.yaw_rad
    ux, uy = math.cos(th), math.sin(th)
    vx, vy = -uy, ux
    d = kept[:, :2] - np.asarray(box.center[:2], dtype=float)
    pu = d[:, 0] * ux + d[:, 1] * uy
    pv = d[:, 0] * vx + d[:, 1] * vy
    z = kept[:, 2]
    half_l = 0.5 * box.size[0]
    half_w = 0.5 * box.size[1]
    cand = ((np.abs(pu) <= half_l + TOP_EXPAND_L_M * max(0.5, box.size[0]))
            & (np.abs(pv) <= half_w + TOP_EXPAND_W_M * max(0.5, box.size[1]))
            & (z >= box.z1 - TOP_BAND_M) & (z <= box.z1 + 0.10))
    extra = kept[cand]
    if len(extra) < 5:
        return cluster, box
    union = np.vstack([cluster, extra])
    if len(union) == len(cluster):
        return cluster, box
    box2 = fit_obb_rect(union, cfg)
    # Never let completion make the object more than the catalog limit; fall back.
    if box2.size[0] > cfg.max_length_m or box2.size[2] > cfg.max_height_m:
        return cluster, box
    return union, box2


def perceive_world(points_world: np.ndarray,
                   cfg: PerceptionConfig = PerceptionConfig()
                   ) -> tuple[list[Detection], PerceptionDiagnostics]:
    """Perception on a cloud that is ALREADY in the fixed map/world frame.

    This is what the benchmark calls (its maps are built by re-projecting and merging
    per-pose clouds).  The plugin calls `perceive(points_body, pose)` instead.
    """
    return _perceive_world(np.asarray(points_world, dtype=float), cfg)


def perceive(points_body: np.ndarray, pose: Pose,
             cfg: PerceptionConfig = PerceptionConfig()
             ) -> tuple[list[Detection], PerceptionDiagnostics]:
    """Body cloud + pose -> oriented detections in the fixed map/world frame."""
    return _perceive_world(body_to_world(points_body, pose), cfg)


def _perceive_world(world: np.ndarray,
                    cfg: PerceptionConfig = PerceptionConfig()
                    ) -> tuple[list[Detection], PerceptionDiagnostics]:
    """Pipeline on world-frame points.

    Stages, in order (each timed separately in diagnostics):
      1. height crop (floor removal)
      2. Hough wall-line extraction and removal (may be disabled for the ablation)
      3. 2-D DBSCAN
      4. minAreaRect OBB + classification
    """
    diag = PerceptionDiagnostics()
    t_total = time.perf_counter()

    t0 = time.perf_counter()
    diag.map_points = int(len(world))
    t1 = time.perf_counter()

    cropped = crop_height(world, cfg)
    diag.after_height_crop = int(len(cropped))
    t2 = time.perf_counter()

    lines: list[WallLine] = []
    if cfg.wall_removal and len(cropped):
        lines = extract_wall_lines(cropped, cfg)
        kept, wall_mask = remove_wall_points(cropped, lines, cfg.wall_thresh_m)
        diag.wall_points_removed = int(wall_mask.sum())
    else:
        kept = cropped
    diag.n_wall_lines = len(lines)
    diag.wall_lines = lines
    diag.clustering_points = int(len(kept))
    t3 = time.perf_counter()

    clusters, n_raw, _ = cluster_objects(kept, cfg)
    diag.n_clusters_raw = n_raw
    diag.n_clusters_kept = len(clusters)
    t4 = time.perf_counter()

    detections: list[Detection] = []
    for cluster in clusters:
        box = fit_obb_rect(cluster, cfg)
        cluster, box = _complete_top(cluster, kept, box, cfg)
        L, W, H = box.size
        # Validity filter: a stack of wall points or a floor sliver is not furniture.
        # (Measured need: without it the live map produces thin wall remnants as
        # false alarms; see DESIGN 4.3 and the ablation in METRICS.md.)
        # Wall remnants are tall and thin; partially observed chairs/tables can be
        # thin too, so thinness alone only disqualifies a TALL slab (a wall piece).
        if (H < cfg.min_height_m or L > cfg.max_length_m
                or H > cfg.max_height_m or (W < cfg.min_width_m and H > 1.20)):
            diag.n_clusters_filtered += 1
            continue
        z_layers = int(np.unique(np.round(cluster[:, 2] / VOXEL_M)).size)
        kind, subkind, conf, reasons = classify_box(
            box, len(cluster), z_layers=z_layers, seen_count=1)
        detections.append(Detection(box=box, kind=kind, subkind=subkind,
                                    confidence=conf, n_points=int(len(cluster)),
                                    reasons=reasons, points=cluster))
    detections.sort(key=lambda d: -d.n_points)
    t5 = time.perf_counter()

    diag.timings_ms = {
        "to_world": (t1 - t0) * 1000.0,
        "height_crop": (t2 - t1) * 1000.0,
        "wall_removal": (t3 - t2) * 1000.0,
        "dbscan": (t4 - t3) * 1000.0,
        "obb_classify": (t5 - t4) * 1000.0,
        "total": (t5 - t_total) * 1000.0,
    }
    return detections, diag
