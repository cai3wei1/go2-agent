"""anchoring.py -- phase 5: map -> pose feedback via wall-direction alignment.

Only one map is used (the anchored one).  For every incoming frame, BEFORE merging it
into the accumulated map, estimate the yaw correction that best aligns the frame's wall
directions with the map's wall directions, rotate the frame about the robot's believed
position by that correction, and then merge.  This adds the missing map->pose channel.

Geometry used: walls are long straight structures, so the distribution of wall-line
directions is a usable shape descriptor.  NO rectangle / orthogonality / room-shape
prior is used: the score is a 1-D circular correlation of direction histograms only.
No ground truth is used by the estimator; measured eps is logged for audit only.

Search: dyaw in [-10, +10] deg, step 0.25 deg (81 hypotheses).  Score: Bhattacharyya
coefficient between the normalised, smoothed direction histograms (1 deg bins over
0..180 deg, line length weighted).  A correction is REJECTED if the score is weak, the
peak is ambiguous, or (by construction) outside +/-10 deg.  Rejections are counted.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

import perception as P

BIN_DEG = 1.0
N_BINS = int(180.0 / BIN_DEG)


@dataclass
class AnchoringConfig:
    max_correction_deg: float = 10.0      # geometric sanity limit (reject beyond)
    step_deg: float = 0.25
    min_score: float = 0.55               # Bhattacharyya coefficient floor
    ambiguity_margin: float = 0.03        # second peak this close -> ambiguous
    min_ambiguous_sep_deg: float = 3.0
    min_frame_lines: int = 1
    min_map_lines: int = 1
    fallback_perp_m: float = 0.20
    fallback_min_score: float = 0.02
    fallback_z_min: float = 0.10
    min_map_points: int = 200
    use_wall_lengths: bool = True
    # Which estimator estimates the yaw correction. "cloud" is a point-cloud
    # correlation against the accumulated map and does not need wall lines; "walls"
    # is the original wall-direction histogram, kept for the ablation in the paper.
    method: str = "cloud"
    cloud_res_m: float = 0.05
    cloud_sigma_m: float = 0.15        # smooth score: exp(-(d/sigma)^2)
    cloud_score_min: float = 0.55      # absolute floor for accepting a peak
    cloud_improve_margin: float = 0.02  # must beat "no rotation" by this much
    cloud_max_points: int = 1500       # subsample of the frame used for scoring
    cloud_z_min: float = 0.20          # ignore floor/leg noise
    cloud_step_deg: float = 0.5


def _smooth(hist: np.ndarray, sigma_bins: float = 1.5) -> np.ndarray:
    r = int(max(1, round(3 * sigma_bins)))
    x = np.arange(-r, r + 1, dtype=float)
    k = np.exp(-0.5 * (x / sigma_bins) ** 2)
    k /= k.sum()
    return np.convolve(hist, k, mode="same")


def wall_direction_histogram(points: np.ndarray,
                             cfg: Optional[P.PerceptionConfig] = None,
                             acfg: Optional[AnchoringConfig] = None
                             ) -> Optional[np.ndarray]:
    """Normalised direction histogram of detected wall lines (no truth involved)."""
    cfg = cfg or P.PerceptionConfig()
    acfg = acfg or AnchoringConfig()
    if points is None or len(points) < acfg.min_map_points:
        return None
    lines = P.extract_wall_lines(points, cfg)
    if len(lines) < acfg.min_frame_lines:
        return None
    hist = np.zeros(N_BINS, dtype=float)
    for ln in lines:
        ang = ln.angle_deg % 180.0
        w = max(ln.length_m, 0.5) if acfg.use_wall_lengths else 1.0
        hist[int(ang / BIN_DEG) % N_BINS] += w
    if hist.sum() <= 0:
        return None
    hist = _smooth(hist)
    return hist / hist.sum()


def _shift(hist: np.ndarray, deg: float) -> np.ndarray:
    """Rotate a direction histogram by `deg` (angle -> angle + deg)."""
    return np.roll(hist, int(round(deg / BIN_DEG)))


def _line_support_score(frame_pts: np.ndarray, lines, centre: tuple[float, float],
                        deg: float, perp_m: float) -> float:
    """Fraction of frame points that land within `perp_m` of a map wall line."""
    xy = frame_pts[:, :2]
    if deg != 0.0:
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        dx, dy = xy[:, 0] - centre[0], xy[:, 1] - centre[1]
        xy = np.stack([centre[0] + c * dx - s * dy,
                       centre[1] + s * dx + c * dy], axis=1)
    best = np.full(len(xy), np.inf)
    for ln in lines:
        ax, ay = ln.a
        bx, by = ln.b
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            d = np.hypot(xy[:, 0] - ax, xy[:, 1] - ay)
        else:
            t = ((xy[:, 0] - ax) * dx + (xy[:, 1] - ay) * dy) / l2
            t = np.clip(t, -0.2, 1.2)          # allow the same 0.4 m extension
            px, py = ax + t * dx, ay + t * dy
            d = np.hypot(xy[:, 0] - px, xy[:, 1] - py)
        best = np.minimum(best, d)
    return float(np.mean(best <= perp_m))


def _occupancy_edt(points: np.ndarray, res: float = 0.05):
    """2D Euclidean distance transform of the map cloud, in metres.

    Returns (edt, origin_xy, res) where edt[iy, ix] is the distance from that cell to
    the nearest map point. Cheap enough to rebuild per frame: the map is a few tens of
    thousands of points and the grid is a couple of hundred cells per side.
    """
    from scipy.ndimage import distance_transform_edt

    xy = np.asarray(points, dtype=float)[:, :2]
    if len(xy) < 20:
        return None
    lo = xy.min(axis=0) - 1.0
    hi = xy.max(axis=0) + 1.0
    w = int(math.ceil((hi[0] - lo[0]) / res)) + 1
    h = int(math.ceil((hi[1] - lo[1]) / res)) + 1
    occ = np.zeros((h, w), dtype=bool)
    ix = np.floor((xy[:, 0] - lo[0]) / res).astype(int)
    iy = np.floor((xy[:, 1] - lo[1]) / res).astype(int)
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    occ[iy[ok], ix[ok]] = True
    return distance_transform_edt(~occ) * res, lo, res


def _cloud_score(frame_xy: np.ndarray, centre: tuple[float, float], deg: float,
                 edt, origin, res: float, sigma: float) -> float:
    """Mean of exp(-(d/sigma)^2) over rotated frame points; out-of-grid counts as 0."""
    if edt is None or len(frame_xy) == 0:
        return 0.0
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    dx = frame_xy[:, 0] - centre[0]
    dy = frame_xy[:, 1] - centre[1]
    rx = centre[0] + c * dx - s * dy
    ry = centre[1] + s * dx + c * dy
    h, w = edt.shape
    ix = np.floor((rx - origin[0]) / res).astype(int)
    iy = np.floor((ry - origin[1]) / res).astype(int)
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    if ok.sum() < 20:
        return 0.0
    d = edt[iy[ok], ix[ok]]
    return float(np.mean(np.exp(-(d / sigma) ** 2)))


def _estimate_dyaw_cloud(frame_points: np.ndarray, map_points: np.ndarray,
                         acfg: AnchoringConfig,
                         centre: Optional[tuple[float, float]]) -> dict[str, Any]:
    """Yaw correction from point-cloud correlation, no wall lines involved."""
    frame = np.asarray(frame_points, dtype=float)
    if frame.ndim != 2 or len(frame) < 30:
        return {"applied_deg": 0.0, "accepted": False, "score": None,
                "reason": "frame_too_sparse", "mode": "cloud"}
    frame = frame[frame[:, 2] >= acfg.cloud_z_min]
    if len(frame) < 30:
        frame = np.asarray(frame_points, dtype=float)
    if len(frame) > acfg.cloud_max_points:
        idx = np.linspace(0, len(frame) - 1, acfg.cloud_max_points).astype(int)
        frame = frame[idx]
    xy = frame[:, :2]
    if centre is None:
        centre = (float(np.median(xy[:, 0])), float(np.median(xy[:, 1])))
    edt = _occupancy_edt(map_points, acfg.cloud_res_m)
    if edt is None:
        return {"applied_deg": 0.0, "accepted": True, "score": None,
                "reason": "bootstrap_empty_map", "mode": "cloud"}
    ed, origin, res = edt
    lim = acfg.max_correction_deg
    cands = np.arange(-lim, lim + 1e-9, acfg.cloud_step_deg)
    scores = np.array([_cloud_score(xy, centre, float(a), ed, origin, res,
                                    acfg.cloud_sigma_m) for a in cands])
    order = np.argsort(scores)[::-1]
    best_i = int(order[0])
    best_a = float(cands[best_i])
    best_s = float(scores[best_i])
    base_s = float(scores[int(np.argmin(np.abs(cands)))])  # the no-rotation score
    second = None
    for i in order[1:]:
        if abs(float(cands[i]) - best_a) >= acfg.min_ambiguous_sep_deg:
            second = (float(cands[i]), float(scores[i]))
            break
    reason = "accepted"
    if best_s < acfg.cloud_score_min:
        reason = "rejected_weak_score"
    elif best_s - base_s < acfg.cloud_improve_margin:
        # The rotation buys nothing over standing still: no evidence of misalignment.
        reason = "rejected_no_improvement"
    elif second is not None and best_s - second[1] < acfg.ambiguity_margin:
        reason = "rejected_ambiguous"
    accepted = reason == "accepted"
    return {"applied_deg": best_a if accepted else 0.0, "accepted": accepted,
            "score": round(best_s, 4), "mode": "cloud", "reason": reason,
            "best_deg": best_a, "base_score": round(base_s, 4),
            "second_deg": (second[0] if second else None),
            "second_score": (round(second[1], 4) if second else None),
            "candidates": int(len(cands)),
            "frame_points_scored": int(len(frame))}


def estimate_dyaw(frame_points: np.ndarray, map_points: np.ndarray,
                  cfg: Optional[P.PerceptionConfig] = None,
                  acfg: Optional[AnchoringConfig] = None,
                  centre: Optional[tuple[float, float]] = None) -> dict[str, Any]:
    """Best yaw correction (deg) to apply to the frame before merging into the map.

    `centre` is the robot's believed position: a yaw error rotates the scan about the
    sensor, so the pivot matters. Callers that know it should pass it.
    """
    cfg = cfg or P.PerceptionConfig()
    acfg = acfg or AnchoringConfig()
    if getattr(acfg, "method", "cloud") == "cloud":
        if map_points is None or len(map_points) < acfg.min_map_points:
            return {"applied_deg": 0.0, "accepted": True, "score": None,
                    "reason": "bootstrap_empty_map", "mode": "cloud"}
        return _estimate_dyaw_cloud(frame_points, map_points, acfg, centre)
    if map_points is None or len(map_points) < acfg.min_map_points:
        return {"applied_deg": 0.0, "accepted": True, "score": None,
                "reason": "bootstrap_empty_map"}
    hf = wall_direction_histogram(frame_points, cfg, acfg)
    hm = wall_direction_histogram(map_points, cfg, acfg)
    lim = acfg.max_correction_deg
    cands = np.arange(-lim, lim + 1e-9, acfg.step_deg)
    if hf is not None and hm is not None:
        scores = np.array([float(np.sum(np.sqrt(hm * _shift(hf, a))))
                           for a in cands])
        mode = "histogram"
        weak_thresh = acfg.min_score
    else:
        # Frame too sparse to yield stable wall lines: score the frame points directly
        # against the map's wall lines (still sensor-only: the map lines come from the
        # accumulated sensor map).  Peak still sharp at the correct yaw.
        lines = P.extract_wall_lines(map_points, cfg)
        if len(lines) < acfg.min_map_lines:
            return {"applied_deg": 0.0, "accepted": False, "score": None,
                    "reason": "no_wall_lines"}
        structural = frame_points[frame_points[:, 2] >= acfg.fallback_z_min]
        if len(structural) < 30:
            structural = frame_points
        centre = (float(structural[:, 0].mean()), float(structural[:, 1].mean()))
        scores = np.array([_line_support_score(structural, lines, centre,
                                               float(a), acfg.fallback_perp_m)
                           for a in cands])
        mode = "point_to_map_lines"
        weak_thresh = acfg.fallback_min_score
    order = np.argsort(scores)[::-1]
    best_i = int(order[0])
    best_a = float(cands[best_i])
    best_s = float(scores[best_i])
    # second peak far enough from the best one -> ambiguity check
    second = None
    for i in order[1:]:
        if abs(float(cands[i]) - best_a) >= acfg.min_ambiguous_sep_deg:
            second = (float(cands[i]), float(scores[i]))
            break
    reason = "accepted"
    if best_s < weak_thresh:
        reason = "rejected_weak_score"
    elif second is not None and best_s - second[1] < acfg.ambiguity_margin:
        reason = "rejected_ambiguous"
    elif abs(best_a) > lim + 1e-9:
        reason = "rejected_over_limit"
    accepted = reason == "accepted"
    return {"applied_deg": best_a if accepted else 0.0,
            "accepted": accepted, "score": round(best_s, 4), "mode": mode,
            "reason": reason, "best_deg": best_a,
            "second_deg": (second[0] if second else None),
            "second_score": (round(second[1], 4) if second else None),
            "candidates": int(len(cands))}


def _rot_about(points: np.ndarray, angle: float,
               centre: tuple[float, float]) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    dx = points[:, 0] - centre[0]
    dy = points[:, 1] - centre[1]
    out = points.copy()
    out[:, 0] = centre[0] + c * dx - s * dy
    out[:, 1] = centre[1] + s * dx + c * dy
    return out


def build_anchored_map(frames: list[tuple[np.ndarray, tuple[float, float]]],
                       cfg: Optional[P.PerceptionConfig] = None,
                       acfg: Optional[AnchoringConfig] = None,
                       reject_outliers: bool = True,
                       audit_eps_deg: Optional[list[float]] = None,
                       travel_m: Optional[list[float]] = None
                       ) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Insert frames one by one with the map->pose yaw correction; return map + log.

    `frames` = [(points_world_for_this_frame, (robot_x, robot_y)), ...] in insertion
    order.  The correction rotates the frame about the robot position, which is exactly
    a yaw correction of the believed pose.  `reject_outliers=False` keeps weak/ambiguous
    estimates (ablation); corrections are still capped at max_correction_deg.
    """
    cfg = cfg or P.PerceptionConfig()
    acfg = acfg or AnchoringConfig()
    map_pts = np.zeros((0, 3))
    log: list[dict[str, Any]] = []
    cumulative = 0.0
    for k, (frame, centre) in enumerate(frames):
        est = estimate_dyaw(frame, map_pts, cfg, acfg, centre=centre)
        applied = float(est["applied_deg"])
        if not est["accepted"] and reject_outliers:
            applied = 0.0
        if abs(applied) > acfg.max_correction_deg:
            applied = math.copysign(acfg.max_correction_deg, applied)
            est["reason"] = "capped"
        corrected = (frame if abs(applied) < 1e-9
                     else _rot_about(frame, math.radians(applied), centre))
        cumulative += applied
        row = {
            "frame": k,
            "robot_xy": [round(float(centre[0]), 2), round(float(centre[1]), 2)],
            "travel_m": (round(float(travel_m[k]), 2) if travel_m else None),
            "n_frame_points": int(len(frame)),
            "applied_dyaw_deg": round(applied, 3),
            "cumulative_dyaw_deg": round(cumulative, 3),
            "accepted": bool(est["accepted"] and (reject_outliers or True)),
            "rejected": bool(not est["accepted"] and reject_outliers),
            "score": est["score"], "reason": est["reason"],
            "mode": est.get("mode"),
            "best_deg": est.get("best_deg"),
            "second_deg": est.get("second_deg"),
            "audit_true_eps_deg": (round(float(audit_eps_deg[k]), 3)
                                   if audit_eps_deg is not None else None),
            "map_points_after": int(len(map_pts) + len(corrected)),
        }
        map_pts = (corrected if len(map_pts) == 0
                   else np.vstack([map_pts, corrected]))
        # keep the working map voxel-deduped so histograms reflect the actual map
        map_pts = P.dedupe_voxels(map_pts, P.VOXEL_M)
        row["map_points_after"] = int(len(map_pts))
        log.append(row)
    return map_pts, log


# ---------------------------------------------------------------------------
# live table for the closed loop
# ---------------------------------------------------------------------------

@dataclass
class AnchoredMap:
    """Online anchored map: add_frame(body_points, odom_pose) keeps a single map."""

    cfg: P.PerceptionConfig = field(default_factory=P.PerceptionConfig)
    acfg: AnchoringConfig = field(default_factory=AnchoringConfig)
    reject_outliers: bool = True
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    frames: int = 0
    rejected: int = 0
    corrections: list[dict[str, Any]] = field(default_factory=list)

    def add_frame(self, body: np.ndarray, pose: P.Pose) -> dict[str, Any]:
        frame = P.body_to_world(body, pose)
        est = estimate_dyaw(frame, self.points, self.cfg, self.acfg,
                            centre=(pose.x, pose.y))
        applied = float(est["applied_deg"])
        if est["accepted"]:
            corrected = (frame if abs(applied) < 1e-9
                         else _rot_about(frame, math.radians(applied),
                                         (pose.x, pose.y)))
        else:
            corrected = frame
            if self.reject_outliers:
                self.rejected += 1
        if len(self.points) == 0:
            self.points = corrected
        else:
            self.points = P.dedupe_voxels(
                np.vstack([self.points, corrected]), P.VOXEL_M)
        self.frames += 1
        row = {"frame": self.frames, "applied_dyaw_deg": round(applied, 3),
               "accepted": bool(est["accepted"]), "reason": est["reason"],
               "score": est["score"], "map_points": int(len(self.points))}
        self.corrections.append(row)
        return row
