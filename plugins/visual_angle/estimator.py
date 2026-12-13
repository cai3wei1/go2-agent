"""estimator.py -- image -> structural lines -> two wall-family vanishing points -> D17 angle.

Stage-3 deliverable.  Pipeline (all parameters centralised in :class:`EstimatorConfig`):

  1. decode JPEG bytes / numpy image, convert to gray, resize to <= ``max_side`` px;
  2. LSD segments (sub-pixel, deterministic);
  3. structural filter: keep segments longer than ``min_len_ratio * diagonal``;
  4. vanishing-point candidates from all segment-pair intersections, each scored by
     the total length of segments whose infinite line passes within ``vp_tol``;
  5. RANSAC-style search over *pairs* of candidates for the two orthogonal horizontal
     wall families.  A pair is valid when
        - the two VPs are on one row (roll ~ 0),
        - they are consistent with a positive focal length via the IAC
          ``(v1-c).(v2-c) = -f^2`` (mode B), or with the *known* focal length
          (mode A, D25 bench),
        - both VPs have enough line support and mostly disjoint support;
     the pair with the largest union support wins;
  6. weighted least-squares refinement of both VPs (free 2-D for mode B, constrained
     to the known horizon row for mode A), covariance from the normal equations;
  7. :mod:`geometry` turns the refined VPs into the D17 three-field result
     ``psi_deg / psi_ambiguous / facing`` and propagates sigma(psi);
  8. quality gates: too few lines, weak family support, roll mismatch, f out of
     range -> structured unavailable with a stable reason code.

No truth is used anywhere in this file.  What it can and cannot claim is documented
in DESIGN.md and METRICS.md: on the 20 gallery photos there is no ground-truth yaw
and the focal length is self-calibrated (mode B); absolute accuracy is measured in
stage 4 with the ReplicaCAD bench (D25), not here.
"""
from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import geometry as g  # noqa: E402


# --------------------------------------------------------------------------
# configuration -- every knob in one place, no magic numbers in the code below
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class EstimatorConfig:
    """All tunables of the detector / VP solver.

    Ratios are relative to the processed image (long side <= max_side px) so the
    same numbers work for 600-px and 1706-px photographs.
    """

    # ---- preprocessing ----
    max_side: int = 1200
    blur_ksize: int = 0              # 0 = no blur (LSD is already robust to JPEG)

    # ---- line extraction (LSD, optionally unioned with Canny+HoughLinesP) ----
    lsd_refine: int = cv2.LSD_REFINE_STD   # 1 = standard LSD refinement
    # Flat synthetic interiors (ReplicaCAD) are texture-poor: LSD alone finds a
    # median of 11 structural lines per 640x360 frame there.  The reference
    # implementation's Canny+HoughLinesP pipeline finds additional wall/floor/ceiling
    # junctions, so both detectors are unioned and near-duplicate segments removed.
    use_hough: bool = True          # union Canny+HoughLinesP ...
    use_hough_below_structural: int = 12   # ... only when LSD alone gives fewer
    # ReplicaCAD renders are dark and flat (mean ~84/255); CLAHE on the *detection
    # copy* only lifts local contrast for LSD/Canny without touching the colours.
    use_clahe: bool = True
    clahe_clip: float = 2.0
    clahe_tile: int = 8
    canny_low: int = 30
    canny_high: int = 90
    hough_threshold: int = 30
    hough_min_len_ratio: float = 0.020
    hough_max_gap_ratio: float = 0.010
    dedupe_merge_angle_deg: float = 0.6
    dedupe_merge_dist_px: float = 2.5
    min_len_ratio: float = 0.028     # structural segment >= ratio * diagonal
    metric_len_levels: tuple = (0.05, 0.08, 0.12)   # for reporting only

    # ---- VP candidate generation ----
    pair_angle_min_deg: float = 2.0  # line pairs closer than this = parallel
    vp_tol_ratio: float = 0.004      # inlier distance = ratio * diagonal (px)
    vp_cand_range: float = 4.0       # candidate |u-cx| < range*W, |v-cy| < range*H
    max_lines_for_vp: int = 90       # longest segments used in the combinatorial search
    dedupe_ratio: float = 0.03       # candidates closer than this*diag are one VP
    max_candidates: int = 60
    min_cand_support_ratio: float = 0.06   # candidate support >= ratio*diag
    min_cand_inliers: int = 2

    # ---- two-family pair search ----
    row_match_ratio: float = 0.04    # mode B: |v1y-v2y| <= ratio*H (roll ~ 0)
    row_tol_ratio: float = 0.03      # mode A: |v_y - horizon_row| <= ratio*H
    f_over_w_min: float = 0.25       # mode B plausible range for the self-calibrated f
    f_over_w_max: float = 1.50
    max_abs_pitch_deg: float = 35.0  # mode B: |pitch| larger than this is treated as
                                     # a wrong-family selection (photos are near level)
    f_known_tol_ratio: float = 0.25  # mode A: implied f must be within this of f_known
    max_support_overlap: float = 0.25

    # ---- refinement ----
    refine_iters: int = 3

    # ---- reference-family selection (which wall the reported psi refers to) ----
    # "most_head_on": the wall the dog is most nearly facing (smallest |psi|);
    # "most_central": the family whose inlier lines sit closest to the image centre
    #                 (the wall actually in front of the camera);
    # "first": whichever family the solver returned first (deterministic, no claim).
    # stage 4 picks the better one against the ReplicaCAD ground truth and records
    # the comparison; the default is set to the winner.
    # default chosen from the stage-4 ReplicaCAD comparison (see DESIGN 12/bench_synth):
    # "most_head_on" is the stable one on the real-photo perturbation test; the
    # "most_central" variant is evaluated in bench_synth against the synthetic GT.
    reference_rule: str = "most_head_on"

    # ---- quality gates ----
    min_structural_lines: int = 6
    # D24: mode A may report a single-family result, flagged psi_ambiguous=True
    # (the facing/away 180-deg ambiguity is then explicitly marked).  Mode B can
    # never use this: it needs two families for the focal self-calibration.
    allow_single_family: bool = True
    min_family_inliers: int = 2   # stage 4: 640x360 synthetic frames are line-poor
    min_family_len_ratio: float = 0.10     # family inlier total length / diag
    strict_coverage: float = 0.25
    strict_sigma_psi_deg: float = 2.0
    strict_sigma_f_over_f: float = 0.15

    # ---- RANSAC over candidate pairs ----
    ransac_iters: int = 600          # sampled pairs when the pair space is large
    # The default candidate count (60) gives 1770 pairs; enumerating them costs
    # ~15 ms and is never worse than sampling, so exhaustive is the default
    # quality guarantee.  Raise max_candidates above ~63 (or lower this limit)
    # to exercise the RANSAC path.
    ransac_pair_limit: int = 2000    # <= this many pairs -> exhaustive
    # ---- determinism ----
    ransac_seed: int = 20260101


DEFAULT_CONFIG = EstimatorConfig()


# --------------------------------------------------------------------------
# result
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class WallAngleResult:
    """What the agent gets: a D24 three-field angle plus its evidence."""

    available: bool
    reason: str                        # "ok" or a stable reason code
    mode: str                          # "A_focal_known" | "B_self_calibrated"
    # D24 ------------------------------------------------------------------
    psi_deg: Optional[float]           # folded, (−90, +90]
    psi_ambiguous: bool
    facing: Optional[str]              # "wall" | "away" | None
    usable_for_turning: bool           # psi_ambiguous==False and facing known
    # quality --------------------------------------------------------------
    confidence: float
    strict_usable: bool
    sigma_psi_deg: Optional[float]
    sigma_f_over_f: Optional[float]
    consistency_deg: Optional[float]   # | |fold180(psi1-psi2)| - 90 |
    # geometry -------------------------------------------------------------
    f_px: Optional[float]
    f_over_w: Optional[float]
    pitch_deg: Optional[float]
    principal_point: tuple[float, float]
    vps: tuple[Optional[tuple[float, float]], ...]
    n_families: int
    # line evidence --------------------------------------------------------
    n_lines_total: int
    n_lines_structural: int
    n_inliers: tuple[int, ...]
    family_len_ratio: tuple[float, ...]
    coverage: float
    # bookkeeping ----------------------------------------------------------
    solver_degraded: bool = False      # D27: True when the RANSAC fallback path ran
    latency_ms: float = 0.0
    debug: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# input handling
# --------------------------------------------------------------------------
def decode_image(image) -> tuple[Optional[np.ndarray], Optional[str]]:
    """Accept bytes (JPEG/PNG), a file path, or a BGR/RGB/gray numpy image.

    Returns (bgr, error).  The estimator itself only ever needs grayscale, but the
    BGR form is kept for overlays/debug.
    """
    if image is None:
        return None, "image is None"
    if isinstance(image, (bytes, bytearray)):
        arr = np.frombuffer(image, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None, "JPEG/PNG decode failed"
        return img, None
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if img is None:
            return None, "file could not be read"
        return img, None
    arr = np.asarray(image)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR), None
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr, None
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR), None
    return None, "unsupported image array shape %r" % (arr.shape,)


# --------------------------------------------------------------------------
# line extraction
# --------------------------------------------------------------------------
def _lsd_segments(gray: np.ndarray, cfg: EstimatorConfig) -> np.ndarray:
    lsd = cv2.createLineSegmentDetector(cfg.lsd_refine)
    found = lsd.detect(gray)[0]
    if found is None:
        return np.zeros((0, 5), dtype=float)
    # cv2 versions disagree on the array shape: (N,1,4) in older builds, (N,4) in
    # newer ones. Normalising here keeps the caller identical on both.
    found = np.asarray(found, dtype=float).reshape(-1, 4)
    out = np.empty((len(found), 5), dtype=float)
    for i, (x1, y1, x2, y2) in enumerate(found):
        out[i] = (x1, y1, x2, y2, math.hypot(x2 - x1, y2 - y1))
    return out


def _hough_segments(gray: np.ndarray, cfg: EstimatorConfig,
                    diag: float) -> np.ndarray:
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), cfg.canny_low,
                      cfg.canny_high, apertureSize=3)
    min_len = max(12, int(cfg.hough_min_len_ratio * diag))
    max_gap = max(4, int(cfg.hough_max_gap_ratio * diag))
    raw = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=cfg.hough_threshold,
                          minLineLength=min_len, maxLineGap=max_gap)
    if raw is None:
        return np.zeros((0, 5), dtype=float)
    raw = np.asarray(raw, dtype=float).reshape(-1, 4)
    out = np.empty((len(raw), 5), dtype=float)
    for i, (x1, y1, x2, y2) in enumerate(raw):
        out[i] = (x1, y1, x2, y2, math.hypot(x2 - x1, y2 - y1))
    return out


def _dedupe_segments(segs: np.ndarray, cfg: EstimatorConfig) -> np.ndarray:
    """Drop near-duplicate segments (same infinite line, similar span)."""
    if len(segs) < 2:
        return segs
    A, L = line_forms(segs)
    order = np.argsort(-L)
    ang_tol = math.radians(cfg.dedupe_merge_angle_deg)
    kept = []
    for k in order:
        th = math.atan2(A[k, 1], A[k, 0]) % math.pi
        rh = A[k, 0] * segs[k, 0] + A[k, 1] * segs[k, 1]
        dup = False
        for j in kept:
            tj = math.atan2(A[j, 1], A[j, 0]) % math.pi
            dth = abs(th - tj) % math.pi
            dth = min(dth, math.pi - dth)
            if dth > ang_tol:
                continue
            rj = A[j, 0] * segs[j, 0] + A[j, 1] * segs[j, 1]
            if abs(rh - rj) <= cfg.dedupe_merge_dist_px:
                dup = True
                break
        if not dup:
            kept.append(int(k))
    return segs[kept]


def detect_segments(gray: np.ndarray, cfg: EstimatorConfig,
                    with_hough: bool = False) -> np.ndarray:
    """Line segments as rows (x1, y1, x2, y2, length), deterministic.

    LSD always; optionally unioned with Canny+HoughLinesP (the reference
    implementation's detector) and deduplicated so the two detectors do not
    double-count the same wall edge.  The caller enables the union only when LSD
    alone is starved (``use_hough_below_structural``), which keeps the gallery-photo
    path unchanged and fast while rescuing flat 640x360 synthetic frames.
    """
    diag = math.hypot(gray.shape[1], gray.shape[0])
    lsd = _lsd_segments(gray, cfg)
    if cfg.use_hough and with_hough:
        hough = _hough_segments(gray, cfg, diag)
        segs = np.vstack([lsd, hough]) if len(hough) else lsd
        return _dedupe_segments(segs, cfg)
    return lsd


def line_forms(segs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normal form a*x+b*y+c=0 (unit normal, theta in [0,pi)) and lengths."""
    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]
    L = np.maximum(np.hypot(dx, dy), 1e-9)
    nx, ny = dy / L, -dx / L
    theta = np.arctan2(ny, nx)
    rho = segs[:, 0] * nx + segs[:, 1] * ny
    neg = theta < 0
    theta = np.where(neg, theta + math.pi, theta)
    rho = np.where(neg, -rho, rho)
    ge = theta >= math.pi
    theta = np.where(ge, theta - math.pi, theta)
    rho = np.where(ge, -rho, rho)
    return np.stack([np.cos(theta), np.sin(theta), -rho], axis=1), L


# --------------------------------------------------------------------------
# VP candidates and pair search
# --------------------------------------------------------------------------
def candidate_vps(a, b, c, L, cx, cy, tol_px, W, H, cfg) -> tuple:
    det = a[:, None] * b[None, :] - a[None, :] * b[:, None]
    ok = np.abs(det) > math.sin(math.radians(cfg.pair_angle_min_deg))
    ii, jj = np.nonzero(np.triu(ok, 1))
    if len(ii) == 0:
        return (np.zeros((0, 2)), np.zeros(0), np.zeros(0, dtype=int),
                np.zeros((0, len(L)), dtype=bool))
    dij = det[ii, jj]
    u = (b[ii] * c[jj] - b[jj] * c[ii]) / dij
    v = (a[jj] * c[ii] - a[ii] * c[jj]) / dij
    keep = (np.isfinite(u) & np.isfinite(v)
            & (np.abs(u - cx) < cfg.vp_cand_range * W)
            & (np.abs(v - cy) < cfg.vp_cand_range * H))
    u, v = u[keep], v[keep]
    if len(u) == 0:
        return (np.zeros((0, 2)), np.zeros(0), np.zeros(0, dtype=int),
                np.zeros((0, len(L)), dtype=bool))
    vps = np.stack([u, v], axis=1)
    resid = np.abs(a[None, :] * u[:, None] + b[None, :] * v[:, None] + c[None, :])
    mask = resid <= tol_px
    return vps, mask @ L, mask.sum(axis=1), mask


def dedupe_candidates(vps, support, n_inl, mask, min_support, min_inl, diag,
                      cfg) -> tuple:
    order = np.argsort(-support)
    kept, kept_masks = [], []
    for k in order:
        if support[k] < min_support or n_inl[k] < min_inl:
            continue
        if any(np.hypot(vps[k, 0] - vps[j, 0], vps[k, 1] - vps[j, 1])
               < cfg.dedupe_ratio * diag for j in kept):
            continue
        kept.append(int(k))
        kept_masks.append(mask[k])
        if len(kept) >= cfg.max_candidates:
            break
    if not kept:
        n_lines = int(mask.shape[1]) if getattr(mask, "size", 0) else 0
        return (np.zeros((0, 2)), np.zeros(0), np.zeros(0, dtype=int),
                np.zeros((0, n_lines), dtype=bool))
    return vps[kept], support[kept], n_inl[kept], np.array(kept_masks)


def _score_pair(i, j, cands, mask, L, cx, cy, W, H, row_tol, f_known, cfg):
    """One hypothesis: returns a record if the pair passes every constraint."""
    v1, v2 = cands[i], cands[j]
    if abs(v1[1] - v2[1]) > row_tol:
        return None
    f2 = -((v1[0] - cx) * (v2[0] - cx) + (v1[1] - cy) * (v2[1] - cy))
    if f2 <= 0:
        return None
    f_impl = math.sqrt(f2)
    if f_known is not None:
        if abs(f_impl / f_known - 1.0) > cfg.f_known_tol_ratio:
            return None
    else:
        if not (cfg.f_over_w_min * W <= f_impl <= cfg.f_over_w_max * W):
            return None
    m1, m2 = mask[i], mask[j]
    sup1, sup2 = float(L[m1].sum()), float(L[m2].sum())
    if min(sup1, sup2) <= 0.0:
        return None
    inter = float(L[m1 & m2].sum())
    if inter > cfg.max_support_overlap * min(sup1, sup2):
        return None
    union = float(L[m1 | m2].sum())
    return {"i": int(i), "j": int(j), "f": f_impl, "score": union,
            "sup1": sup1, "sup2": sup2, "union": union}


def search_two_families(cands, mask, L, cx, cy, W, H, diag, f_known, cfg) -> dict:
    """RANSAC + local-exhaustive search over pairs of candidate VPs.

    Stage 1 -- candidate voting: every candidate VP already carries the total length
    of the segments that vote for it (the "support").

    Stage 2 -- RANSAC: when the pair space is small it is enumerated exhaustively
    (quality guarantee for the default configuration); above
    ``cfg.ransac_pair_limit`` pairs, a fixed-seed RANSAC sample of
    ``cfg.ransac_iters`` pairs is scored, the candidates participating in the best
    hypotheses are shortlisted, and that shortlist is then searched exhaustively
    (RANSAC finds the basin, exhaustive search inside it removes sampling luck).

    Stage 3 -- the winner is refined by :func:`refine_vp_2d` / :func:`refine_vp_row`
    (weighted least squares, covariance from the normal equations).

    Deterministic for a given seed and input.
    """
    row_tol = max(8.0, cfg.row_match_ratio * H)
    n = len(cands)
    n_pairs_total = n * (n - 1) // 2
    all_pairs = []
    if n_pairs_total <= cfg.ransac_pair_limit:
        solver = "exhaustive"
        pairs = list(itertools.combinations(range(n), 2))
        evaluated = 0
        for i, j in pairs:
            evaluated += 1
            rec = _score_pair(i, j, cands, mask, L, cx, cy, W, H, row_tol,
                              f_known, cfg)
            if rec is not None:
                all_pairs.append(rec)
    else:
        solver = "ransac+local_exhaustive"
        rng = np.random.RandomState(cfg.ransac_seed)
        seen = set()
        sampled = []
        n_take = min(cfg.ransac_iters, n_pairs_total)
        guard = 0
        while len(sampled) < n_take:
            guard += 1
            if guard > 50 * n_take + 1000:      # never spin forever on tiny n
                break
            i = int(rng.randint(0, n))          # high bound exclusive -> [0, n)
            j = int(rng.randint(0, n))
            if i == j:
                continue
            a_, b_ = (i, j) if i < j else (j, i)
            if (a_, b_) in seen:
                continue
            seen.add((a_, b_))
            sampled.append((a_, b_))
        sampled_recs = []
        for i, j in sampled:
            rec = _score_pair(i, j, cands, mask, L, cx, cy, W, H, row_tol,
                              f_known, cfg)
            if rec is not None:
                sampled_recs.append(rec)
        if not sampled_recs:
            return {"ok": False, "reason": "no_orthogonal_pair", "n_pairs": 0,
                    "solver": solver, "n_pairs_total": n_pairs_total,
                    "n_pairs_evaluated": len(sampled)}
        best_score = max(r["score"] for r in sampled_recs)
        # shortlist: candidates taking part in the best ~10 plausible hypotheses
        top = sorted(sampled_recs, key=lambda r: -r["score"])[:10]
        short = sorted({r["i"] for r in top} | {r["j"] for r in top})
        sub_pairs = list(itertools.combinations(short, 2))
        evaluated = len(sampled) + len(sub_pairs)
        all_pairs = []
        for i, j in sub_pairs:
            rec = _score_pair(i, j, cands, mask, L, cx, cy, W, H, row_tol,
                              f_known, cfg)
            if rec is not None:
                all_pairs.append(rec)
        if not all_pairs:          # very defensive: keep the RANSAC winner
            all_pairs = sampled_recs
        solver += " (%d sampled + %d local pairs, best RANSAC score %.0f)"
        solver = solver % (len(sampled), len(sub_pairs), best_score)

    if not all_pairs:
        return {"ok": False, "reason": "no_orthogonal_pair", "n_pairs": 0,
                "solver": solver, "n_pairs_total": n_pairs_total,
                "n_pairs_evaluated": evaluated}
    all_pairs.sort(key=lambda r: -r["score"])
    best = all_pairs[0]
    second = None
    for rec in all_pairs:
        if rec is best:
            continue
        if rec["i"] in (best["i"], best["j"]) or rec["j"] in (best["i"], best["j"]):
            continue
        second = rec
        break
    return {"ok": True, "best": best, "second": second, "n_pairs": len(all_pairs),
            "solver": solver, "n_pairs_total": n_pairs_total,
            "n_pairs_evaluated": evaluated}


# --------------------------------------------------------------------------
# VP refinement
# --------------------------------------------------------------------------
def refine_vp_2d(a, b, c, L, inl_mask, vp0, iters, tol_px):
    vp = np.array(vp0, dtype=float)
    r = None
    for _ in range(iters):
        r = np.abs(a * vp[0] + b * vp[1] + c)
        sel = (r <= tol_px) & inl_mask
        if sel.sum() < 2:
            return None
        w = L[sel]
        M = np.stack([a[sel], b[sel]], axis=1) * np.sqrt(w)[:, None]
        rhs = (-c[sel]) * np.sqrt(w)
        sol, *_ = np.linalg.lstsq(M, rhs, rcond=None)
        vp = np.array(sol, dtype=float)
        if not np.all(np.isfinite(vp)):
            return None
    r = np.abs(a * vp[0] + b * vp[1] + c)
    sel = (r <= tol_px) & inl_mask
    if sel.sum() < 2:
        return None
    w = L[sel]
    sigma_px = math.sqrt(float(np.sum(w * r[sel] ** 2) / max(1e-9, np.sum(w))))
    M = np.stack([a[sel], b[sel]], axis=1)
    try:
        cov = sigma_px ** 2 * np.linalg.inv((M * w[:, None]).T @ M)
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.nan)
    return vp, sel, sigma_px, cov


def refine_vp_row(a, b, c, L, inl_mask, u0, row, iters, tol_px):
    """1-D weighted LS with the VP row fixed (mode A: horizon row known)."""
    u = float(u0)
    for _ in range(iters):
        r = np.abs(a * u + b * row + c)
        sel = (r <= tol_px) & inl_mask
        if sel.sum() < 2:
            return None
        w = L[sel]
        den = float(np.sum(w * a[sel] ** 2))
        if den < 1e-12:
            return None
        u = -float(np.sum(w * a[sel] * (b[sel] * row + c[sel]))) / den
    r = np.abs(a * u + b * row + c)
    sel = (r <= tol_px) & inl_mask
    if sel.sum() < 2:
        return None
    w = L[sel]
    sigma_px = math.sqrt(float(np.sum(w * r[sel] ** 2) / max(1e-9, np.sum(w))))
    den = float(np.sum(w * a[sel] ** 2))
    sigma_u = sigma_px / math.sqrt(den) if den > 1e-12 else float("nan")
    return u, sel, sigma_px, sigma_u


# --------------------------------------------------------------------------
# confidence (heuristic, uncalibrated -- see DESIGN.md)
# --------------------------------------------------------------------------
def _single_family_result(a, b, c, L, vp_u, row, sel, spx, su, f_known, pitch_deg,
                          delta, mode_in, cx, cy, W, H, n_total, n_struct, diag,
                          sigma_psi_deg, cfg, t0, debug):
    """Mode A / D24 single-family path: psi_ambiguous=True, facing=None."""
    len_fam = float(L[sel].sum())
    total_len = float(L.sum())
    coverage = len_fam / max(1e-9, total_len)
    n_inl = int(sel.sum())
    est = g.psi_from_vp(vp_u, f_known, pitch_deg, g.POSTURE_STANDING,
                        principal_x=cx, sigma_u_px=(su if math.isfinite(su) else None))
    if not est.available:
        return _unavailable(est.reason, est.detail, mode_in, t0, W=W, H=H,
                            debug=debug)
    conf = _confidence(n_inl, coverage, est.sigma_psi_deg)
    dbg = dict(debug)
    dbg.update({"f_hat_px": f_known, "delta_row_px": delta,
                "single_family": True, "confidence": conf})
    return WallAngleResult(
        available=True, reason=g.OK, mode="A_focal_known",
        psi_deg=est.psi_deg, psi_ambiguous=True, facing=None,
        usable_for_turning=False,
        confidence=conf, strict_usable=False,
        sigma_psi_deg=est.sigma_psi_deg, sigma_f_over_f=None,
        consistency_deg=None,
        f_px=round(f_known, 3), f_over_w=round(f_known / W, 4),
        pitch_deg=(round(pitch_deg, 4) if pitch_deg is not None else None),
        principal_point=(cx, cy), vps=((float(vp_u), float(row)),), n_families=1,
        n_lines_total=n_total, n_lines_structural=n_struct,
        n_inliers=(n_inl,), family_len_ratio=(len_fam / diag,),
        coverage=round(coverage, 4), solver_degraded=False,
        latency_ms=round(1000 * (time.perf_counter() - t0), 2),
        debug=dbg)


def _family_centrality(use, L, mask, cx):
    """Weighted mean |mid_u - cx| of a family's inlier lines (smaller = more central)."""
    mids = 0.5 * (use[:, 0] + use[:, 2])
    w = L[mask]
    if float(w.sum()) <= 0:
        return float("inf")
    return float(np.sum(w * np.abs(mids[mask] - cx)) / w.sum())


def _choose_reference(rule, fams, use, L, mask, cx):
    """Return (reference index, name) per EstimatorConfig.reference_rule."""
    if len(fams) < 2:
        return 0, "single"
    rule = (rule or "most_central").lower()
    if rule == "most_head_on":
        return int(np.argmin([abs(e.psi_deg) for e in fams])), rule
    if rule == "first":
        return 0, rule
    cent = [_family_centrality(use, L, mask[k], cx) for k in range(len(fams))]
    return int(np.argmin(cent)), "most_central"


def _prior_match(psi_deg: float, wall_directions) -> tuple[bool, float]:
    """D18 sanity check: does this single-family psi agree with the lidar prior?"""
    n_rel = g.fold180_deg(-float(psi_deg))
    dist = min(abs(g.fold180_deg(n_rel - float(d))) for d in wall_directions)
    return (dist <= 10.0), float(dist)


def _confidence(n_inl_min: int, coverage: float, sigma_psi_deg: Optional[float]) -> float:
    c_lines = min(1.0, n_inl_min / 6.0)
    c_cov = min(1.0, coverage / 0.40)
    if sigma_psi_deg is None or not math.isfinite(sigma_psi_deg):
        c_sig = 0.0
    else:
        c_sig = 1.0 / (1.0 + (sigma_psi_deg / 2.0) ** 2)
    return float((max(0.0, c_lines) ** 0.4) * (max(0.0, c_cov) ** 0.3)
                 * (max(0.0, c_sig) ** 0.3))


# --------------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------------
def estimate_wall_angle(image, *, mode: str = "auto",
                        f_px: Optional[float] = None,
                        pitch_deg: Optional[float] = None,
                        imu_rpy_rad=None,
                        posture: str = "standing",
                        roll_deg: Optional[float] = None,
                        principal_point: Optional[tuple[float, float]] = None,
                        config: Optional[EstimatorConfig] = None,
                        wall_directions: Optional[Sequence[float]] = None,
                        return_debug: bool = False) -> WallAngleResult:
    """Full pipeline: image -> structural lines -> two wall families -> D17 angle.

    Parameters
    ----------
    image : bytes | str | np.ndarray
        JPEG/PNG bytes, a file path, or a BGR/gray numpy image (e.g. from
        ``RobotTools.frame_rgb()`` -- note that one is RGB; convert or pass gray).
    mode : "auto" | "A" | "B"
        "A" = focal length known (Go2: 95.33° / 1280 px -> 583.070 px; ReplicaCAD
        bench, D25).  "B" = self-calibrate f from the two orthogonal VPs (gallery
        photos).  "auto" = A if f_px given else B.
    f_px : known focal length in pixels (mode A).
    pitch_deg : camera pitch in degrees.  If None but ``imu_rpy_rad`` is given, the
        pitch is taken from rpy[1] (D21).  If both are None, mode A falls back to
        0° with ``pitch_assumed_zero``; mode B *estimates* pitch from the two VP rows.
    imu_rpy_rad : robot IMU rpy (radians, Unitree convention) for D21 pitch.
    posture : "standing" only; other postures -> unavailable ``posture_not_standing``.
    roll_deg : camera roll in degrees; None -> 0 (the solver's row check is the
        roll guard).  D21/N/A for photos; real robot can pass IMU roll.
    principal_point : (cx, cy); default image centre.
    """
    t0 = time.perf_counter()
    cfg = config or DEFAULT_CONFIG
    mode_in = (mode or "auto").lower()
    if mode_in == "auto":
        mode_in = "a" if f_px is not None else "b"
    if mode_in not in ("a", "b"):
        mode_in = "b"

    bgr, err = decode_image(image)
    if bgr is None:
        return _unavailable("image_decode_failed", err or "", mode_in, t0)
    H0, W0 = bgr.shape[:2]
    scale = min(1.0, cfg.max_side / float(max(H0, W0)))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (max(2, int(round(W0 * scale))),
                               max(2, int(round(H0 * scale)))),
                         interpolation=cv2.INTER_AREA)
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if cfg.blur_ksize and cfg.blur_ksize >= 3:
        gray = cv2.GaussianBlur(gray, (cfg.blur_ksize, cfg.blur_ksize), 0)
    cx, cy = (principal_point if principal_point is not None
              else (W / 2.0, H / 2.0))
    diag = math.hypot(W, H)
    tol_px = max(2.5, cfg.vp_tol_ratio * diag)

    # D21 gates before any image work that could be misread as an answer
    if posture != g.POSTURE_STANDING:
        return _unavailable(g.POSTURE_NOT_STANDING,
                            "姿态 %r 不是 standing（D21）" % (posture,),
                            mode_in, t0, W=W, H=H)
    # pitch: explicit > IMU rpy > (mode B: estimated) > 0 fallback
    pitch_assumed_zero = False
    pitch_src = "explicit"
    pitch_used = None
    if pitch_deg is not None:
        pitch_used = float(pitch_deg)
    elif imu_rpy_rad is not None:
        p, ok, _note = g.pitch_deg_from_imu_rpy_rad(imu_rpy_rad)
        if ok:
            pitch_used = p
            pitch_src = "imu_rpy"
        else:
            pitch_used = 0.0
            pitch_assumed_zero = True
            pitch_src = "fallback_zero"
    else:
        pitch_src = "estimated_from_vps" if mode_in == "b" else "fallback_zero"
        if mode_in == "a":
            pitch_used = 0.0
            pitch_assumed_zero = True

    # ---- lines ----
    gray_det = gray
    if cfg.use_clahe:
        try:
            clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip,
                                    tileGridSize=(cfg.clahe_tile, cfg.clahe_tile))
            gray_det = clahe.apply(gray)
        except Exception:  # noqa: BLE001 -- CLAHE is an enhancement, never fatal
            gray_det = gray
    min_len = max(20.0, cfg.min_len_ratio * diag)
    segs_all = detect_segments(gray_det, cfg, with_hough=False)
    structural = segs_all[segs_all[:, 4] >= min_len] if len(segs_all) else segs_all
    hough_used = False
    if (cfg.use_hough and len(structural) < cfg.use_hough_below_structural):
        segs_all = detect_segments(gray_det, cfg, with_hough=True)
        structural = segs_all[segs_all[:, 4] >= min_len] if len(segs_all) else segs_all
        hough_used = True
    n_total = int(len(segs_all))
    n_struct = int(len(structural))
    metric_levels = {("%.2f" % r): int((segs_all[:, 4] >= r * diag).sum())
                     for r in cfg.metric_len_levels} if n_total else {}
    debug: dict[str, Any] = {
        "config": cfg, "image_size": (W, H), "scale": scale,
        "hough_union_used": hough_used,
        "clahe_used": bool(cfg.use_clahe),
        "n_lines_total": n_total, "n_lines_structural": n_struct,
        "n_lines_ge": metric_levels, "tol_px": tol_px, "min_len_px": min_len,
        "pitch_source": pitch_src, "pitch_assumed_zero": pitch_assumed_zero,
    }
    if n_struct < cfg.min_structural_lines:
        return _unavailable("too_few_lines",
                            "结构线 %d < %d" % (n_struct, cfg.min_structural_lines),
                            mode_in, t0, W=W, H=H, debug=debug)
    order = np.argsort(-structural[:, 4])[:cfg.max_lines_for_vp]
    use = structural[order]
    A, L = line_forms(use)
    a, b, c = A[:, 0], A[:, 1], A[:, 2]

    # ---- candidate VPs ----
    vps, support, n_inl, mask = candidate_vps(a, b, c, L, cx, cy, tol_px, W, H, cfg)
    cands, support, n_inl, mask = dedupe_candidates(
        vps, support, n_inl, mask, cfg.min_cand_support_ratio * diag,
        cfg.min_cand_inliers, diag, cfg)
    debug.update({"n_vp_candidates": int(len(cands)),
                  "n_structural_used": int(len(use))})
    if len(cands) < 2:
        if mode_in == "a" and cfg.allow_single_family and len(cands) == 1 \
                and f_px is not None:
            row = cy + g.horizon_offset_px(float(f_px), pitch_used)
            r = refine_vp_row(a, b, c, L, mask[0], cands[0, 0], row,
                              cfg.refine_iters, tol_px)
            if r is not None:
                uu, sel, spx, su = r
                if wall_directions is not None:
                    e = g.psi_from_vp(uu, float(f_px), pitch_used, posture,
                                      principal_x=cx)
                    if e.available:
                        okp, dist = _prior_match(e.psi_deg, wall_directions)
                        if not okp:
                            return _unavailable(
                                "no_match",
                                "单族结果与 D18 先验差 %.1f° > 10°（可能是别的墙）"
                                % dist, mode_in, t0, W=W, H=H, debug=debug)
                return _single_family_result(
                    a, b, c, L, uu, row, sel, spx, su, float(f_px), pitch_used,
                    row - cy, mode_in, cx, cy, W, H, n_total, n_struct, diag,
                    None, cfg, t0, debug)
        return _unavailable("few_vp_candidates",
                            "候选消失点 %d < 2" % len(cands), mode_in, t0, W=W, H=H,
                            debug=debug)

    # ---- mode A: known-f consistency requires f; mode B: f range ----
    f_known = None
    if mode_in == "a":
        if f_px is None or not math.isfinite(float(f_px)) or float(f_px) <= 0:
            return _unavailable(g.F_INVALID, "模式 A 需要合法 f_px", mode_in, t0,
                                W=W, H=H, debug=debug)
        f_known = float(f_px)

    # mode A: horizon row from pitch; restrict candidates to it
    horizon_row = None
    if mode_in == "a" and pitch_used is not None:
        horizon_row = cy + g.horizon_offset_px(f_known, pitch_used)
        row_tol = max(8.0, cfg.row_tol_ratio * H)
        near = np.abs(cands[:, 1] - horizon_row) <= row_tol
        if near.sum() < 2:
            return _unavailable("few_vp_candidates",
                                "已知地平线行 %.1f 附近只有 %d 个候选（pitch=%.2f°）"
                                % (horizon_row, int(near.sum()), pitch_used),
                                mode_in, t0, W=W, H=H, debug=debug)
        cands, mask = cands[near], mask[near]
        # project candidates onto the known horizon row
        cands = np.stack([cands[:, 0], np.full(len(cands), horizon_row)], axis=1)

    # ---- pair search (both modes: the pair search is what identifies which two
    # candidate families are the wall families; for mode A the known focal length is
    # used as the pairing constraint instead of being solved for) ----
    pair = search_two_families(cands, mask, L, cx, cy, W, H, diag, f_known, cfg)
    debug.update({"n_pairs": pair.get("n_pairs"),
                  "solver": pair.get("solver"),
                  "n_pairs_total": pair.get("n_pairs_total"),
                  "n_pairs_evaluated": pair.get("n_pairs_evaluated"),
                  "pair_second_score": (pair.get("second") or {}).get("score"),
                  "pair_best_score": (pair.get("best") or {}).get("score")})
    if not pair.get("ok"):
        if mode_in == "a" and cfg.allow_single_family:
            # D24 single-family fallback: pick the strongest candidate on the known
            # horizon row; result is flagged psi_ambiguous=True / facing=None.
            row = cy + g.horizon_offset_px(float(f_px), pitch_used)
            sup = np.array([float(L[m].sum()) for m in mask])
            k = int(np.argmax(sup))
            r = refine_vp_row(a, b, c, L, mask[k], cands[k, 0], row,
                              cfg.refine_iters, tol_px)
            if r is not None:
                uu, sel, spx, su = r
                if sel.sum() >= cfg.min_family_inliers:
                    if wall_directions is not None:
                        e = g.psi_from_vp(uu, float(f_px), pitch_used, posture,
                                          principal_x=cx)
                        if e.available:
                            okp, dist = _prior_match(e.psi_deg, wall_directions)
                            if not okp:
                                return _unavailable(
                                    "no_match",
                                    "单族结果与 D18 先验差 %.1f° > 10°（可能是别的墙）"
                                    % dist, mode_in, t0, W=W, H=H, debug=debug)
                    return _single_family_result(
                        a, b, c, L, uu, row, sel, spx, su, float(f_px), pitch_used,
                        row - cy, mode_in, cx, cy, W, H, n_total, n_struct, diag,
                        None, cfg, t0, debug)
        return _unavailable(pair.get("reason", "no_orthogonal_pair"),
                            "找不到满足正交/地平线/支持度约束的两族 VP 对",
                            mode_in, t0, W=W, H=H, debug=debug)
    best = pair["best"]
    i, j = best["i"], best["j"]

    # ---- refinement ----
    if mode_in == "a":
        r1 = refine_vp_row(a, b, c, L, mask[i], cands[i, 0], horizon_row,
                           cfg.refine_iters, tol_px)
        r2 = refine_vp_row(a, b, c, L, mask[j], cands[j, 0], horizon_row,
                           cfg.refine_iters, tol_px)
        if r1 is None or r2 is None:
            # fall back to the candidate positions: refinement is an improvement, not
            # a requirement (a hard failure here would lose real frames)
            v1, v2 = float(cands[i, 0]), float(cands[j, 0])
            r1 = (v1, mask[i], float("nan"), float("nan"))
            r2 = (v2, mask[j], float("nan"), float("nan"))
        v1, sel1, spx1, su1 = r1
        v2, sel2, spx2, su2 = r2
        vp1 = (float(v1), float(horizon_row))
        vp2 = (float(v2), float(horizon_row))
        sigma_u = (float(su1), float(su2))
        delta = horizon_row - cy
        pitch_final = pitch_used
    else:
        r1 = refine_vp_2d(a, b, c, L, mask[i], cands[i], cfg.refine_iters, tol_px)
        r2 = refine_vp_2d(a, b, c, L, mask[j], cands[j], cfg.refine_iters, tol_px)
        if r1 is None:
            r1 = (cands[i].astype(float), mask[i], float("nan"),
                  np.full((2, 2), np.nan))
        if r2 is None:
            r2 = (cands[j].astype(float), mask[j], float("nan"),
                  np.full((2, 2), np.nan))
        vp1_2d, sel1, spx1, cov1 = r1
        vp2_2d, sel2, spx2, cov2 = r2
        delta = 0.5 * (vp1_2d[1] + vp2_2d[1]) - cy
        f2 = -((vp1_2d[0] - cx) * (vp2_2d[0] - cx) + delta * delta)
        if f2 <= 0:
            return _unavailable(g.VPS_NOT_ORTHOGONAL, "细化后 f²<=0", mode_in, t0,
                                W=W, H=H, debug=debug)
        f_hat = math.sqrt(f2)
        pitch_final = math.degrees(math.atan2(delta, f_hat))
        # re-refine on the estimated horizon row (physically VPs share one row at
        # roll~0), then recompute f; this is one extra pass, not an iteration loop
        row = cy + delta
        rr1 = refine_vp_row(a, b, c, L, mask[i], vp1_2d[0], row,
                            cfg.refine_iters, tol_px)
        rr2 = refine_vp_row(a, b, c, L, mask[j], vp2_2d[0], row,
                            cfg.refine_iters, tol_px)
        if rr1 is None or rr2 is None:
            # keep the free 2-D refinement result; the horizon row is then the
            # estimated one and the VPs are placed on it for the angle conversion.
            # sigma_u comes from the 2-D covariance (x component) so uncertainty
            # propagation still works on this fallback path.
            su1 = (float(math.sqrt(max(0.0, cov1[0, 0])))
                   if np.all(np.isfinite(cov1)) else float("nan"))
            su2 = (float(math.sqrt(max(0.0, cov2[0, 0])))
                   if np.all(np.isfinite(cov2)) else float("nan"))
            u1, sel1 = float(vp1_2d[0]), sel1
            u2, sel2 = float(vp2_2d[0]), sel2
        else:
            u1, sel1, spx1, su1 = rr1
            u2, sel2, spx2, su2 = rr2
        vp1 = (float(u1), float(row))
        vp2 = (float(u2), float(row))
        sigma_u = (float(su1), float(su2))
        f2 = -((u1 - cx) * (u2 - cx) + delta * delta)
        if f2 <= 0:
            return _unavailable(g.VPS_NOT_ORTHOGONAL, "行约束细化后 f²<=0", mode_in,
                                t0, W=W, H=H, debug=debug)
        f_hat = math.sqrt(f2)
        fl = f_hat / W
        if not (cfg.f_over_w_min <= fl <= cfg.f_over_w_max):
            return _unavailable("f_out_of_range",
                                "自标定 f/W=%.3f 超出 [%.2f, %.2f]"
                                % (fl, cfg.f_over_w_min, cfg.f_over_w_max),
                                mode_in, t0, W=W, H=H, debug=debug)
        if abs(pitch_final) > cfg.max_abs_pitch_deg:
            return _unavailable("pitch_out_of_range",
                                "由两 VP 行差估计的 pitch=%.1f° 超过 ±%.0f°，"
                                "判为选错族" % (pitch_final, cfg.max_abs_pitch_deg),
                                mode_in, t0, W=W, H=H, debug=debug)
        f_known = f_hat

    # ---- family evidence ----
    len1 = float(L[sel1].sum())
    len2 = float(L[sel2].sum())
    total_len = float(L.sum())
    coverage = (len1 + len2) / max(1e-9, total_len)
    n_inl = (int(sel1.sum()), int(sel2.sum()))
    fam_len_ratio = (len1 / diag, len2 / diag)
    debug.update({"f_hat_px": f_known, "delta_row_px": delta,
                  "sigma_px": (spx1, spx2), "sigma_u_px": sigma_u,
                  "family_len_ratio": fam_len_ratio,
                  "family_raw_support": (best["sup1"], best["sup2"]),
                  "vps_pre_refine": (vp1, vp2)})

    # family-support gate
    weak = [k for k in (0, 1)
            if n_inl[k] < cfg.min_family_inliers
            or fam_len_ratio[k] < cfg.min_family_len_ratio]
    if weak:
        return _unavailable("family_support_low",
                            "族 %s 支持不足：内点 %s / 长度比 %s"
                            % (weak, n_inl,
                               tuple(round(x, 3) for x in fam_len_ratio)),
                            mode_in, t0, W=W, H=H, debug=debug,
                            extra={"vps": (vp1, vp2), "f_px": f_known,
                                   "pitch_deg": pitch_final, "n_inliers": n_inl})

    # ---- geometry: D17 three-field result ----
    # One AngleEstimate per detected family; psi refers to that family's wall normal.
    fams_probe = []
    for k, vp in enumerate((vp1, vp2)):
        fams_probe.append(g.psi_from_vp(
            vp[0], f_known, pitch_final, posture, principal_x=cx,
            roll_deg=(0.0 if roll_deg is None else float(roll_deg)),
            sigma_u_px=(sigma_u[k] if math.isfinite(sigma_u[k]) else None)))
    # reference family: D18 lidar prior if supplied, else the configured rule
    ref_rule = None
    if wall_directions is not None and len(wall_directions) > 0:
        dis = g.disambiguate(fams_probe, wall_directions)
        debug["disambiguation"] = {"available": dis.available, "reason": dis.reason,
                                   "detail": dis.detail,
                                   "candidate_index": dis.candidate_index}
        if not dis.available:
            return _unavailable(dis.reason,
                                "D18 先验无法唯一确定墙面族：%s" % dis.detail,
                                mode_in, t0, W=W, H=H, debug=debug,
                                extra={"vps": (vp1, vp2), "f_px": f_known,
                                       "pitch_deg": pitch_final})
        ref_idx = int(dis.candidate_index)
        ref_rule = "d18_prior"
    else:
        ref_idx, ref_rule = _choose_reference(cfg.reference_rule, fams_probe,
                                              use, L, [sel1, sel2], cx)
    debug["reference_rule"] = ref_rule
    debug["reference_family"] = int(ref_idx)

    if mode_in == "a":
        # Mode A: each family's psi is computed directly from the known f; the
        # orthogonality of the room is NOT required (real rooms are a few degrees off
        # square), so the two-family consistency is reported in consistency_deg
        # instead of being a hard gate.  D24: two families -> direction resolved.
        est = replace(fams_probe[ref_idx], psi_ambiguous=False, facing="wall",
                      n_families=2, reference_family=int(ref_idx))
    else:
        est = g.estimate_angle(
            [vp1, vp2], mode="b", f_px=None, pitch_deg=pitch_final,
            posture=posture, roll_deg=(0.0 if roll_deg is None else float(roll_deg)),
            principal_point=(cx, cy), width_px=W, sigma_u_px=list(sigma_u),
            require_two_families=True, reference_family=int(ref_idx))
        if not est.available:
            return _unavailable(est.reason, est.detail, mode_in, t0, W=W, H=H,
                                debug=debug, extra={"vps": (vp1, vp2),
                                                    "f_px": f_known,
                                                    "pitch_deg": pitch_final})
    # sigma_f (mode B) and total sigma(psi) including the f term
    sigma_f = None
    sigma_f_over_f = None
    if mode_in == "b":
        sigma_vp = float(np.nanmean([su for su in sigma_u if math.isfinite(su)])) \
            if any(math.isfinite(su) for su in sigma_u) else None
        fe = g.self_calibrate_f(vp1, vp2, (cx, cy), sigma_vp_px=sigma_vp, width_px=W)
        if fe.available and fe.sigma_f_px is not None:
            sigma_f = fe.sigma_f_px
            sigma_f_over_f = fe.sigma_f_over_f
    sigma_psi = est.sigma_psi_deg
    if (sigma_psi is not None and sigma_f is not None
            and est.f_eff_px and est.u_offset_px is not None):
        du = est.u_offset_px
        # ∂ψ/∂f from geometry (12); sigma in degrees
        dpsi_df = -du / (est.f_eff_px ** 2 + du ** 2) * (est.f_px / est.f_eff_px)
        sigma_psi = math.degrees(math.sqrt(
            math.radians(sigma_psi) ** 2 + (dpsi_df * sigma_f) ** 2))

    # ---- consistency + confidence + tiers ----
    psis = []
    for vp in (vp1, vp2):
        e = g.psi_from_vp(vp[0], est.f_px, pitch_final, posture,
                          principal_x=cx, roll_deg=(0.0 if roll_deg is None
                                                    else float(roll_deg)))
        if e.available:
            psis.append(e.psi_deg)
    consistency = (abs(abs(g.fold180_deg(psis[0] - psis[1])) - 90.0)
                   if len(psis) == 2 else None)
    conf = _confidence(min(n_inl), coverage, sigma_psi)
    strict = (est.available and n_inl[0] >= cfg.min_family_inliers
              and n_inl[1] >= cfg.min_family_inliers
              and coverage >= cfg.strict_coverage
              and sigma_psi is not None and sigma_psi <= cfg.strict_sigma_psi_deg
              and (sigma_f_over_f is None or sigma_f_over_f <= cfg.strict_sigma_f_over_f))

    solver_name = debug.get("solver") or ""
    solver_degraded = isinstance(solver_name, str) and "ransac" in solver_name
    debug.update({"consistency_deg": consistency, "confidence": conf,
                  "solver_degraded": solver_degraded})
    return WallAngleResult(
        available=True, reason=g.OK,
        mode=("A_focal_known" if mode_in == "a" else "B_self_calibrated"),
        psi_deg=est.psi_deg, psi_ambiguous=est.psi_ambiguous, facing=est.facing,
        usable_for_turning=est.usable_for_turning,
        confidence=conf, strict_usable=bool(strict),
        sigma_psi_deg=(round(sigma_psi, 4) if sigma_psi is not None else None),
        sigma_f_over_f=(round(sigma_f_over_f, 5) if sigma_f_over_f is not None else None),
        consistency_deg=(round(consistency, 4) if consistency is not None else None),
        f_px=(round(f_known, 3) if f_known is not None else None),
        f_over_w=(round(f_known / W, 4) if f_known is not None else None),
        pitch_deg=(round(pitch_final, 4) if pitch_final is not None else None),
        principal_point=(cx, cy),
        vps=(vp1, vp2), n_families=est.n_families,
        n_lines_total=n_total, n_lines_structural=n_struct,
        n_inliers=n_inl, family_len_ratio=fam_len_ratio,
        coverage=round(coverage, 4),
        solver_degraded=solver_degraded,
        latency_ms=round(1000 * (time.perf_counter() - t0), 2),
        debug=(debug if return_debug else {"confidence": conf}))


def _unavailable(reason: str, detail: str, mode_in: str, t0: float,
                 W: Optional[int] = None, H: Optional[int] = None,
                 debug: Optional[dict] = None,
                 extra: Optional[dict] = None) -> WallAngleResult:
    dbg = dict(debug or {})
    ex = dict(extra or {})
    vps = ex.get("vps", (None, None))
    return WallAngleResult(
        available=False, reason=reason,
        mode=("A_focal_known" if mode_in == "a" else "B_self_calibrated"),
        psi_deg=None, psi_ambiguous=True, facing=None, usable_for_turning=False,
        confidence=0.0, strict_usable=False,
        sigma_psi_deg=None, sigma_f_over_f=None, consistency_deg=None,
        f_px=ex.get("f_px"), f_over_w=None, pitch_deg=ex.get("pitch_deg"),
        principal_point=(W / 2.0, H / 2.0) if W and H else (0.0, 0.0),
        vps=vps, n_families=0,
        n_lines_total=int(dbg.get("n_lines_total", 0)),
        n_lines_structural=int(dbg.get("n_lines_structural", 0)),
        n_inliers=tuple(ex.get("n_inliers", ())),
        family_len_ratio=tuple(dbg.get("family_len_ratio", ())),
        coverage=0.0, solver_degraded=False,
        latency_ms=round(1000 * (time.perf_counter() - t0), 2),
        debug={**dbg, "reason_detail": detail, "image_size": (W, H)})


# --------------------------------------------------------------------------
# convenience: overlay for visual inspection / debugging
# --------------------------------------------------------------------------
def draw_debug_overlay(image, result: WallAngleResult) -> np.ndarray:
    """Draw the two refined VPs on the image (for eyeballing only)."""
    bgr, err = decode_image(image)
    if bgr is None:
        raise ValueError(err)
    vis = bgr.copy()
    h, w = vis.shape[:2]
    for k, vp in enumerate(result.vps):
        if vp is None:
            continue
        u, v = vp
        col = (0, 0, 255) if k == 0 else (255, 0, 0)
        if 0 <= u < w and 0 <= v < h:
            cv2.drawMarker(vis, (int(round(u)), int(round(v))), col,
                           cv2.MARKER_CROSS, 20, 2)
        else:
            cv2.putText(vis, "VP%d outside (%0.0f,%0.0f)" % (k + 1, u, v),
                        (8, 24 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    txt = "psi=%s amb=%s facing=%s conf=%.2f reason=%s" % (
        ("%.2f" % result.psi_deg) if result.psi_deg is not None else "None",
        result.psi_ambiguous, result.facing, result.confidence, result.reason)
    cv2.putText(vis, txt, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, txt, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 255, 0), 1, cv2.LINE_AA)
    return vis
