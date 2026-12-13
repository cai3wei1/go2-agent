"""02_real_photo_probe.py -- how many structural lines do the 20 reference photos
yield, and can two orthogonal horizontal wall directions be recovered stably?

Stage-1 evidence for plugins/visual_angle/DESIGN.md.  No simulator, no running
service.  Only reads the 20 photos (read-only) and writes under probe/out/.

What is measured per photo

  1. LSD segments: count, length distribution (in units of the image diagonal),
     and how many are "structural" (>= 5% / 8% of the diagonal).
  2. two orthogonal horizontal wall directions, no truth used.  Model:
        - pinhole camera, principal point at the image centre,
        - camera roll ~ 0 (the two wall-trace vanishing points share one row),
        - the two wall directions are perpendicular in 3-D, so
              (v1 - c) . (v2 - c) = -f^2          c = principal point
          fixes the focal length f that the photo must have had.
     Candidate VPs come from all segment-pair intersections; the winning pair is
     the one with the largest line-length support that is consistent with a
     single f in a plausible range.
  3. the horizon offset Delta (from the two VPs) -> camera pitch estimate, and the
     effective focal f_eff = sqrt(f^2 + Delta^2) used to turn a VP column into a
     horizontal bearing.
  4. folded heading offset psi_rel (mod 90 deg) from BOTH VPs.  Under the model
     above the two numbers are equal by construction, so their agreement is NOT a
     check; the real quality signals are line support, fit residual, coverage and
     the fraction of long segments that are image-vertical (a roll check).
  5. uncertainty propagation: segment residual sigma -> sigma(u) from the weighted
     least-squares normal equations; sigma(f) from the spread of f over
     alternative VP pairs; then sigma(psi) through the analytic Jacobian.
  6. stability: JPEG re-encode (q60/q85), Gaussian noise (sigma 2/5 px), blur
     (sigma 0.8/1.6), 0.7x rescale, 5% crop -- spread of psi_rel, f/W, pitch.

IMPORTANT: these photos have NO ground-truth yaw and NO EXIF focal length, so
nothing here is an absolute angle accuracy -- only usability, self-consistency
and stability.  See DESIGN.md.

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/visual_angle/probe/02_real_photo_probe.py
"""
from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

SRC = Path("/mnt/c/Users/Lenovo/Desktop/pytest/图像处理/视觉robot")
OUT = Path(__file__).resolve().parent / "out"
OVER = OUT / "overlays"
OUT.mkdir(parents=True, exist_ok=True)
OVER.mkdir(parents=True, exist_ok=True)

MAX_SIDE = 1200            # reference implementation's working size
PAIR_ANGLE_MIN_DEG = 2.0   # line pairs closer than this are treated as parallel
VP_CAND_RANGE = 4.0        # candidate VPs further than this*image size are dropped
VP_TOL_RATIO = 0.004       # inlier tolerance = ratio * image diagonal (px)
MIN_LEN_RATIO = 0.028      # structural segment >= this fraction of the diagonal
MAX_LINES_FOR_VP = 90      # longest segments used for the VP search
MAX_VP_CANDIDATES = 50     # deduplicated candidates kept for the pair search
ROW_MATCH_RATIO = 0.04     # v1 and v2 must share a row within this*H (roll ~ 0)
DEDUPE_RATIO = 0.03        # candidate VPs closer than this*diag are the same VP

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------
def wrap_pi(a: float) -> float:
    a = math.fmod(a + math.pi, 2.0 * math.pi)
    if a <= 0.0:
        a += 2.0 * math.pi
    return a - math.pi


def fold_half90(a: float) -> float:
    """Fold to [-45,45] deg: offset from the nearest multiple of 90 deg."""
    a = math.fmod(a, math.pi / 2.0)
    if a > math.pi / 4.0:
        a -= math.pi / 2.0
    if a < -math.pi / 4.0:
        a += math.pi / 2.0
    return a


def lines_from_segments(segs: np.ndarray):
    """Normal form a*x+b*y+c=0 for each row (x1,y1,x2,y2,L), with (a,b) unit."""
    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]
    L = np.maximum(np.hypot(dx, dy), 1e-9)
    nx, ny = dy / L, -dx / L
    theta = np.arctan2(ny, nx)
    rho = segs[:, 0] * nx + segs[:, 1] * ny
    neg = theta < 0
    theta = np.where(neg, theta + np.pi, theta)
    rho = np.where(neg, -rho, rho)
    ge = theta >= np.pi
    theta = np.where(ge, theta - np.pi, theta)
    rho = np.where(ge, -rho, rho)
    return np.stack([np.cos(theta), np.sin(theta), -rho], axis=1), L


def residual_matrix(a, b, c, vps):
    """|a*u + b*v + c| for every candidate VP (rows) against every line (cols)."""
    return np.abs(a[None, :] * vps[:, 0][:, None] + b[None, :] * vps[:, 1][:, None]
                  + c[None, :])


def candidate_vps(a, b, c, L, Cx, Cy, tol_px, W, H):
    """All pairwise segment-line intersections as candidate VPs, with support."""
    det = a[:, None] * b[None, :] - a[None, :] * b[:, None]
    ok = np.abs(det) > math.sin(math.radians(PAIR_ANGLE_MIN_DEG))
    ii, jj = np.nonzero(np.triu(ok, 1))
    if len(ii) == 0:
        empty_mask = np.zeros((0, len(L)), bool)
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0, dtype=int), empty_mask
    detij = det[ii, jj]
    u = (b[ii] * c[jj] - b[jj] * c[ii]) / detij
    v = (a[jj] * c[ii] - a[ii] * c[jj]) / detij
    keep = (np.isfinite(u) & np.isfinite(v)
            & (np.abs(u - Cx) < VP_CAND_RANGE * W)
            & (np.abs(v - Cy) < VP_CAND_RANGE * H))
    u, v = u[keep], v[keep]
    if len(u) == 0:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0, dtype=int), np.zeros((0, len(L)), bool)
    vps = np.stack([u, v], axis=1)
    mask = residual_matrix(a, b, c, vps) <= tol_px
    support = mask @ L
    n_inl = mask.sum(axis=1)
    return vps, support, n_inl, mask


def dedupe_candidates(vps, support, n_inl, mask, min_support, min_inl, img_diag,
                      max_keep=MAX_VP_CANDIDATES):
    order = np.argsort(-support)
    kept, kept_masks = [], []
    for k in order:
        if support[k] < min_support or n_inl[k] < min_inl:
            continue
        if any(np.hypot(vps[k, 0] - vps[j, 0], vps[k, 1] - vps[j, 1])
               < DEDUPE_RATIO * img_diag for j in kept):
            continue
        kept.append(int(k))
        kept_masks.append(mask[k])
        if len(kept) >= max_keep:
            break
    if not kept:
        return (np.zeros((0, 2)), np.zeros(0), np.zeros(0, dtype=int),
                np.zeros((0, len(mask[0])), bool))
    return vps[kept], support[kept], n_inl[kept], np.array(kept_masks)


def refine_vp(a, b, c, L, inl_mask, vp0, iters=3, tol_px=5.0):
    """Weighted least-squares VP from its inlier lines (2-D, free row)."""
    vp = np.array(vp0, dtype=float)
    for _ in range(iters):
        r = np.abs(a * vp[0] + b * vp[1] + c)
        sel = (r <= tol_px) & inl_mask
        if sel.sum() < 2:
            return None, None
        w = L[sel]
        M = np.stack([a[sel], b[sel]], axis=1)
        Mw = M * np.sqrt(w)[:, None]
        rhs = (-c[sel]) * np.sqrt(w)
        sol, *_ = np.linalg.lstsq(Mw, rhs, rcond=None)
        vp = np.array(sol, dtype=float)
        if not np.all(np.isfinite(vp)):
            return None, None
    r = np.abs(a * vp[0] + b * vp[1] + c)
    sel = (r <= tol_px) & inl_mask
    if sel.sum() < 2:
        return None, None
    w = L[sel]
    sigma_px = math.sqrt(float(np.sum(w * r[sel] ** 2) / max(1e-9, np.sum(w))))
    M = np.stack([a[sel], b[sel]], axis=1)
    Nmat = (M * w[:, None]).T @ M
    try:
        cov = sigma_px ** 2 * np.linalg.inv(Nmat)
    except np.linalg.LinAlgError:
        cov = np.full((2, 2), np.nan)
    return vp, {"sel": sel, "sigma_px": sigma_px, "cov": cov}


def analyse_segments(segs, W, H, verbose=False):
    """Two-orthogonal-horizontal-VP search on one segment set.  No truth used."""
    diag = math.hypot(W, H)
    Cx, Cy = W / 2.0, H / 2.0
    tol_px = max(2.5, VP_TOL_RATIO * diag)
    min_len = max(20.0, MIN_LEN_RATIO * diag)
    segs = segs[segs[:, 4] >= min_len]
    n_support = int(len(segs))
    if n_support < 4:
        return {"ok": False, "reason": "too_few_segments", "n_support": n_support}
    order = np.argsort(-segs[:, 4])[:MAX_LINES_FOR_VP]
    segs = segs[order]
    A, L = lines_from_segments(segs)
    a, b, c = A[:, 0], A[:, 1], A[:, 2]

    # fraction of long segments that are image-vertical: roll check (~0 deg expected)
    ang_from_vert = np.degrees(np.abs(np.arctan2(np.abs(segs[:, 2] - segs[:, 0]),
                                                 np.abs(segs[:, 3] - segs[:, 1]))))
    frac_vertical = float(np.mean(ang_from_vert <= 2.0))

    vps, support, n_inl, mask = candidate_vps(a, b, c, L, Cx, Cy, tol_px, W, H)
    cands, support, n_inl, mask = dedupe_candidates(
        vps, support, n_inl, mask, 0.06 * diag, 2, diag)
    if len(cands) < 2:
        return {"ok": False, "reason": "few_vp_candidates", "n_support": n_support,
                "n_cands": int(len(cands)), "frac_vertical_lines": round(frac_vertical, 3),
                "tol_px": round(tol_px, 2), "min_len_px": round(min_len, 1)}

    row_tol = max(8.0, ROW_MATCH_RATIO * H)
    best, alt = None, []
    for i, j in itertools.combinations(range(len(cands)), 2):
        v1, v2 = cands[i], cands[j]
        if abs(v1[1] - v2[1]) > row_tol:      # both horizontal VPs share the horizon row
            continue
        # exact orthogonality of two perpendicular 3-D directions: holds for any
        # camera rotation, so v1y != v2y (roll) does not break it.
        f2 = -((v1[0] - Cx) * (v2[0] - Cx) + (v1[1] - Cy) * (v2[1] - Cy))
        if f2 <= 0:
            continue
        f = math.sqrt(f2)
        if not (0.30 * W <= f <= 5.0 * W):
            continue
        m1, m2 = mask[i], mask[j]
        inter = float(np.sum(L[m1 & m2]))
        sup_i, sup_j = float(np.sum(L[m1])), float(np.sum(L[m2]))
        if inter > 0.25 * min(sup_i, sup_j):
            continue
        union = float(np.sum(L[m1 | m2]))
        rec = {"i": int(i), "j": int(j), "f": f, "score": union}
        alt.append(rec)
        if best is None or union > best["score"]:
            best = rec
    if best is None:
        return {"ok": False, "reason": "no_orthogonal_pair", "n_support": n_support,
                "n_cands": int(len(cands)), "frac_vertical_lines": round(frac_vertical, 3),
                "tol_px": round(tol_px, 2), "min_len_px": round(min_len, 1)}

    # ambiguity signal: how much better is the winning VP pair than the best pair
    # that shares no vanishing point with it (a smaller margin means the model is
    # not identifying one clear pair of wall directions)
    second = None
    for rec in alt:
        if rec is best:
            continue
        if rec["i"] in (best["i"], best["j"]) or rec["j"] in (best["i"], best["j"]):
            continue
        if second is None or rec["score"] > second["score"]:
            second = rec
    score_margin = (best["score"] / second["score"]) if second else None

    vp1 = np.array(cands[best["i"]], dtype=float)
    vp2 = np.array(cands[best["j"]], dtype=float)
    m1, m2 = mask[best["i"]].copy(), mask[best["j"]].copy()
    for _ in range(2):
        vp1, _ = refine_vp(a, b, c, L, m1, vp1, tol_px=tol_px)
        vp2, _ = refine_vp(a, b, c, L, m2, vp2, tol_px=tol_px)
        if vp1 is None or vp2 is None:
            return {"ok": False, "reason": "refine_failed", "n_support": n_support,
                    "frac_vertical_lines": round(frac_vertical, 3)}
        m1 = np.abs(a * vp1[0] + b * vp1[1] + c) <= tol_px
        m2 = np.abs(a * vp2[0] + b * vp2[1] + c) <= tol_px
        if m1.sum() < 2 or m2.sum() < 2:
            return {"ok": False, "reason": "refined_support_lost", "n_support": n_support,
                    "frac_vertical_lines": round(frac_vertical, 3)}

    def stats(vp, sel):
        r = np.abs(a * vp[0] + b * vp[1] + c)
        w = L[sel]
        sigma_px = math.sqrt(float(np.sum(w * r[sel] ** 2) / max(1e-9, np.sum(w))))
        M = np.stack([a[sel], b[sel]], axis=1)
        Nmat = (M * w[:, None]).T @ M
        try:
            cov = sigma_px ** 2 * np.linalg.inv(Nmat)
        except np.linalg.LinAlgError:
            cov = np.full((2, 2), np.nan)
        return {"sigma_px": sigma_px, "cov": cov, "n_inl": int(sel.sum()),
                "len_inl": float(np.sum(w))}

    s1, s2 = stats(vp1, m1), stats(vp2, m2)
    delta = 0.5 * (vp1[1] + vp2[1]) - Cy      # pitch-equivalent horizon offset
    f2 = -((vp1[0] - Cx) * (vp2[0] - Cx) + (vp1[1] - Cy) * (vp2[1] - Cy))
    f = math.sqrt(f2) if f2 > 0 else float("nan")
    f_eff = math.sqrt(f * f + delta * delta) if np.isfinite(f) else float("nan")
    pitch_deg = math.degrees(math.atan2(delta, f)) if np.isfinite(f) and f > 0 else float("nan")

    f_alt = []
    if alt:
        top = max(x["score"] for x in alt)
        f_alt = sorted(x["f"] for x in alt if x["score"] >= 0.75 * top)[:200]
    f_alt = np.asarray(f_alt, dtype=float)
    sigma_f = float(np.std(f_alt, ddof=1)) if len(f_alt) > 2 else float("nan")

    def psi_of(vp):
        if not np.isfinite(f_eff) or f_eff <= 0:
            return float("nan")
        return fold_half90(math.atan2(vp[0] - Cx, f_eff))

    psi1, psi2 = psi_of(vp1), psi_of(vp2)
    consist = math.degrees(abs(wrap_pi(psi1 - psi2))) if np.isfinite(psi1 + psi2) else float("nan")

    def sigma_psi_deg(vp, cov):
        if not np.all(np.isfinite(cov)) or not np.isfinite(f_eff) or f_eff <= 0:
            return float("nan")
        du = vp[0] - Cx
        den = f_eff ** 2 + du ** 2
        dpsi_du = f_eff / den
        dpsi_df = -du / den
        var = (dpsi_du ** 2) * cov[0, 0]
        if np.isfinite(sigma_f):
            var += (dpsi_df ** 2) * (sigma_f ** 2)
        return math.degrees(math.sqrt(max(0.0, var)))

    total_len = float(np.sum(L))
    res = {
        "ok": True,
        "n_support": n_support,
        "n_lines_vp": int(len(segs)),
        "n_candidates": int(len(cands)),
        "tol_px": round(tol_px, 2),
        "min_len_px": round(min_len, 1),
        "vp1": [round(float(vp1[0]), 1), round(float(vp1[1]), 1)],
        "vp2": [round(float(vp2[0]), 1), round(float(vp2[1]), 1)],
        "n_inl1": s1["n_inl"], "n_inl2": s2["n_inl"],
        "len_inl1": round(s1["len_inl"], 1), "len_inl2": round(s2["len_inl"], 1),
        "sigma_px1": round(s1["sigma_px"], 4), "sigma_px2": round(s2["sigma_px"], 4),
        "sigma_u1_px": (round(float(math.sqrt(max(0.0, s1["cov"][0, 0]))), 3)
                        if np.all(np.isfinite(s1["cov"])) else None),
        "sigma_u2_px": (round(float(math.sqrt(max(0.0, s2["cov"][0, 0]))), 3)
                        if np.all(np.isfinite(s2["cov"])) else None),
        "coverage": round((s1["len_inl"] + s2["len_inl"]) / max(1e-9, total_len), 3),
        "frac_vertical_lines": round(frac_vertical, 3),
        "f_px": round(f, 2) if np.isfinite(f) else None,
        "f_over_W": round(f / W, 4) if np.isfinite(f) else None,
        "delta_horizon_px": round(delta, 2) if np.isfinite(delta) else None,
        "pitch_deg": round(pitch_deg, 2) if np.isfinite(pitch_deg) else None,
        "f_eff_over_W": round(f_eff / W, 4) if np.isfinite(f_eff) else None,
        "n_f_alt": int(len(f_alt)),
        "sigma_f_px": round(sigma_f, 2) if np.isfinite(sigma_f) else None,
        "sigma_f_over_W": round(sigma_f / W, 4) if np.isfinite(sigma_f) else None,
        "psi_rel1_deg": round(math.degrees(psi1), 3) if np.isfinite(psi1) else None,
        "psi_rel2_deg": round(math.degrees(psi2), 3) if np.isfinite(psi2) else None,
        "consistency_deg_informational": (round(consist, 3) if np.isfinite(consist) else None),
        "sigma_psi1_deg": round(sigma_psi_deg(vp1, s1["cov"]), 3),
        "sigma_psi2_deg": round(sigma_psi_deg(vp2, s2["cov"]), 3),
        "vp1_in_frame": bool(0 <= vp1[0] < W),
        "vp2_in_frame": bool(0 <= vp2[0] < W),
        "score_margin": (round(score_margin, 3) if score_margin is not None else None),
        "n_alt_pairs": int(len(alt)),
    }
    res["usable"] = bool(
        res["n_inl1"] >= 3 and res["n_inl2"] >= 3
        and np.isfinite(sigma_f) and sigma_f / W <= 0.5
        and np.isfinite(res["sigma_psi1_deg"]) and res["sigma_psi1_deg"] <= 2.0
        and res["coverage"] >= 0.25)
    if verbose:
        res["_masks"] = (m1, m2)
        res["_segs"] = segs
    return res


# --------------------------------------------------------------------------
# image I/O and perturbations
# --------------------------------------------------------------------------
def load_gray(path: Path, max_side=MAX_SIDE):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None, None
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        s = max_side / float(max(h, w))
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))),
                         interpolation=cv2.INTER_AREA)
    return img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def detect_lsd(gray):
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    found = lsd.detect(gray)[0]
    if found is None:
        return np.zeros((0, 5))
    out = []
    for ln in found:
        x1, y1, x2, y2 = [float(v) for v in ln[0]]
        out.append((x1, y1, x2, y2, math.hypot(x2 - x1, y2 - y1)))
    return np.array(out, dtype=float)


def perturb(gray, name, rng):
    if name == "baseline":
        return gray
    if name == "jpeg_q60":
        _, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 60])
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if name == "jpeg_q85":
        _, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if name == "noise_sigma2":
        return np.clip(gray.astype(float) + rng.normal(0, 2.0, gray.shape), 0, 255).astype(np.uint8)
    if name == "noise_sigma5":
        return np.clip(gray.astype(float) + rng.normal(0, 5.0, gray.shape), 0, 255).astype(np.uint8)
    if name == "blur_sigma0.8":
        return cv2.GaussianBlur(gray, (0, 0), 0.8)
    if name == "blur_sigma1.6":
        return cv2.GaussianBlur(gray, (0, 0), 1.6)
    if name == "scale_0.7":
        h, w = gray.shape[:2]
        small = cv2.resize(gray, (max(2, int(w * 0.7)), max(2, int(h * 0.7))),
                           interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    if name == "crop_5pct":
        h, w = gray.shape[:2]
        m = int(round(0.05 * min(h, w)))
        crop = gray[m:h - m, m:w - m]
        return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
    raise ValueError(name)


PERTURBATIONS = ["jpeg_q60", "jpeg_q85", "noise_sigma2", "noise_sigma5",
                 "blur_sigma0.8", "blur_sigma1.6", "scale_0.7", "crop_5pct"]


# --------------------------------------------------------------------------
# overlays
# --------------------------------------------------------------------------
def draw_overlay(img, segs_kept, masks, res, tag):
    vis = img.copy()
    h, w = vis.shape[:2]
    if segs_kept is not None and masks is not None:
        m1, m2 = masks
        for k, s in enumerate(segs_kept):
            x1, y1, x2, y2 = s[:4]
            if m1[k]:
                col = (0, 0, 255)
            elif m2[k]:
                col = (255, 0, 0)
            else:
                continue
            cv2.line(vis, (int(round(x1)), int(round(y1))),
                     (int(round(x2)), int(round(y2))), col, 2, cv2.LINE_AA)
    for k, col in ((0, (0, 0, 255)), (1, (255, 0, 0))):
        vp = res.get("vp%d" % (k + 1))
        if vp is None:
            continue
        u, v = vp
        if 0 <= u < w and 0 <= v < h:
            cv2.drawMarker(vis, (int(round(u)), int(round(v))), col,
                           cv2.MARKER_CROSS, 22, 2)
        else:
            cx, cy = w / 2.0, h / 2.0
            dx, dy = u - cx, v - cy
            n = math.hypot(dx, dy) or 1.0
            for r in (0.45, 0.62, 0.79, 0.96):
                p1 = (int(round(cx + dx / n * r * w)), int(round(cy + dy / n * r * w)))
                p2 = (int(round(cx + dx / n * (r + 0.05) * w)),
                      int(round(cy + dy / n * (r + 0.05) * w)))
                if (0 <= p1[0] < w and 0 <= p1[1] < h and
                        0 <= p2[0] < w and 0 <= p2[1] < h):
                    cv2.line(vis, p1, p2, col, 2, cv2.LINE_AA)
    def num(x, f="%.1f"):
        return f % x if x is not None else "n/a"
    txt = ("f/W=%s  pitch=%s deg  psi=%s/%s deg  cov=%s" %
           (num(res.get("f_over_W"), "%.3f"), num(res.get("pitch_deg")),
            num(res.get("psi_rel1_deg")), num(res.get("psi_rel2_deg")),
            num(res.get("coverage"), "%.2f")))
    cv2.putText(vis, txt, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, txt, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(OVER / ("%s.png" % tag)), vis)
    return vis


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    t_start = time.perf_counter()
    files = sorted([p for p in SRC.iterdir() if p.suffix.lower() in IMG_EXT])
    rng = np.random.RandomState(12345)
    report = {"probe": "02_real_photo_probe",
              "taken_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "source_dir": str(SRC), "max_side_px": MAX_SIDE,
              "tolerance_px_rule": "max(2.5, 0.004*diag)",
              "min_len_rule": "max(20, 0.028*diag) px on the processed image",
              "row_match_rule": "|v1-v2| <= max(8, 0.04*H) px (camera roll ~ 0)",
              "note": "NO ground-truth yaw and NO EXIF focal length on any of these "
                      "photos: numbers here are usability / self-consistency / "
                      "stability, NOT absolute angle accuracy.",
              "images": []}
    text = []
    thumbs = []

    def say(s=""):
        text.append(s)

    say("02_real_photo_probe -- 20 gallery interior photos, no GT yaw, no EXIF focal")
    say("processed at max side %d px; VP inlier tol = max(2.5, 0.004*diag) px" % MAX_SIDE)
    say("focal length ESTIMATED from orthogonality (v1-c).(v2-c) = -f^2, c=centre;")
    say("pitch estimated from the horizon offset Delta = mean(v1y,v2y) - cy")
    say()
    say("%-20s %5s %4s %4s %4s | %6s %6s | %4s %4s | %6s %6s %6s | %6s %6s %6s %5s"
        % ("image", "size", "nseg", "n>=5%", "n>=8%", "sup1", "sup2", "n1", "n2",
           "f/W", "sf/W", "pitch", "psi1", "psi2", "sig1", "cov"))
    for p in files:
        img, gray = load_gray(p)
        if gray is None:
            report["images"].append({"name": p.name, "error": "read failed"})
            continue
        H, W = gray.shape[:2]
        diag = math.hypot(W, H)
        segs_all = detect_lsd(gray)
        rec = {"name": p.name, "proc_w": int(W), "proc_h": int(H),
               "diag_px": round(diag, 1), "n_seg": int(len(segs_all))}
        for frac in (0.028, 0.05, 0.08, 0.12):
            rec["n_seg_ge_%.3fdiag" % frac] = (
                int((segs_all[:, 4] >= frac * diag).sum()) if len(segs_all) else 0)
        if len(segs_all):
            rec["seg_len_frac_diag"] = {
                "median": round(float(np.median(segs_all[:, 4]) / diag), 4),
                "p90": round(float(np.percentile(segs_all[:, 4], 90) / diag), 4),
                "max": round(float(segs_all[:, 4].max() / diag), 4),
                "sum": round(float(segs_all[:, 4].sum() / diag), 2)}
        base = analyse_segments(segs_all, W, H, verbose=True)
        rec["manhattan"] = {k: v for k, v in base.items() if not k.startswith("_")}
        if base.get("ok"):
            vis = draw_overlay(img, base["_segs"], base["_masks"], base, p.stem)
            sc = 470.0 / max(vis.shape[:2])
            th = cv2.resize(vis, (max(1, int(round(vis.shape[1] * sc))),
                                  max(1, int(round(vis.shape[0] * sc)))),
                            interpolation=cv2.INTER_AREA)
            canvas = np.full((520, 480, 3), 245, dtype=np.uint8)
            y0 = max(0, (500 - th.shape[0]) // 2)
            x0 = max(0, (480 - th.shape[1]) // 2)
            canvas[y0:y0 + th.shape[0], x0:x0 + th.shape[1]] = th
            cv2.putText(canvas, p.stem[:24], (4, 514), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 0, 0), 1, cv2.LINE_AA)
            thumbs.append(canvas)
        variants = []
        for vname in PERTURBATIONS:
            g2 = perturb(gray, vname, rng)
            s2 = detect_lsd(g2)
            r2 = analyse_segments(s2, W, H)
            variants.append({"name": vname, "ok": bool(r2.get("ok")),
                             "reason": r2.get("reason"), "n_seg": int(len(s2)),
                             "f_over_W": r2.get("f_over_W"),
                             "pitch_deg": r2.get("pitch_deg"),
                             "psi_rel1_deg": r2.get("psi_rel1_deg"),
                             "psi_rel2_deg": r2.get("psi_rel2_deg"),
                             "coverage": r2.get("coverage"),
                             "usable": r2.get("usable")})
        rec["variants"] = variants
        base_psi = rec["manhattan"].get("psi_rel1_deg")
        psis = [base_psi] if base_psi is not None else []
        psis += [v["psi_rel1_deg"] for v in variants
                 if v["ok"] and v["psi_rel1_deg"] is not None]
        fs = ([rec["manhattan"]["f_over_W"]]
              if rec["manhattan"].get("f_over_W") is not None else [])
        fs += [v["f_over_W"] for v in variants if v["ok"] and v["f_over_W"] is not None]
        pitches = ([rec["manhattan"]["pitch_deg"]]
                   if rec["manhattan"].get("pitch_deg") is not None else [])
        pitches += [v["pitch_deg"] for v in variants
                    if v["ok"] and v["pitch_deg"] is not None]
        def circ_sd_mod90(values_deg):
            """Circular sd of an angle that is defined modulo 90 deg."""
            if len(values_deg) < 3:
                return None
            a = np.radians(np.asarray(values_deg, dtype=float)) * 4.0
            Rbar = abs(np.mean(np.exp(1j * a)))
            Rbar = min(1.0, max(1e-9, Rbar))
            return round(float(np.degrees(math.sqrt(-2.0 * math.log(Rbar)) / 4.0)), 3)

        rec["stability"] = {
            "n_runs_with_result": len(psis),
            "psi_rel_deg_min": round(min(psis), 3) if psis else None,
            "psi_rel_deg_max": round(max(psis), 3) if psis else None,
            "psi_rel_deg_sd": circ_sd_mod90(psis),
            "f_over_W_min": round(min(fs), 4) if fs else None,
            "f_over_W_max": round(max(fs), 4) if fs else None,
            "f_over_W_sd": round(float(np.std(fs, ddof=1)), 4) if len(fs) > 2 else None,
            "pitch_deg_min": round(min(pitches), 2) if pitches else None,
            "pitch_deg_max": round(max(pitches), 2) if pitches else None,
            "pitch_deg_sd": (round(float(np.std(pitches, ddof=1)), 2)
                             if len(pitches) > 2 else None)}
        report["images"].append(rec)

        man = rec["manhattan"]

        def num(x, fmt):
            return fmt % x if x is not None else "n/a"
        say("%-20s %5s %4d %4d %4d | %6s %6s | %4s %4s | %6s %6s %6s | %6s %6s %6s %5s"
            % (p.name[:20], "%dx%d" % (W, H), rec["n_seg"],
               rec.get("n_seg_ge_%.3fdiag" % 0.05, 0),
               rec.get("n_seg_ge_%.3fdiag" % 0.08, 0),
               num(man.get("len_inl1"), "%6.0f"), num(man.get("len_inl2"), "%6.0f"),
               num(man.get("n_inl1"), "%4d"), num(man.get("n_inl2"), "%4d"),
               num(man.get("f_over_W"), "%6.3f"), num(man.get("sigma_f_over_W"), "%6.3f"),
               num(man.get("pitch_deg"), "%6.1f"),
               num(man.get("psi_rel1_deg"), "%6.1f"),
               num(man.get("psi_rel2_deg"), "%6.1f"),
               num(man.get("sigma_psi1_deg"), "%6.1f"),
               num(man.get("coverage"), "%5.2f")))

    # ---------- aggregates
    ok_man = [r for r in report["images"] if r.get("manhattan", {}).get("ok")]
    usable = [r for r in ok_man if r["manhattan"].get("usable")]
    n = max(1, len(report["images"]))
    agg = {"n_images": len(report["images"]),
           "manhattan_solved": len(ok_man),
           "manhattan_solved_rate": round(len(ok_man) / n, 3),
           "usable": len(usable), "usable_rate": round(len(usable) / n, 3),
           "both_families_ge3_lines": sum(
               1 for r in ok_man
               if (r["manhattan"].get("n_inl1") or 0) >= 3
               and (r["manhattan"].get("n_inl2") or 0) >= 3)}
    for key in ("n_seg", "n_seg_ge_0.050diag", "n_seg_ge_0.080diag"):
        vals = [r[key] for r in report["images"] if key in r]
        if vals:
            agg[key] = {"median": float(np.median(vals)), "min": int(min(vals)),
                        "max": int(max(vals))}
    for key, scale in (("f_over_W", 1.0), ("pitch_deg", 1.0),
                       ("sigma_psi1_deg", 1.0), ("coverage", 1.0),
                       ("frac_vertical_lines", 1.0)):
        vals = [r["manhattan"][key] for r in ok_man
                if r["manhattan"].get(key) is not None
                and np.isfinite(r["manhattan"][key])]
        if vals:
            agg[key] = {"median": round(float(np.median(vals)), 3),
                        "min": round(float(min(vals)), 3),
                        "max": round(float(max(vals)), 3)}
    for key, dkey in (("psi_rel_deg_sd", "stability_psi_rel_sd_deg"),
                      ("f_over_W_sd", "stability_f_over_W_sd"),
                      ("pitch_deg_sd", "stability_pitch_sd_deg")):
        vals = [r["stability"][key] for r in report["images"]
                if r.get("stability", {}).get(key) is not None]
        if vals:
            agg[dkey] = {"median": round(float(np.median(vals)), 3),
                         "max": round(float(max(vals)), 3), "n": len(vals)}
    report["aggregate"] = agg
    report["elapsed_s"] = round(time.perf_counter() - t_start, 2)

    say()
    say("== aggregate")
    for k, v in agg.items():
        say("  %-30s %s" % (k, v))
    say()
    say("NOTE: no ground truth exists for these photos.  f/W is self-calibrated,"
        " pitch is inferred, psi_rel is model-consistent; none of it is a verified"
        " absolute angle.")
    say("elapsed %.1f s" % report["elapsed_s"])

    (OUT / "02_real_photo_probe.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / "02_real_photo_probe.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    if thumbs:
        cols = 4
        rows = int(math.ceil(len(thumbs) / cols))
        sheet = np.full((rows * 520, cols * 480, 3), 245, dtype=np.uint8)
        for i, t in enumerate(thumbs):
            r, c = divmod(i, cols)
            sheet[r * 520:(r + 1) * 520, c * 480:(c + 1) * 480] = t
        cv2.imwrite(str(OUT / "overlay_contact_sheet.png"),
                    cv2.resize(sheet, (1920, int(round(1920 * sheet.shape[0] / sheet.shape[1]))),
                               interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    main()
