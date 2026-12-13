"""bench_real.py -- stage-3 benchmark of the estimator on the 20 gallery photos.

One command, from scratch, fixed seed:

    myenv/bin/python plugins/visual_angle/bench_real.py

Data source: the 20 real interior photos in
``/mnt/c/Users/Lenovo/Desktop/pytest/图像处理/视觉robot/``.
They have NO ground-truth yaw and NO EXIF focal length, so this benchmark does NOT
claim absolute angle accuracy (that is stage 4 with the ReplicaCAD bench, D25).
It measures: usability, self-consistency, stability and uncertainty on real photos.

For each image:
  * baseline run of ``estimator.estimate_wall_angle(mode="B")``;
  * 8 perturbations (JPEG q60/q85, Gaussian noise sigma 2/5, blur sigma 0.8/1.6,
    0.7x rescale, 5% crop) -> psi spread (circular sd over the 180-deg period);
  * comparison with the stage-1 probe (``probe/out/02_real_photo_probe.json``):
    the probe's two vanishing points are converted to the D17 psi and the closest
    of the two is used for the delta, because the two implementations may pick a
    different reference family (their folded psi differ by 90 deg by construction).

Outputs:
    plugins/visual_angle/out/bench_real_report.{json,txt}
    plugins/visual_angle/out/bench_overlays/*.jpg
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import estimator as E                      # noqa: E402
import geometry as g                       # noqa: E402

SRC = Path("/mnt/c/Users/Lenovo/Desktop/pytest/图像处理/视觉robot")
PROBE_REPORT = HERE / "probe" / "out" / "02_real_photo_probe.json"
OUT = HERE / "out"
OVER = OUT / "bench_overlays"
OUT.mkdir(parents=True, exist_ok=True)
OVER.mkdir(parents=True, exist_ok=True)

SEED = 20260101
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
VARIANT_NAMES = ["jpeg_q60", "jpeg_q85", "noise_sigma2", "noise_sigma5",
                 "blur_sigma0.8", "blur_sigma1.6", "scale_0.7", "crop_5pct"]

# strict thresholds (same as stage-1 definition, see DESIGN.md 6.3)
STRICT_COVERAGE = 0.25
STRICT_SIGMA_PSI_DEG = 2.0
STRICT_SIGMA_F_OVER_F = 0.15


# --------------------------------------------------------------------------
# perturbations of a decoded BGR image
# --------------------------------------------------------------------------
def perturb(bgr: np.ndarray, name: str, rng) -> bytes | np.ndarray:
    if name == "jpeg_q60":
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 60])
        return buf.tobytes()
    if name == "jpeg_q85":
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes()
    if name == "noise_sigma2":
        out = np.clip(bgr.astype(np.float32) + rng.normal(0, 2.0, bgr.shape), 0, 255)
        return out.astype(np.uint8)
    if name == "noise_sigma5":
        out = np.clip(bgr.astype(np.float32) + rng.normal(0, 5.0, bgr.shape), 0, 255)
        return out.astype(np.uint8)
    if name == "blur_sigma0.8":
        return cv2.GaussianBlur(bgr, (0, 0), 0.8)
    if name == "blur_sigma1.6":
        return cv2.GaussianBlur(bgr, (0, 0), 1.6)
    if name == "scale_0.7":
        h, w = bgr.shape[:2]
        small = cv2.resize(bgr, (max(2, int(w * 0.7)), max(2, int(h * 0.7))),
                           interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    if name == "crop_5pct":
        h, w = bgr.shape[:2]
        m = int(round(0.05 * min(h, w)))
        crop = bgr[m:h - m, m:w - m]
        return cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR)
    raise ValueError(name)


# --------------------------------------------------------------------------
# statistics helpers
# --------------------------------------------------------------------------
def circ_sd_mod180(values_deg) -> float | None:
    """Circular standard deviation of an angle defined modulo 180 deg."""
    v = np.asarray([x for x in values_deg if x is not None], dtype=float)
    if len(v) < 2:
        return None
    a = np.radians(v) * 2.0
    Rbar = abs(np.mean(np.exp(1j * a)))
    Rbar = min(1.0, max(1e-12, Rbar))
    return float(np.degrees(math.sqrt(-2.0 * math.log(Rbar)) / 2.0))


def circ_diff_mod180(a: float, b: float) -> float:
    return g.fold180_deg(a - b)


def summarize(vals) -> dict:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "median": round(float(np.median(v)), 3),
            "mean": round(float(v.mean()), 3), "min": round(float(v.min()), 3),
            "max": round(float(v.max()), 3),
            "p90": round(float(np.percentile(v, 90)), 3)}


# --------------------------------------------------------------------------
# probe (stage-1) comparison
# --------------------------------------------------------------------------
def load_probe_reference() -> dict:
    if not PROBE_REPORT.exists():
        return {}
    rep = json.loads(PROBE_REPORT.read_text(encoding="utf-8"))
    out = {}
    for im in rep.get("images", []):
        m = im.get("manhattan", {})
        if not m.get("ok") or m.get("f_px") is None or m.get("delta_horizon_px") is None:
            continue
        W = im["proc_w"]
        cx = W / 2.0
        f = m["f_px"]
        delta = m["delta_horizon_px"]
        f_eff = math.hypot(f, delta)
        psis = []
        for vp in (m.get("vp1"), m.get("vp2")):
            if vp is None:
                continue
            psis.append(g.fold180_deg(math.degrees(math.atan2(vp[0] - cx, f_eff)) - 90.0))
        out[im["name"]] = {"psi_candidates": psis, "f_px": f,
                           "f_over_w": m.get("f_over_W"),
                           "pitch_deg": m.get("pitch_deg"), "W": W,
                           "probe_psi_rel_deg": m.get("psi_rel1_deg")}
    return out


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------
def run_image(path: Path, raw_bytes: bytes, bgr: np.ndarray, rng, probe: dict) -> dict:
    t_all0 = time.perf_counter()
    base = E.estimate_wall_angle(raw_bytes, mode="B", return_debug=True)
    rec = {
        "name": path.name,
        "w": int(bgr.shape[1]), "h": int(bgr.shape[0]),
        "base": {
            "available": base.available, "reason": base.reason, "mode": base.mode,
            "psi_deg": base.psi_deg, "psi_ambiguous": base.psi_ambiguous,
            "facing": base.facing, "usable_for_turning": base.usable_for_turning,
            "confidence": round(base.confidence, 4),
            "strict_usable": base.strict_usable,
            "sigma_psi_deg": base.sigma_psi_deg,
            "sigma_f_over_f": base.sigma_f_over_f,
            "f_px": base.f_px, "f_over_w": base.f_over_w, "pitch_deg": base.pitch_deg,
            "n_lines_total": base.n_lines_total,
            "n_lines_structural": base.n_lines_structural,
            "n_lines_ge5pct": (base.debug.get("n_lines_ge", {}) or {}).get("0.05"),
            "n_lines_ge8pct": (base.debug.get("n_lines_ge", {}) or {}).get("0.08"),
            "n_families": base.n_families,
            "n_inliers": list(base.n_inliers),
            "coverage": base.coverage,
            "consistency_deg": base.consistency_deg,
            "latency_ms": base.latency_ms,
            "vps": [[round(v[0], 2), round(v[1], 2)] if v else None for v in base.vps],
            "n_vp_candidates": base.debug.get("n_vp_candidates"),
            "pitch_source": base.debug.get("pitch_source"),
            "solver": (base.debug.get("solver") if isinstance(base.debug, dict)
                       else None),
            "solver_degraded": base.solver_degraded,
            "reference_rule": (base.debug.get("reference_rule")
                               if isinstance(base.debug, dict) else None),
        },
        "variants": [],
    }
    # stability runs
    psis = []
    if base.available and base.psi_deg is not None:
        psis.append(base.psi_deg)
    fws = []
    if base.available and base.f_over_w is not None:
        fws.append(base.f_over_w)
    for vname in VARIANT_NAMES:
        img_v = perturb(bgr, vname, rng)
        t0 = time.perf_counter()
        r = E.estimate_wall_angle(img_v, mode="B")
        dt = 1000.0 * (time.perf_counter() - t0)
        v = {"name": vname, "available": r.available, "reason": r.reason,
             "psi_deg": r.psi_deg, "psi_ambiguous": r.psi_ambiguous,
             "f_over_w": r.f_over_w, "sigma_psi_deg": r.sigma_psi_deg,
             "latency_ms": round(dt, 2)}
        rec["variants"].append(v)
        if r.available and r.psi_deg is not None:
            psis.append(r.psi_deg)
        if r.available and r.f_over_w is not None:
            fws.append(r.f_over_w)
    # D28: a variant is a "flip" when its psi departs from the baseline by > 15 deg
    base_psi = base.psi_deg if (base.available and base.psi_deg is not None) else None
    flip = []
    for v in rec["variants"]:
        if base_psi is not None and v["available"] and v["psi_deg"] is not None:
            dv = abs(circ_diff_mod180(v["psi_deg"], base_psi))
            if dv > 15.0:
                flip.append({"variant": v["name"], "psi_deg": v["psi_deg"],
                             "delta_deg": round(dv, 3)})
    rec["stability"] = {
        "n_runs": 1 + len(VARIANT_NAMES),
        "n_runs_with_result": len(psis),
        "psi_circ_sd_mod180_deg": (round(circ_sd_mod180(psis), 3)
                                   if circ_sd_mod180(psis) is not None else None),
        "f_over_w_sd": (round(float(np.std(fws, ddof=1)), 4) if len(fws) > 1 else None),
        "variant_solve_rate": round(sum(1 for v in rec["variants"] if v["available"])
                                    / len(VARIANT_NAMES), 3),
        "flip_count_gt15deg": len(flip),
        "flip_samples": flip,
        "base_psi_deg": base_psi,
    }
    # mode-A wiring check: external focal length + pitch (D25 bench will do this with
    # exact values).  Uses the probe's self-calibrated f and its pitch estimate as a
    # stand-in so the mode-A code path is exercised on real photos end to end.
    rec["mode_a_check"] = None
    pr = probe.get(path.name)
    if pr and pr.get("f_px") and pr.get("pitch_deg") is not None:
        try:
            ra = E.estimate_wall_angle(raw_bytes, mode="A", f_px=pr["f_px"],
                                       pitch_deg=pr["pitch_deg"])
            chk = {"available": ra.available, "reason": ra.reason,
                   "psi_deg": ra.psi_deg, "f_over_w": ra.f_over_w,
                   "latency_ms": ra.latency_ms,
                   "delta_psi_vs_mode_b_deg": (round(circ_diff_mod180(
                       ra.psi_deg, base.psi_deg), 3)
                       if (ra.available and ra.psi_deg is not None
                           and base.available and base.psi_deg is not None) else None)}
            # sensitivity of the mode-A path to a wrong focal length (D25 relevance)
            f95 = E.estimate_wall_angle(raw_bytes, mode="A",
                                        f_px=pr["f_px"] * 0.95,
                                        pitch_deg=pr["pitch_deg"])
            f105 = E.estimate_wall_angle(raw_bytes, mode="A",
                                         f_px=pr["f_px"] * 1.05,
                                         pitch_deg=pr["pitch_deg"])
            chk["delta_psi_f_minus5pct_deg"] = (
                round(circ_diff_mod180(f95.psi_deg, ra.psi_deg), 3)
                if f95.available and f95.psi_deg is not None
                and ra.available and ra.psi_deg is not None else None)
            chk["delta_psi_f_plus5pct_deg"] = (
                round(circ_diff_mod180(f105.psi_deg, ra.psi_deg), 3)
                if f105.available and f105.psi_deg is not None
                and ra.available and ra.psi_deg is not None else None)
            rec["mode_a_check"] = chk
        except Exception as exc:  # noqa: BLE001
            rec["mode_a_check"] = {"error": "%s: %s" % (type(exc).__name__, exc)}

    # stage-1 probe comparison (family-matched: min over the probe's two D17 psi)
    cmp = None
    if pr and base.available and base.psi_deg is not None and pr["psi_candidates"]:
        diffs = [abs(circ_diff_mod180(base.psi_deg, p)) for p in pr["psi_candidates"]]
        best = int(np.argmin(diffs))
        cmp = {"probe_psi_candidates_deg": [round(p, 3) for p in pr["psi_candidates"]],
               "delta_psi_deg": round(float(diffs[best]), 3),
               "matched_probe_family": best,
               "probe_f_over_w": pr["f_over_w"],
               "f_over_w_delta": (round(base.f_over_w - pr["f_over_w"], 4)
                                  if base.f_over_w is not None and pr["f_over_w"] else None)}
    rec["probe_comparison"] = cmp

    # solver-path check: with 80 VP candidates the pair space (3160) exceeds the
    # exhaustive limit, so the fixed-seed RANSAC path runs.  Comparing it with the
    # default exhaustive run shows the two paths agree and documents that RANSAC is
    # a scalability fallback, not a different result.
    try:
        import dataclasses as _dc
        cfg_ransac = _dc.replace(E.DEFAULT_CONFIG, max_candidates=80)
        rr = E.estimate_wall_angle(raw_bytes, mode="B", config=cfg_ransac,
                                   return_debug=True)
        delta = (round(circ_diff_mod180(rr.psi_deg, base.psi_deg), 3)
                 if (rr.available and rr.psi_deg is not None
                     and base.available and base.psi_deg is not None) else None)
        rec["solver_check"] = {
            "available": rr.available, "reason": rr.reason, "psi_deg": rr.psi_deg,
            "solver_debug": (rr.debug.get("solver") if isinstance(rr.debug, dict)
                             else None),
            "solver_degraded": rr.solver_degraded,
            "delta_psi_vs_default_deg": delta,
            # D27 agreement definition: |delta psi| <= 1 deg -> the two solver paths
            # produced the same answer for practical purposes
            "agrees": (delta is not None and abs(delta) <= 1.0)}
    except Exception as exc:  # noqa: BLE001
        rec["solver_check"] = {"error": "%s: %s" % (type(exc).__name__, exc)}

    rec["wall_clock_ms"] = round(1000.0 * (time.perf_counter() - t_all0), 1)
    return rec


def main() -> int:
    t_start = time.perf_counter()
    rng = np.random.default_rng(SEED)
    files = sorted([p for p in SRC.iterdir() if p.suffix.lower() in IMG_EXT])
    probe = load_probe_reference()
    report = {
        "script": "plugins/visual_angle/bench_real.py",
        "run_command": "myenv/bin/python plugins/visual_angle/bench_real.py",
        "seed": SEED,
        "source": str(SRC),
        "n_images": len(files),
        "data_source_label": "REAL_PHOTOS (gallery) -- no ground-truth yaw, no EXIF "
                              "focal length; absolute accuracy NOT claimed here "
                              "(stage 4 = ReplicaCAD bench, D25)",
        "angle_definition": "D17/D24: psi=atan2(n x h, n.h) folded to (-90,90]; "
                            "psi_ambiguous / facing reported separately",
        "config": {k: getattr(E.DEFAULT_CONFIG, k)
                   for k in E.DEFAULT_CONFIG.__dataclass_fields__},
        "strict_thresholds": {"coverage": STRICT_COVERAGE,
                              "sigma_psi_deg": STRICT_SIGMA_PSI_DEG,
                              "sigma_f_over_f": STRICT_SIGMA_F_OVER_F},
        "images": [],
    }
    text: list[str] = []

    def say(s=""):
        text.append(s)

    say("bench_real.py -- stage-3 estimator on 20 gallery photos (REAL, no GT)")
    say("run: myenv/bin/python plugins/visual_angle/bench_real.py   seed=%d" % SEED)
    say("D24: psi folded (-90,90]; psi_ambiguous / facing reported separately")
    say("absolute accuracy NOT claimed here (no GT, f self-calibrated; stage 4 = ReplicaCAD)")
    say()

    for path in files:
        raw = path.read_bytes()
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            report["images"].append({"name": path.name, "error": "decode failed"})
            continue
        try:
            rec = run_image(path, raw, bgr, rng, probe)
        except Exception as exc:  # noqa: BLE001 -- a crash on one photo must not stop the bench
            report["images"].append({"name": path.name,
                                     "error": "%s: %s" % (type(exc).__name__, exc)})
            continue
        report["images"].append(rec)
        b = rec["base"]
        if b["available"]:
            vis = E.draw_debug_overlay(raw, E.estimate_wall_angle(raw, mode="B"))
            cv2.imwrite(str(OVER / (path.stem + ".jpg")), vis,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        say("%-18s %4dx%-4d avail=%-5s reason=%-22s nseg=%4s nstr=%3s >=5%%=%3s "
            "fam=%d n1=%2s n2=%2s psi=%7s amb=%-5s facing=%-5s conf=%4s sig=%6s "
            "cov=%5s cons=%5s strict=%-5s stab=%5s %6s ms"
            % (rec["name"], rec["w"], rec["h"], b["available"], b["reason"],
               b["n_lines_total"], b["n_lines_structural"], b["n_lines_ge5pct"],
               b["n_families"],
               (b["n_inliers"][0] if len(b["n_inliers"]) > 0 else "-"),
               (b["n_inliers"][1] if len(b["n_inliers"]) > 1 else "-"),
               ("%.2f" % b["psi_deg"]) if b["psi_deg"] is not None else "None",
               b["psi_ambiguous"], b["facing"], b["confidence"], b["sigma_psi_deg"],
               b["coverage"], b["consistency_deg"], b["strict_usable"],
               rec["stability"]["psi_circ_sd_mod180_deg"], b["latency_ms"]))

    # ------------------------------------------------------------- aggregates
    imgs = [r for r in report["images"] if "base" in r]
    n = max(1, len(report["images"]))
    avail = [r for r in imgs if r["base"]["available"]]
    strict = [r for r in imgs if r["base"]["strict_usable"]]
    reasons: dict = {}
    for r in imgs:
        reasons[r["base"]["reason"]] = reasons.get(r["base"]["reason"], 0) + 1
    cons = [r["base"]["consistency_deg"] for r in avail
            if r["base"]["consistency_deg"] is not None]
    stab = [r["stability"]["psi_circ_sd_mod180_deg"] for r in imgs
            if r["stability"]["psi_circ_sd_mod180_deg"] is not None]
    solve_rate = [r["stability"]["variant_solve_rate"] for r in imgs]
    sig = [r["base"]["sigma_psi_deg"] for r in avail
           if r["base"]["sigma_psi_deg"] is not None]
    conf = [r["base"]["confidence"] for r in avail]
    lat = [r["base"]["latency_ms"] for r in imgs]
    cmps = [r["probe_comparison"]["delta_psi_deg"] for r in imgs
            if r.get("probe_comparison")]
    fdel = [r["probe_comparison"]["f_over_w_delta"] for r in imgs
            if r.get("probe_comparison") and
            r["probe_comparison"]["f_over_w_delta"] is not None]
    # stability disaggregated by availability
    stab_fail = [r["stability"]["psi_circ_sd_mod180_deg"] for r in imgs
                 if r["base"]["available"] and
                 r["stability"]["psi_circ_sd_mod180_deg"] is not None]
    sc = [r["solver_check"] for r in imgs if r.get("solver_check")]
    sc_av = [x for x in sc if x.get("available")]
    sc_delta = [x["delta_psi_vs_default_deg"] for x in sc_av
                if x.get("delta_psi_vs_default_deg") is not None]
    sc_cmp = [x for x in sc_av if x.get("delta_psi_vs_default_deg") is not None]
    sc_agree = sum(1 for x in sc_cmp if x.get("agrees"))
    sc_disagree = [{"name": r["name"],
                    "exhaustive_psi_deg": r["base"]["psi_deg"],
                    "ransac_psi_deg": r["solver_check"]["psi_deg"],
                    "delta_psi_deg": r["solver_check"]["delta_psi_vs_default_deg"]}
                   for r in imgs
                   if r.get("solver_check", {}).get("delta_psi_vs_default_deg")
                   is not None and not r["solver_check"].get("agrees")]
    ma = [r["mode_a_check"] for r in imgs if r.get("mode_a_check")]
    ma_av = [x for x in ma if x.get("available")]
    ma_delta = [x["delta_psi_vs_mode_b_deg"] for x in ma_av
                if x.get("delta_psi_vs_mode_b_deg") is not None]
    ma_f95 = [x["delta_psi_f_minus5pct_deg"] for x in ma_av
              if x.get("delta_psi_f_minus5pct_deg") is not None]
    ma_f105 = [x["delta_psi_f_plus5pct_deg"] for x in ma_av
               if x.get("delta_psi_f_plus5pct_deg") is not None]
    agg = {
        "n_images": len(report["images"]),
        "available": len(avail), "available_rate": round(len(avail) / n, 3),
        "strict_usable": len(strict), "strict_usable_rate": round(len(strict) / n, 3),
        "usable_not_strict": len(avail) - len(strict),
        "usable_not_strict_rate": round((len(avail) - len(strict)) / n, 3),
        "reasons": reasons,
        "two_family_confirmed": sum(1 for r in avail if r["base"]["n_families"] >= 2),
        "psi_ambiguous_true": sum(1 for r in avail if r["base"]["psi_ambiguous"]),
        "facing_wall": sum(1 for r in avail if r["base"]["facing"] == "wall"),
        "consistency_deg": summarize(cons),
        "psi_circ_sd_mod180_deg": summarize(stab),
        "psi_circ_sd_available_only": summarize(stab_fail),
        "stability_flip_frames_gt15deg": sum(
            r["stability"].get("flip_count_gt15deg", 0) for r in imgs),
        "stability_flip_images": [
            {"name": r["name"],
             "flip_count": r["stability"].get("flip_count_gt15deg", 0),
             "samples": r["stability"].get("flip_samples", [])}
            for r in imgs if r["stability"].get("flip_count_gt15deg", 0) > 0],
        "variant_solve_rate": summarize(solve_rate),
        "sigma_psi_deg": summarize(sig),
        "confidence": summarize(conf),
        "latency_ms": summarize(lat),
        "n_lines_total": summarize([r["base"]["n_lines_total"] for r in imgs]),
        "n_lines_ge5pct": summarize([r["base"]["n_lines_ge5pct"] for r in imgs
                                     if r["base"]["n_lines_ge5pct"] is not None]),
        "probe_delta_psi_deg": summarize(cmps),
        "probe_f_over_w_delta": summarize(fdel),
        "solver_check_n": len(sc),
        "solver_check_available": len(sc_av),
        "solver_check_delta_psi_deg": summarize(sc_delta),
        "solver_agreement_n": int(len(sc_cmp)),
        "solver_agreement_count": int(sc_agree),
        "solver_agreement_rate": (round(sc_agree / len(sc_cmp), 3)
                                  if sc_cmp else None),
        "solver_disagreements": sc_disagree,
        "solver_degraded_frames_default_config": sum(
            1 for r in imgs if r["base"].get("solver_degraded")),
        "mode_a_check_n": len(ma),
        "mode_a_check_available": len(ma_av),
        "mode_a_vs_mode_b_delta_psi_deg": summarize(ma_delta),
        "mode_a_f_minus5pct_delta_psi_deg": summarize(ma_f95),
        "mode_a_f_plus5pct_delta_psi_deg": summarize(ma_f105),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    report["aggregate"] = agg
    (OUT / "bench_real_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    say()
    say("== aggregate ==")
    for k, v in agg.items():
        if k in ("reasons",):
            continue
        say("  %-26s %s" % (k, v))
    say("  reasons                    %s" % reasons)
    say()
    say("NOTE: REAL photos, no ground-truth yaw, no EXIF focal length.  This benchmark"
        " measures usability / self-consistency / stability / uncertainty only.")
    say("      Absolute angle accuracy is measured in stage 4 with the ReplicaCAD bench"
        " (D25); two tables must never be mixed.")
    say("elapsed %.1f s" % agg["elapsed_s"])
    (OUT / "bench_real_report.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
