"""04_sensitivity_and_summary.py -- sensitivity analysis, synthetic-GT statistics and
the per-image summary table that DESIGN.md quotes.

Reads the JSON written by probe 02 (usability / self-calibration / stability) and
probe 03 (synthetic-yaw GT) and adds:

  A. focal-length sensitivity: what a wrong f does to the recovered angle
     (mode-B self-calibration error, or mode-A calibration error).  Measured on the
     19 solved photos + the analytic derivative.
  B. principal-point sensitivity: what assuming the principal point is exactly the
     image centre costs, and what shifting it does to the self-calibrated f and to
     the angle.
  C. angle-only uncertainty for mode A (f known): sigma(psi) from the VP covariance
     with the sigma(f) term removed -- this is the number the Go2 case would see.
  D. synthetic-GT statistics: fraction of runs inside 2 deg / 5 deg, fraction of
     catastrophic flips (> 15 deg), for the segment-domain and image-domain tests.
  E. whether the score margin (best VP pair vs best non-overlapping pair) predicts a
     large GT error -- a candidate confidence signal.
  F. the per-image table for DESIGN.md.

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/visual_angle/probe/04_sensitivity_and_summary.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out"
D2 = json.loads((OUT / "02_real_photo_probe.json").read_text(encoding="utf-8"))
D3 = json.loads((OUT / "03_homography_gt.json").read_text(encoding="utf-8"))


def fold_half90(a):
    a = math.fmod(a, math.pi / 2.0)
    if a > math.pi / 4.0:
        a -= math.pi / 2.0
    if a < -math.pi / 4.0:
        a += math.pi / 2.0
    return a


def wrap_pi(a):
    a = math.fmod(a + math.pi, 2.0 * math.pi)
    if a <= 0.0:
        a += 2.0 * math.pi
    return a - math.pi


def psi_from(u, cx, f_eff):
    return math.degrees(fold_half90(math.atan2(u - cx, f_eff)))


def main():
    text = []
    rep = {"probe": "04_sensitivity_and_summary",
           "sources": ["02_real_photo_probe.json", "03_homography_gt.json"]}

    def say(s=""):
        text.append(s)

    # ------------------------------------------------------------------ gather
    used = []          # images with a solved Manhattan pair
    for im in D2["images"]:
        m = im.get("manhattan", {})
        if not m.get("ok"):
            continue
        f = m["f_px"]
        cx, cy = im["proc_w"] / 2.0, im["proc_h"] / 2.0
        delta = m["delta_horizon_px"]
        f_eff = math.sqrt(f * f + delta * delta)
        used.append({
            "name": im["name"], "W": im["proc_w"], "H": im["proc_h"],
            "n_seg": im.get("n_seg"), "n_ge5": im.get("n_seg_ge_0.050diag"),
            "n_ge8": im.get("n_seg_ge_0.080diag"),
            "f_px": f, "f_over_W": m["f_over_W"], "cx": cx, "cy": cy,
            "u1": m["vp1"][0], "v1": m["vp1"][1],
            "u2": m["vp2"][0], "v2": m["vp2"][1],
            "delta": delta, "f_eff": f_eff,
            "psi": m["psi_rel1_deg"], "pitch": m["pitch_deg"],
            "sigma_psi_selfcal": m["sigma_psi1_deg"],
            "sigma_u1": m.get("sigma_u1_px"), "sigma_u2": m.get("sigma_u2_px"),
            "coverage": m["coverage"], "margin": m.get("score_margin"),
            "usable": m.get("usable"),
            "psi_sd_stability": im.get("stability", {}).get("psi_rel_deg_sd"),
            "f_sd_stability": im.get("stability", {}).get("f_over_W_sd"),
            "n_variants_ok": im.get("stability", {}).get("n_runs_with_result"),
        })

    # ------------------------------------------------- A. focal-length sensitivity
    say("A. focal-length sensitivity: angle error if f is off by a factor k")
    say("   psi = atan((u-cx)/f_eff), f_eff = sqrt(f^2+Delta^2); dpsi/df = -du/(f_eff^2+du^2)")
    sens = {}
    for k in (0.9, 0.95, 1.05, 1.1):
        diffs = []
        for s in used:
            du1 = s["u1"] - s["cx"]
            psi0 = psi_from(s["u1"], s["cx"], s["f_eff"])
            psi1 = psi_from(s["u1"], s["cx"], s["f_eff"] * k)
            diffs.append(math.degrees(fold_half90(math.radians(psi1 - psi0))))
        a = np.asarray(diffs, dtype=float)
        sens["f_x_%.2f" % k] = {"median_abs_deg": round(float(np.median(np.abs(a))), 3),
                                "max_abs_deg": round(float(np.abs(a).max()), 3),
                                "mean_signed_deg": round(float(a.mean()), 3)}
        say("   f x %.2f : |dpsi| median %6.3f deg, max %6.3f deg, mean signed %+7.3f deg"
            % (k, sens["f_x_%.2f" % k]["median_abs_deg"], sens["f_x_%.2f" % k]["max_abs_deg"],
               sens["f_x_%.2f" % k]["mean_signed_deg"]))
    rep["focal_sensitivity"] = sens
    # analytic derivative at each photo's own geometry
    ana = []
    for s in used:
        du = abs(s["u1"] - s["cx"])
        dpsi_df = -du / (s["f_eff"] ** 2 + du ** 2)      # rad per px
        ana.append(abs(dpsi_df * 0.1 * s["f_px"]) * 180.0 / math.pi)
    ana = np.asarray(ana)
    rep["focal_sensitivity"]["analytic_10pct_median_deg"] = round(float(np.median(ana)), 3)
    rep["focal_sensitivity"]["analytic_10pct_max_deg"] = round(float(ana.max()), 3)
    say("   analytic |dpsi| for +-10%% f error: median %.3f deg, max %.3f deg"
        % (np.median(ana), ana.max()))
    say()

    # ------------------------------------------- B. principal-point sensitivity
    say("B. principal-point sensitivity (VP coordinates held fixed, f re-solved from")
    say("   orthogonality with the shifted centre; psi re-evaluated with the new f)")
    pp = {}
    for frac in (0.01, 0.02, 0.05):
        row = {}
        for axis in ("cx", "cy"):
            for sign in (+1, -1):
                df_f = []
                dpsi = []
                for s in used:
                    d = sign * frac * (s["W"] if axis == "cx" else s["H"])
                    cx = s["cx"] + (d if axis == "cx" else 0.0)
                    cy = s["cy"] + (d if axis == "cy" else 0.0)
                    du1, dv1 = s["u1"] - cx, s["v1"] - cy
                    du2, dv2 = s["u2"] - cx, s["v2"] - cy
                    f2 = -(du1 * du2 + dv1 * dv2)
                    if f2 <= 0:
                        continue
                    f_new = math.sqrt(f2)
                    delta_new = 0.5 * (dv1 + dv2)
                    f_eff_new = math.sqrt(f_new * f_new + delta_new * delta_new)
                    psi_new = psi_from(s["u1"], cx, f_eff_new)
                    psi_old = s["psi"]
                    dpsi.append(math.degrees(fold_half90(
                        math.radians(psi_new - psi_old))))
                    df_f.append(f_new / s["f_px"] - 1.0)
                a = np.asarray(dpsi)
                b = np.asarray(df_f)
                row["%s%+d%%" % (axis, int(sign * frac * 100))] = {
                    "dpsi_median_abs_deg": round(float(np.median(np.abs(a))), 3) if len(a) else None,
                    "dpsi_max_abs_deg": round(float(np.abs(a).max()), 3) if len(a) else None,
                    "df_over_f_median": round(float(np.median(b)), 4) if len(b) else None,
                    "n": int(len(a))}
        pp["shift_%d%%" % int(frac * 100)] = row
    for frac_key, row in pp.items():
        for k, v in row.items():
            say("   %-6s %-8s  dpsi median %6.3f deg, max %6.3f deg,  df/f median %+7.4f"
                % (frac_key, k, v["dpsi_median_abs_deg"] or float("nan"),
                   v["dpsi_max_abs_deg"] or float("nan"),
                   v["df_over_f_median"] if v["df_over_f_median"] is not None else float("nan")))
    rep["principal_point_sensitivity"] = pp
    say("   note: both effects are combined here -- a centre shift changes f AND the angle")
    say()

    # ------------------------------------------------ C. mode-A angle uncertainty
    say("C. mode-A (f known) angle uncertainty from the VP covariance only")
    say("   sigma_psi = sigma_u * f_eff / (f_eff^2 + du^2)   [no sigma(f) term]")
    sig_a = []
    for s in used:
        if s["sigma_u1"] is None:
            continue
        du = s["u1"] - s["cx"]
        sig = s["sigma_u1"] * s["f_eff"] / (s["f_eff"] ** 2 + du ** 2)
        sig_a.append(math.degrees(sig))
        s["sigma_psi_modeA"] = round(math.degrees(sig), 3)
    sig_a = np.asarray(sig_a)
    rep["mode_a_sigma_psi_deg"] = {
        "n": int(len(sig_a)), "median": round(float(np.median(sig_a)), 3),
        "min": round(float(sig_a.min()), 3), "max": round(float(sig_a.max()), 3)}
    say("   n=%d  median %.3f deg, min %.3f deg, max %.3f deg (per frame)"
        % (len(sig_a), np.median(sig_a), sig_a.min(), sig_a.max()))
    sig_px = np.asarray([m["sigma_px1"] for m in
                        [im.get("manhattan", {}) for im in D2["images"]]
                        if m.get("ok") and m.get("sigma_px1") is not None])
    rep["segment_residual_sigma_px"] = {
        "n": int(len(sig_px)), "median": round(float(np.median(sig_px)), 4),
        "min": round(float(sig_px.min()), 4), "max": round(float(sig_px.max()), 4)}
    say("   segment-fit residual sigma_px (inliers, weighted): median %.4f px,"
        " min %.4f, max %.4f (n=%d)"
        % (np.median(sig_px), sig_px.min(), sig_px.max(), len(sig_px)))
    sc = np.asarray([s["sigma_psi_selfcal"] for s in used if s["sigma_psi_selfcal"] is not None])
    rep["mode_b_sigma_psi_deg"] = {"n": int(len(sc)),
                                   "median": round(float(np.median(sc)), 3),
                                   "max": round(float(sc.max()), 3)}
    say("   for comparison, mode-B sigma_psi (including sigma_f from VP-pair spread):"
        " median %.3f deg, max %.3f deg (n=%d)"
        % (np.median(sc), sc.max(), len(sc)))
    say()

    # ------------------------------------------------- D. synthetic-GT statistics
    say("D. synthetic-yaw GT: distribution of |angle error| (no absolute GT; labels are")
    say("   exact only relative to the estimator's own camera model K(f_hat))")
    gt = {"segment_domain": {}, "image_domain": {}}
    pooled = {"segment_domain": [], "image_domain": []}
    for dom_key, dom in (("segment_domain", "segment_domain"),
                         ("image_domain", "image_domain")):
        for th in D3["thetas_deg"]:
            errs = []
            for im in D3["images"]:
                for r in im.get("runs", []):
                    if r["theta_deg"] != th:
                        continue
                    key = "seg" if dom_key == "segment_domain" else "img"
                    if key in r:
                        errs.append(r[key]["err_deg"])
            if not errs:
                continue
            a = np.abs(np.asarray(errs, dtype=float))
            gt[dom_key]["theta_%+d" % th] = {
                "n": int(len(a)),
                "median_abs_deg": round(float(np.median(a)), 3),
                "p90_abs_deg": round(float(np.percentile(a, 90)), 3),
                "max_abs_deg": round(float(a.max()), 3),
                "frac_le_2deg": round(float(np.mean(a <= 2.0)), 3),
                "frac_le_5deg": round(float(np.mean(a <= 5.0)), 3),
                "frac_gt_15deg": round(float(np.mean(a > 15.0)), 3)}
            pooled[dom_key].extend((th, float(v)) for v in a.tolist())

        def _stats(vals):
            v = np.abs(np.asarray(vals, dtype=float))
            if len(v) == 0:
                return {"n": 0}
            return {"n": int(len(v)),
                    "median_abs_deg": round(float(np.median(v)), 3),
                    "p90_abs_deg": round(float(np.percentile(v, 90)), 3),
                    "max_abs_deg": round(float(v.max()), 3),
                    "frac_le_2deg": round(float(np.mean(v <= 2.0)), 3),
                    "frac_le_5deg": round(float(np.mean(v <= 5.0)), 3),
                    "frac_gt_15deg": round(float(np.mean(v > 15.0)), 3)}

        # D20: theta=0 is the identity homography -- the image is unchanged and the
        # error is zero by construction, so it must be shown separately and never
        # mixed into the headline statistic.
        all_vals = [v for _th, v in pooled[dom_key]]
        no_id_vals = [v for th, v in pooled[dom_key] if th != 0.0]
        gt[dom_key]["pooled"] = _stats(all_vals)
        gt[dom_key]["pooled_excluding_identity"] = _stats(no_id_vals)
        gt[dom_key]["identity_theta_note"] = (
            "theta=0 是恒等单应变换，图像未变、误差必然为 0；D20 要求单列或剔除")
    rep["synthetic_gt"] = gt
    for dom_key in ("segment_domain", "image_domain"):
        say("   [%s]" % dom_key)
        for key in (["theta_%+d" % th for th in D3["thetas_deg"]]
                    + ["pooled", "pooled_excluding_identity"]):
            v = gt[dom_key].get(key)
            if not v:
                continue
            say("     %-10s n=%3d  median %6.3f  p90 %7.3f  max %7.3f  "
                "<=2deg %5.1f%%  <=5deg %5.1f%%  >15deg %5.1f%%"
                % (key, v["n"], v["median_abs_deg"], v["p90_abs_deg"], v["max_abs_deg"],
                   100 * v["frac_le_2deg"], 100 * v["frac_le_5deg"],
                   100 * v["frac_gt_15deg"]))
    say()

    # ------------------------------------------ E. does the margin predict failure?
    say("E. does the score margin (best VP pair / best disjoint pair) predict a large")
    say("   synthetic-GT error?  max |segment-domain err| over the synthetic thetas")
    per_img = []
    for s in used:
        errs = []
        for im in D3["images"]:
            if im["name"] != s["name"]:
                continue
            for r in im.get("runs", []):
                if "seg" in r:
                    errs.append(abs(r["seg"]["err_deg"]))
        s["gt_max_abs_deg"] = round(max(errs), 3) if errs else None
        s["gt_median_abs_deg"] = round(float(np.median(errs)), 3) if errs else None
        per_img.append(s)
    rows = [s for s in per_img if s["margin"] is not None and s["gt_max_abs_deg"] is not None]
    rows.sort(key=lambda s: s["margin"])
    say("   %-18s %7s %10s %10s" % ("image", "margin", "GT_median", "GT_max"))
    for s in rows:
        say("   %-18s %7.3f %10.3f %10.3f"
            % (s["name"], s["margin"], s["gt_median_abs_deg"], s["gt_max_abs_deg"]))
    if rows:
        margins = np.asarray([s["margin"] for s in rows])
        med = np.median(margins)
        low = [s["gt_max_abs_deg"] for s in rows if s["margin"] <= med]
        high = [s["gt_max_abs_deg"] for s in rows if s["margin"] > med]
        rep["margin_vs_gt_error"] = {
            "n": len(rows),
            "median_margin": round(float(med), 3),
            "low_margin_group": {"n": len(low), "gt_max_median_deg": round(float(np.median(low)), 3)},
            "high_margin_group": {"n": len(high), "gt_max_median_deg": round(float(np.median(high)), 3)}}
        say("   split at the median margin %.3f: low-margin group GT max median %.2f deg,"
            " high-margin group %.2f deg"
            % (med, np.median(low), np.median(high)))
    say()

    # ----------------------------------------------------------- F. summary table
    say("F. per-image summary (probe estimator; see DESIGN.md for caveats)")
    say("%-18s %5s %5s %5s %4s %7s %6s %7s %7s %6s %6s %7s %7s %6s %6s"
        % ("image", "nseg", ">=5%", ">=8%", "2dir", "f_px", "f/W", "psi", "pitch",
           "cov", "margin", "sig_sc", "sig_A", "psi_sd", "usable"))
    table = []
    for s in per_img:
        table.append({
            "name": s["name"], "n_seg": s["n_seg"], "n_ge5": s["n_ge5"],
            "n_ge8": s["n_ge8"], "two_dir_ok": True, "f_px": s["f_px"],
            "f_over_W": s["f_over_W"], "psi_rel_deg": s["psi"],
            "pitch_deg": s["pitch"], "coverage": s["coverage"],
            "score_margin": s["margin"], "sigma_psi_selfcal_deg": s["sigma_psi_selfcal"],
            "sigma_psi_modeA_deg": s.get("sigma_psi_modeA"),
            "psi_sd_stability_deg": s["psi_sd_stability"],
            "gt_median_abs_deg": s["gt_median_abs_deg"],
            "gt_max_abs_deg": s["gt_max_abs_deg"],
            "usable": s["usable"]})
        say("%-18s %5d %5d %5d %4s %7.1f %6.3f %7.2f %7.2f %6.2f %6s %7.2f %7.2f %6s %6s"
            % (s["name"], s["n_seg"], s["n_ge5"], s["n_ge8"], "yes", s["f_px"],
               s["f_over_W"], s["psi"], s["pitch"] if s["pitch"] is not None else float("nan"),
               s["coverage"], ("%.2f" % s["margin"]) if s["margin"] is not None else "n/a",
               s["sigma_psi_selfcal"] if s["sigma_psi_selfcal"] is not None else float("nan"),
               s.get("sigma_psi_modeA") or float("nan"),
               ("%.2f" % s["psi_sd_stability"]) if s["psi_sd_stability"] is not None else "n/a",
               str(s["usable"])))
    unsolved = [im["name"] for im in D2["images"] if not im.get("manhattan", {}).get("ok")]
    say()
    say("images without a two-direction solution: %s" % (", ".join(unsolved) or "none"))
    say()
    say("HEADLINE NUMBERS")
    agg = D2["aggregate"]
    say("  line support   : LSD segments/image median %.0f (min %d, max %d);"
        " >=5%% of diagonal median %.0f (min %d), >=8%% median %.0f (min %d)"
        % (agg["n_seg"]["median"], agg["n_seg"]["min"], agg["n_seg"]["max"],
           agg["n_seg_ge_0.050diag"]["median"], agg["n_seg_ge_0.050diag"]["min"],
           agg["n_seg_ge_0.080diag"]["median"], agg["n_seg_ge_0.080diag"]["min"]))
    say("  usability      : two orthogonal directions %d/%d (%.0f%%); strict usable"
        " %d/%d (%.0f%%)"
        % (agg["manhattan_solved"], agg["n_images"],
           100 * agg["manhattan_solved_rate"], agg["usable"], agg["n_images"],
           100 * agg["usable_rate"]))
    say("  focal length   : self-calibrated f/W median %.3f (min %.3f, max %.3f) --"
        " Go2's known f/W is %.3f at 95.33 deg horizontal FOV"
        % (agg["f_over_W"]["median"], agg["f_over_W"]["min"], agg["f_over_W"]["max"],
           0.5 / math.tan(math.radians(95.33) / 2.0)))
    say("  stability      : psi_rel sd over 9 perturbations median %.2f deg (n=%d)"
        % (agg["stability_psi_rel_sd_deg"]["median"],
           agg["stability_psi_rel_sd_deg"]["n"]))
    po = gt["segment_domain"]["pooled"]
    pn = gt["segment_domain"]["pooled_excluding_identity"]
    say("  synthetic GT   : segment-domain |err| median %.2f deg; with the identity"
        " theta=0: <=2deg %.1f%%, >15deg %.1f%% (n=%d);"
        % (pn["median_abs_deg"], 100 * po["frac_le_2deg"],
           100 * po["frac_gt_15deg"], po["n"]))
    say("                   excluding identity theta=0 (D20): <=2deg %.1f%%, >15deg"
        " %.1f%% (n=%d)"
        % (100 * pn["frac_le_2deg"], 100 * pn["frac_gt_15deg"], pn["n"]))
    # ------------------------------------ G. mode-B multi-run solve rate and stability
    say()
    say("G. does a single photo keep a two-direction solution across the 9 perturbations?")
    n_images = len(D2["images"])
    n_base_ok = sum(1 for im in D2["images"] if im.get("manhattan", {}).get("ok"))
    n_variants = 0
    n_variants_ok = 0
    stable = []
    for im in D2["images"]:
        variants = im.get("variants", [])
        n_variants += len(variants)
        n_variants_ok += sum(1 for v in variants if v.get("ok"))
        sd = im.get("stability", {}).get("psi_rel_deg_sd")
        all_ok = bool(variants) and all(v.get("ok") for v in variants)
        ok_base = bool(im.get("manhattan", {}).get("ok"))
        stable.append(bool(ok_base and all_ok and sd is not None and sd <= 3.0))
    say("   baseline two-direction solution: %d/%d images" % (n_base_ok, n_images))
    say("   perturbation runs solved: %d/%d (%.1f%%)"
        % (n_variants_ok, n_variants, 100.0 * n_variants_ok / max(1, n_variants)))
    say("   images solved in the baseline AND in all 8 perturbations AND psi_rel"
        " circular sd <= 3 deg: %d/%d"
        % (sum(stable), n_images))
    rep["mode_b_solve_rate"] = {
        "baseline_solved": int(n_base_ok), "n_images": n_images,
        "variant_runs_solved": int(n_variants_ok), "variant_runs": int(n_variants),
        "stable_two_direction_images": int(sum(stable))}
    # how concentrated is the synthetic-GT error: per-image median
    meds = [s["gt_median_abs_deg"] for s in per_img if s["gt_median_abs_deg"] is not None]
    if meds:
        meds_a = np.asarray(meds)
        rep["gt_per_image_median_distribution"] = {
            "n": int(len(meds_a)),
            "frac_images_median_le_2deg": round(float(np.mean(meds_a <= 2.0)), 3),
            "frac_images_median_le_5deg": round(float(np.mean(meds_a <= 5.0)), 3),
            "median_of_medians_deg": round(float(np.median(meds_a)), 3)}
        say("   synthetic-GT per-image MEDIAN |err| (segment domain): %.0f%% of images"
            " <= 2 deg, %.0f%% <= 5 deg, median of medians %.2f deg"
            % (100 * rep["gt_per_image_median_distribution"]["frac_images_median_le_2deg"],
               100 * rep["gt_per_image_median_distribution"]["frac_images_median_le_5deg"],
               rep["gt_per_image_median_distribution"]["median_of_medians_deg"]))
    say()
    say("NOTE: absolute angle accuracy on these photos is NOT verified (no ground truth,"
        " focal length is self-calibrated).  The synthetic GT is exact only relative to")
    say("the estimator's own camera model.  See DESIGN.md.")
    rep["headline"] = {
        "line_support": agg["n_seg"], "two_direction_rate": agg["manhattan_solved_rate"],
        "usable_rate": agg["usable_rate"], "f_over_W": agg["f_over_W"],
        "stability_psi_sd_median_deg": agg["stability_psi_rel_sd_deg"]["median"],
        "gt_pooled_segment": gt["segment_domain"]["pooled"],
        "gt_pooled_segment_excluding_identity":
            gt["segment_domain"]["pooled_excluding_identity"],
        "gt_pooled_image": gt["image_domain"]["pooled"],
        "gt_pooled_image_excluding_identity":
            gt["image_domain"]["pooled_excluding_identity"]}
    rep["table"] = table
    (OUT / "04_summary.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / "04_summary.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("wrote 04_summary.{json,txt}")


if __name__ == "__main__":
    main()
