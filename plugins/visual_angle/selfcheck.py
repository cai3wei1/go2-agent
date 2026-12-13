"""selfcheck.py -- stage-2 verification for the visual vanishing-point geometry.

One command, fixed seed, no image data needed (pure synthetic geometry):

    python plugins/visual_angle/selfcheck.py

Tests
  T1  round trip psi -> vp -> psi (D17 convention), psi in [-89,+89] step 1 deg,
      camera pitch 0/+-10/+-20 deg, f 300..1200 px; must be < 1e-6 deg.
      Exact psi=0 is the singular case (the wall trace's VP is at infinity), so it
      is asserted separately to be reported unavailable, and bracketed by +-0.001 deg.
  T2  sign convention: assert "VP on the right -> psi negative" with a printed
      table, and cross-check the D17 formula psi = atan2(n x h, n . h) directly
      against the VP-based solution on a concrete wall geometry.
  T3  mode-B focal self-calibration error under VP noise (0.5/1/2/5 px), Monte-Carlo
      with a fixed seed; compare the analytic sigma from geometry.self_calibrate_f
      with the empirical spread, and report the per-configuration error distribution.
  T4  unavailable cases: non-finite VP, only one family, non-standing posture, roll
      too large, invalid f, require_pitch without pitch -- psi_deg must be None.
  T5  synthetic_yaw_homography: a pure-yaw homography must map a VP so that the
      recovered psi shifts by +theta (mod 180); report the valid-pixel fraction.

Outputs (also written to disk so the numbers can be quoted):
    plugins/visual_angle/out/selfcheck_report.json
    plugins/visual_angle/out/selfcheck_report.txt
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry as g  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20260101
PSI_MAX_DEG = 89.0
PITCHES_DEG = (0.0, 10.0, -10.0, 20.0, -20.0)
FOCALS_PX = (300.0, 450.0, 583.0702427203779, 800.0, 1200.0)
ROUNDTRIP_TOL_DEG = 1e-6
SIGMAS_PX = (0.5, 1.0, 2.0, 5.0)
N_MC = 2000

report: dict = {"script": "plugins/visual_angle/selfcheck.py",
                "run_command": "python plugins/visual_angle/selfcheck.py",
                "seed": SEED,
                "angle_definition": "D17: psi = atan2(n x h, n . h), n toward robot, "
                                    "folded to (-90, +90]; 0 = facing wall, "
                                    "+-90 = parallel to wall",
                "f_from_fov_deg_width_go2": round(g.f_from_fov(), 6),
                "results": {}, "failures": []}
text: list[str] = []


def say(s: str = "") -> None:
    text.append(s)


def check(name: str, ok: bool, detail: str = "") -> bool:
    report["results"].setdefault(name, {"pass": bool(ok), "detail": detail})
    if not ok:
        report["failures"].append({"name": name, "detail": detail})
    return ok


# --------------------------------------------------------------------------
# T1. round trip
# --------------------------------------------------------------------------
def test_roundtrip() -> bool:
    say("T1. round trip psi -> VP -> psi (D17), tolerance %.1e deg" % ROUNDTRIP_TOL_DEG)
    worst = (0.0, None)
    n_cases = 0
    failed = 0
    for pitch in PITCHES_DEG:
        for f in FOCALS_PX:
            for psi_i in range(int(-PSI_MAX_DEG), int(PSI_MAX_DEG) + 1):
                psi = float(psi_i)
                if psi == 0.0:
                    # exact facing: the wall trace is perpendicular to the optical
                    # axis, its VP is at infinity -- asserted separately below
                    u, _ = g.vp_from_psi(psi, f, pitch)
                    assert abs(u) > 1e12, "psi=0 must map to a VP at infinity"
                    continue
                u, v = g.vp_from_psi(psi, f, pitch)
                est = g.psi_from_vp(u, f, pitch, g.POSTURE_STANDING)
                n_cases += 1
                if not est.available:
                    failed += 1
                    continue
                err = abs(g.fold180_deg(est.psi_deg - psi))
                if err > worst[0]:
                    worst = (err, {"pitch": pitch, "f_px": f, "psi": psi,
                                   "u": u, "psi_est": est.psi_deg})
                if err > ROUNDTRIP_TOL_DEG:
                    failed += 1
    # near-zero brackets: VP far but finite
    near_zero = []
    for pitch in PITCHES_DEG:
        for f in FOCALS_PX:
            for psi in (0.001, -0.001, 0.01, -0.01, 0.1, -0.1):
                u, _ = g.vp_from_psi(psi, f, pitch)
                est = g.psi_from_vp(u, f, pitch, g.POSTURE_STANDING)
                n_cases += 1
                if not est.available:
                    failed += 1
                    near_zero.append({"psi": psi, "available": False, "u": u})
                    continue
                err = abs(g.fold180_deg(est.psi_deg - psi))
                near_zero.append({"psi": psi, "u": u, "err_deg": err})
                if err > ROUNDTRIP_TOL_DEG:
                    failed += 1
                if err > worst[0]:
                    worst = (err, {"pitch": pitch, "f_px": f, "psi": psi,
                                   "u": u, "psi_est": est.psi_deg})
    # exact psi=0 is singular: VP at infinity -> structured unavailable
    u0, _ = g.vp_from_psi(0.0, g.f_from_fov(), 0.0)
    est0 = g.psi_from_vp(u0, g.f_from_fov(), 0.0, g.POSTURE_STANDING)
    singular_ok = (not est0.available) and est0.reason == g.VP_AT_INFINITY
    report["results"]["T1_roundtrip"] = {
        "n_cases": n_cases, "n_failed": failed,
        "tolerance_deg": ROUNDTRIP_TOL_DEG, "worst_abs_err_deg": worst[0],
        "worst_case": worst[1],
        "psi0_is_vp_at_infinity": singular_ok,
        "near_zero_bracket_examples": near_zero[:6],
        "n_near_zero_cases": len(near_zero)}
    say("   cases: %d (psi in [-%d,%d] step 1, pitch %s, f %s), near-zero brackets: %d"
        % (n_cases, PSI_MAX_DEG, PSI_MAX_DEG,
           "/".join("%g" % p for p in PITCHES_DEG),
           "/".join("%.0f" % f for f in FOCALS_PX), len(near_zero)))
    say("   max |error| = %.3e deg   (worst case: %s)" % (worst[0], worst[1]))
    say("   exact psi=0 -> VP at infinity -> unavailable(%r): %s"
        % (est0.reason, "PASS" if singular_ok else "FAIL"))
    ok = (failed == 0 and worst[0] <= ROUNDTRIP_TOL_DEG and singular_ok)
    return check("T1_roundtrip", ok,
                 "n=%d failed=%d max=%.3e" % (n_cases, failed, worst[0]))


# --------------------------------------------------------------------------
# T2. sign convention + D17 formula cross-check
# --------------------------------------------------------------------------
def test_sign() -> bool:
    say()
    say("T2. sign convention: VP on the right -> dog is right of the wall normal -> psi < 0")
    f = g.f_from_fov()
    rows = []
    ok_sign = True
    for psi in (-20.0, -10.0, -5.0, 5.0, 10.0, 20.0, 90.0, -89.0):
        u, v = g.vp_from_psi(psi, f, 0.0)
        est = g.psi_from_vp(u, f, 0.0, g.POSTURE_STANDING)
        side = "center(parallel)" if abs(u) < 1e-6 else ("right" if u > 0 else "left")
        rows.append({"psi_in_deg": psi, "u_offset_px": u, "vp_side": side,
                     "psi_out_deg": est.psi_deg})
        # assertions: psi<0  <-> u>0 (VP right); 0<psi<90 <-> u<0 (VP left);
        # |psi|=90 (parallel) <-> VP at the principal column (u=0)
        if psi < 0 and abs(psi) < 90.0 and not (u > 0):
            ok_sign = False
        if 0.0 < psi < 90.0 and not (u < 0):
            ok_sign = False
        if abs(psi) == 90.0 and abs(u) > 1e-9:
            ok_sign = False
    say("   %-10s %16s %-16s %10s" % ("psi_in", "u_offset_px", "VP side", "psi_out"))
    for r in rows:
        say("   %-10.3f %16.6g %-16s %10.3f"
            % (r["psi_in_deg"], r["u_offset_px"], r["vp_side"], r["psi_out_deg"]))
    say("   图示（俯视，墙在上方，法线 n 指向狗）：")
    say("        ========================  墙面（迹线沿水平）")
    say("                 n（法线，指向狗 = 向下）")
    say("                 |")
    say("     h(+10°)  \   |   /  h(-10°)")
    say("                 \  |  /")
    say("                  \ | /")
    say("                   \|/   狗")
    say("     psi=+10 -> VP 在画面左；psi=-10 -> VP 在画面右；psi=0 -> VP 在无穷远")
    say("     psi=+90/-90 -> 狗与墙平行，VP 在画面中心主点列（本节 u=0）")

    # cross-check the D17 definition atan2(n x h, n . h) on a concrete wall geometry
    # wall: trace bearing theta_d; normal toward the dog n = rotate(trace) by +90 deg;
    # heading h at bearing psi_h; the VP of the trace is at u = cx + f_eff tan(psi_h-theta_d)
    say("   D17 formula cross-check (concrete wall + robot geometry):")
    cross = []
    ok_cross = True
    for psi_h_deg, side in ((30.0, "right"), (30.0, "left"), (-40.0, "right"), (-40.0, "left")):
        theta_d_deg = 15.0
        theta_n_deg = theta_d_deg + 90.0 if side == "right" else theta_d_deg - 90.0
        h = (math.cos(math.radians(psi_h_deg)), math.sin(math.radians(psi_h_deg)))
        n = (math.cos(math.radians(theta_n_deg)), math.sin(math.radians(theta_n_deg)))
        psi_ref = math.degrees(math.atan2(n[0] * h[1] - n[1] * h[0],
                                          n[0] * h[0] + n[1] * h[1]))
        u = f * math.tan(math.radians(psi_h_deg - theta_d_deg))
        est = g.psi_from_vp(u, f, 0.0, g.POSTURE_STANDING)
        expected = g.fold180_deg(psi_ref)
        err = abs(g.fold180_deg(est.psi_deg - expected))
        cross.append({"psi_h": psi_h_deg, "wall_side": side, "psi_ref_deg": psi_ref,
                      "psi_folded_expected": expected, "u": u,
                      "psi_from_vp": est.psi_deg, "err_deg": err})
        if err > 1e-9:
            ok_cross = False
    for r in cross:
        say("   h=%+6.1f side=%-5s  psi_ref=%+8.3f -> fold=%+8.3f  u=%12.3f  "
            "psi_from_vp=%+8.3f  err=%.1e"
            % (r["psi_h"], r["wall_side"], r["psi_ref_deg"], r["psi_folded_expected"],
               r["u"], r["psi_from_vp"], r["err_deg"]))
    say("   assertion 'psi<0 <=> VP right' and D17 cross-check: %s"
        % ("PASS" if (ok_sign and ok_cross) else "FAIL"))
    report["results"]["T2_sign"] = {"table": rows, "d17_crosscheck": cross,
                                    "sign_assert": ok_sign, "crosscheck_assert": ok_cross,
                                    "note": "psi>0 <=> VP left; psi<0 <=> VP right; "
                                            "psi=0 <=> VP at infinity (facing wall); "
                                            "psi=+90 <=> VP at principal column (parallel)"}
    return check("T2_sign", ok_sign and ok_cross, "sign=%s cross=%s" % (ok_sign, ok_cross))


# --------------------------------------------------------------------------
# T3. focal self-calibration error vs VP noise
# --------------------------------------------------------------------------
def test_self_calibration() -> bool:
    say()
    say("T3. mode-B focal self-calibration vs VP noise (Monte-Carlo, %d trials/config, seed %d)"
        % (N_MC, SEED))
    rng = np.random.default_rng(SEED)
    rows = []
    ok = True
    for f_true in (400.0, 583.0702427203779, 800.0):
        for pitch in (0.0, 10.0):
            psi_h = 20.0  # arbitrary camera yaw; two perpendicular wall families below
            psi_family1 = g.fold180_deg(psi_h - 90.0)      # wall trace along +x
            psi_family2 = g.fold180_deg(psi_h - 180.0)     # wall trace along +y
            vp1 = g.vp_from_psi(psi_family1, f_true, pitch)
            vp2 = g.vp_from_psi(psi_family2, f_true, pitch)
            exact = g.self_calibrate_f(vp1, vp2, (0.0, 0.0))
            if not exact.available or abs(exact.f_px - f_true) > 1e-9:
                ok = False
                say("   exact recovery FAILED for f_true=%.1f pitch=%.1f: %r"
                    % (f_true, pitch, exact))
            for sigma in SIGMAS_PX:
                fs = []
                fails = 0
                for _ in range(N_MC):
                    p1 = (vp1[0] + rng.normal(0, sigma), vp1[1] + rng.normal(0, sigma))
                    p2 = (vp2[0] + rng.normal(0, sigma), vp2[1] + rng.normal(0, sigma))
                    res = g.self_calibrate_f(p1, p2, (0.0, 0.0), sigma_vp_px=sigma)
                    if not res.available:
                        fails += 1
                        continue
                    fs.append(res.f_px)
                fs = np.asarray(fs, dtype=float)
                rel = np.abs(fs - f_true) / f_true
                analytic = g.self_calibrate_f(vp1, vp2, (0.0, 0.0),
                                              sigma_vp_px=sigma)
                emp_std = float(np.std(fs, ddof=1))
                ana_std = analytic.sigma_f_px or float("nan")
                rows.append({
                    "f_true_px": round(f_true, 3), "pitch_deg": pitch,
                    "sigma_vp_px": sigma, "n": int(len(fs)), "n_failed": int(fails),
                    "fail_rate": round(fails / N_MC, 4),
                    "rel_err_median": round(float(np.median(rel)), 6),
                    "rel_err_p95": round(float(np.percentile(rel, 95)), 6),
                    "rel_err_max": round(float(rel.max()), 6),
                    "f_std_px_empirical": round(emp_std, 4),
                    "f_std_px_analytic": round(ana_std, 4),
                    "analytic_over_empirical": (round(ana_std / emp_std, 4)
                                                if emp_std > 0 else None),
                    "exact_recovery_ok": bool(exact.available
                                              and abs(exact.f_px - f_true) <= 1e-9)})
    say("   %8s %6s %5s %7s %12s %12s %12s %12s %12s"
        % ("f_true", "pitch", "sig_vp", "fail%", "median_rel", "p95_rel", "max_rel",
           "std_emp_px", "std_ana_px"))
    for r in rows:
        say("   %8.1f %6.1f %5.2f %7.3f %12.3e %12.3e %12.3e %12.4f %12.4f"
            % (r["f_true_px"], r["pitch_deg"], r["sigma_vp_px"], 100 * r["fail_rate"],
               r["rel_err_median"], r["rel_err_p95"], r["rel_err_max"],
               r["f_std_px_empirical"], r["f_std_px_analytic"]))
    # the analytic sigma must be within a factor of two of the empirical one (it is
    # a first-order propagation, so it is expected to match closely for these noise
    # levels; gross mismatches would indicate a formula bug)
    ratios = [r["analytic_over_empirical"] for r in rows
              if r["analytic_over_empirical"] is not None]
    ratio_ok = all(0.5 <= x <= 2.0 for x in ratios)
    ok = ok and ratio_ok
    say("   analytic/empirical sigma ratio range: %.3f .. %.3f (must stay in [0.5,2])"
        % (min(ratios), max(ratios)))
    report["results"]["T3_self_calibration"] = {
        "n_mc_per_config": N_MC, "rows": rows,
        "analytic_vs_empirical_ok": ratio_ok,
        "note": "VP noise is isotropic Gaussian added to both VPs' (u,v); f_true and "
                "pitch are known; this measures the self-calibration's sensitivity, "
                "not absolute accuracy against real photos"}
    return check("T3_self_calibration", ok,
                 "ratio=[%.2f,%.2f]" % (min(ratios), max(ratios)))


# --------------------------------------------------------------------------
# T4. structured unavailability
# --------------------------------------------------------------------------
def test_unavailable() -> bool:
    say()
    say("T4. structured unavailability -- psi_deg must be None, reason must be set")
    f = g.f_from_fov()
    cases = [
        # name, kwargs, call, expected reason
        ("vp_non_finite", "psi_from_vp(inf)",
         lambda: g.psi_from_vp(float("inf"), f, 0.0, g.POSTURE_STANDING),
         g.VP_AT_INFINITY),
        ("vp_nan", "psi_from_vp(nan)",
         lambda: g.psi_from_vp(float("nan"), f, 0.0, g.POSTURE_STANDING),
         g.VP_AT_INFINITY),
        ("vp_too_far", "psi_from_vp(1e12)",
         lambda: g.psi_from_vp(1e12, f, 0.0, g.POSTURE_STANDING),
         g.VP_AT_INFINITY),
        ("one_family_only", "self_calibrate_f(vp1, None)",
         lambda: g.self_calibrate_f((100.0, 0.0), None, (0.0, 0.0)),
         g.ONE_FAMILY_ONLY),
        ("non_orthogonal", "self_calibrate_f(same side VPs)",
         lambda: g.self_calibrate_f((100.0, 0.0), (50.0, 0.0), (0.0, 0.0)),
         g.VPS_NOT_ORTHOGONAL),
        ("posture_sitting", "posture=sitting",
         lambda: g.psi_from_vp(100.0, f, 0.0, "sitting"),
         g.POSTURE_NOT_STANDING),
        ("posture_stand_down", "posture=stand_down",
         lambda: g.psi_from_vp(100.0, f, 0.0, "stand_down"),
         g.POSTURE_NOT_STANDING),
        ("posture_prostrate", "posture=prostrate",
         lambda: g.psi_from_vp(100.0, f, 0.0, "prostrate"),
         g.POSTURE_NOT_STANDING),
        ("roll_too_large", "roll=10deg",
         lambda: g.psi_from_vp(100.0, f, 0.0, g.POSTURE_STANDING, roll_deg=10.0),
         g.ROLL_TOO_LARGE),
        ("f_invalid", "f=0",
         lambda: g.psi_from_vp(100.0, 0.0, 0.0, g.POSTURE_STANDING),
         g.F_INVALID),
        ("pitch_strict", "require_pitch=True, pitch=None",
         lambda: g.psi_from_vp(100.0, f, None, g.POSTURE_STANDING, require_pitch=True),
         g.PITCH_UNAVAILABLE),
    ]
    rows = []
    ok = True
    for name, desc, call, expected in cases:
        res = call()
        if isinstance(res, g.FocalEstimate):
            got_reason = res.reason
            got_angle = res.f_px
        else:
            got_reason = res.reason
            got_angle = res.psi_deg
        good = (got_reason == expected) and (got_angle is None)
        ok = ok and good
        rows.append({"case": name, "call": desc, "expected_reason": expected,
                     "reason": got_reason, "psi_or_f_is_none": got_angle is None,
                     "pass": bool(good)})
        say("   %-20s %-32s expected=%-20s got=%-20s value_none=%s  %s"
            % (name, desc, expected, got_reason, got_angle is None,
               "PASS" if good else "FAIL"))
    # pitch fallback is the D21 *allowed* path: available + flag, not unavailable
    fb = g.psi_from_vp(100.0, f, None, g.POSTURE_STANDING)
    fallback_ok = fb.available and fb.pitch_assumed_zero and fb.psi_deg is not None
    ok = ok and fallback_ok
    say("   %-20s %-32s -> available=%s pitch_assumed_zero=%s  %s"
        % ("pitch_fallback", "D21: pitch=None -> 0 + flag", fb.available,
           fb.pitch_assumed_zero, "PASS" if fallback_ok else "FAIL"))
    # a valid case right next to the invalid ones must still work
    good = g.psi_from_vp(100.0, f, 0.0, g.POSTURE_STANDING)
    valid_ok = good.available and good.psi_deg is not None
    ok = ok and valid_ok
    report["results"]["T4_unavailable"] = {
        "cases": rows, "pitch_fallback_ok": fallback_ok,
        "valid_case_ok": valid_ok,
        "note": "D21: pitch=None falls back to 0 with pitch_assumed_zero=True "
                "(available), unless require_pitch=True"}
    return check("T4_unavailable", ok, "%d/%d cases" % (
        sum(1 for r in rows if r["pass"]), len(rows)))


# --------------------------------------------------------------------------
# T5. synthetic yaw homography: psi shift must equal +theta
# --------------------------------------------------------------------------
def test_homography() -> bool:
    say()
    say("T5. synthetic_yaw_homography: VP transforms under H -> recovered psi shifts by")
    say("    exactly +theta (theta>0 = CCW camera yaw, D17 逆时针为正)")
    K = g.intrinsics_from_fov()
    f = K[0, 0]
    rng = np.random.default_rng(SEED)
    img = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    rows = []
    ok = True
    for pitch in (0.0, 10.0, -10.0):
        for theta in (-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0):
            for psi in (-60.0, -20.0, 20.0, 60.0):
                res = g.synthetic_yaw_homography(img, theta, K, pitch_deg=pitch)
                # map the vanishing point of the original family through H
                # absolute pixel coordinates: H = K R K^-1 acts on absolute coords
                u0, v0 = g.vp_from_psi(psi, f, pitch,
                                       principal_x=K[0, 2], principal_y=K[1, 2])
                p = res.H @ np.array([u0, v0, 1.0])
                if abs(p[2]) < 1e-12:
                    continue
                u1 = p[0] / p[2]
                est = g.psi_from_vp(u1, f, pitch, g.POSTURE_STANDING,
                                    principal_x=K[0, 2])
                if not est.available:
                    rows.append({"theta": theta, "pitch": pitch, "psi": psi,
                                 "available": False})
                    continue
                expected = g.fold180_deg(psi + theta)
                err = abs(g.fold180_deg(est.psi_deg - expected))
                rows.append({"theta_deg": theta, "pitch_deg": pitch,
                             "psi_in_deg": psi, "psi_expected_deg": expected,
                             "psi_out_deg": est.psi_deg, "err_deg": err,
                             "valid_pixel_fraction": res.valid_pixel_fraction,
                             "recommended": res.recommended})
                if err > 1e-6:
                    ok = False
    valid = [r for r in rows if "err_deg" in r]
    max_err = max((r["err_deg"] for r in valid), default=float("nan"))
    # valid-pixel fraction should be exactly 1 at theta=0 and decrease with |theta|
    vp_at0 = [r["valid_pixel_fraction"] for r in rows if r.get("theta_deg") == 0.0]
    vp_at30 = [abs(r["valid_pixel_fraction"]) for r in rows
               if r.get("theta_deg") in (-30.0, 30.0)]
    frac_ok = (len(vp_at0) == 0 or abs(max(vp_at0) - 1.0) < 1e-9)
    if vp_at30:
        frac_ok = frac_ok and (0.4 <= min(vp_at30) <= 0.9)
    ok = ok and frac_ok
    say("   rows with a recovered psi: %d / %d" % (len(valid), len(rows)))
    say("   max |psi_shift - theta| = %.3e deg (tolerance 1e-6)" % max_err)
    say("   valid pixel fraction at theta=0: %s; at |theta|=30: %s"
        % (("%.3f" % max(vp_at0)) if vp_at0 else "n/a",
           ("%.3f..%.3f" % (min(vp_at30), max(vp_at30))) if vp_at30 else "n/a"))
    say("   measured valid fraction vs theta (1280x720, Go2 K):")
    for theta in (-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0):
        vals = [r["valid_pixel_fraction"] for r in rows
                if r.get("theta_deg") == theta and "valid_pixel_fraction" in r]
        if vals:
            say("     theta=%+5.1f  valid=%.3f" % (theta, float(np.mean(vals))))
    report["results"]["T5_homography"] = {
        "K_go2": K.tolist(), "image_shape": [720, 1280],
        "n_rows": len(rows), "max_abs_shift_err_deg": max_err,
        "valid_fraction_ok": frac_ok,
        "valid_fraction_by_theta": {
            "%+d" % int(t): float(np.mean([r["valid_pixel_fraction"] for r in rows
                                           if r.get("theta_deg") == t
                                           and "valid_pixel_fraction" in r]))
            for t in (-30, -20, -10, 0, 10, 20, 30)
            if any(r.get("theta_deg") == t and "valid_pixel_fraction" in r
                   for r in rows)},
        "examples": valid[:8]}
    return check("T5_homography", ok and max_err <= 1e-6,
                 "max_err=%.2e" % max_err)


# --------------------------------------------------------------------------
# T6. estimate_angle orchestration (mode A single family, mode B two families, gates)
# --------------------------------------------------------------------------
def test_estimate_angle() -> bool:
    say()
    say("T6. estimate_angle 编排：模式 A 单族可用 / 模式 B 需两族 / 姿态与 roll 门限")
    f = g.f_from_fov()
    vp1 = g.vp_from_psi(20.0, f, 0.0)          # D17 psi = +20 deg
    vp2 = g.vp_from_psi(-70.0, f, 0.0)         # the perpendicular family (20-90)
    rows = []

    def run(name, fn, expect_available, expect_reason=None, expect_psi=None, tol=1e-9):
        res = fn()
        ok = (res.available == expect_available)
        if expect_reason is not None:
            ok = ok and (res.reason == expect_reason)
        if expect_psi is not None and res.psi_deg is not None:
            ok = ok and (abs(g.fold180_deg(res.psi_deg - expect_psi)) <= tol)
        rows.append({"case": name, "available": res.available, "reason": res.reason,
                     "psi_deg": res.psi_deg, "pass": bool(ok)})
        say("   %-34s available=%-5s reason=%-20s psi=%-10s %s"
            % (name, res.available, res.reason,
               ("%.6f" % res.psi_deg) if res.psi_deg is not None else "None",
               "PASS" if ok else "FAIL"))
        return ok

    ok = True
    ok &= run("mode A, one family", lambda: g.estimate_angle(
        [vp1], mode="A", f_px=f), True, g.OK, 20.0)
    ok &= run("mode B, one family -> unavailable", lambda: g.estimate_angle(
        [vp1], mode="B", width_px=1280), False, g.ONE_FAMILY_ONLY)
    ok &= run("mode B, two families", lambda: g.estimate_angle(
        [vp1, vp2], mode="B", width_px=1280), True, g.OK, 20.0)
    ok &= run("mode A, two families", lambda: g.estimate_angle(
        [vp1, vp2], mode="A", f_px=f), True, g.OK, 20.0)
    ok &= run("mode A, sitting -> unavailable", lambda: g.estimate_angle(
        [vp1], mode="A", f_px=f, posture="sitting"), False, g.POSTURE_NOT_STANDING)
    ok &= run("mode A, roll=10 -> unavailable", lambda: g.estimate_angle(
        [vp1], mode="A", f_px=f, roll_deg=10.0), False, g.ROLL_TOO_LARGE)
    ok &= run("auto with f given == mode A", lambda: g.estimate_angle(
        [vp1], mode="auto", f_px=f), True, g.OK, 20.0)
    ok &= run("auto without f == mode B", lambda: g.estimate_angle(
        [vp1], mode="auto"), False, g.ONE_FAMILY_ONLY)
    report["results"]["T6_estimate_angle"] = {
        "rows": rows,
        "note": "estimate_angle is the orchestration helper: mode A allows a single "
                "family when require_two_families=False (explicit), mode B/auto "
                "requires two families and self-calibrates f"}
    return check("T6_estimate_angle", ok, "%d/%d cases"
                 % (sum(1 for r in rows if r["pass"]), len(rows)))


# --------------------------------------------------------------------------
# T7. D24: psi_ambiguous / facing rules
# --------------------------------------------------------------------------
def test_d24_fields() -> bool:
    say()
    say("T7. D24 三段式：psi_deg(折叠) + psi_ambiguous + facing")
    say("    规则：单族 -> ambiguous=True/facing=None；两族(A)或模式B -> False/\"wall\"；")
    say("          psi_ambiguous=True 时 usable_for_turning 必须为 False")
    f = g.f_from_fov()
    vp1 = g.vp_from_psi(20.0, f, 0.0)      # psi=+20
    vp2 = g.vp_from_psi(-70.0, f, 0.0)     # perpendicular family (20-90)
    rows = []

    def run(name, res, amb, facing, turn=None):
        ok = (res.available and res.psi_ambiguous == amb and res.facing == facing)
        if turn is not None:
            ok = ok and (res.usable_for_turning == turn)
        rows.append({"case": name, "available": res.available,
                     "psi_deg": res.psi_deg, "psi_ambiguous": res.psi_ambiguous,
                     "facing": res.facing, "usable_for_turning": res.usable_for_turning,
                     "pass": bool(ok)})
        say("   %-32s psi=%-10s ambiguous=%-5s facing=%-6s turning=%-5s %s"
            % (name, ("%.3f" % res.psi_deg) if res.psi_deg is not None else "None",
               res.psi_ambiguous, res.facing, res.usable_for_turning,
               "PASS" if ok else "FAIL"))
        return ok

    ok = True
    r1 = g.estimate_angle([vp1], mode="A", f_px=f)
    ok &= run("A single family", r1, True, None, False)
    r2 = g.estimate_angle([vp1, vp2], mode="A", f_px=f)
    ok &= run("A two families", r2, False, "wall", True)
    r3 = g.estimate_angle([vp1, vp2], mode="B", width_px=1280)
    ok &= run("B two families", r3, False, "wall", True)
    # reference family = the one the dog faces most squarely (smaller |psi|)
    vpa = g.vp_from_psi(80.0, f, 0.0)      # |psi|=80
    vpb = g.vp_from_psi(-10.0, f, 0.0)     # |psi|=10, perpendicular to 80
    r4 = g.estimate_angle([vpa, vpb], mode="A", f_px=f)
    ok &= run("A reference = smaller |psi|", r4, False, "wall", True)
    ok = ok and abs(g.fold180_deg(r4.psi_deg - (-10.0))) <= 1e-9
    if abs(g.fold180_deg(r4.psi_deg - (-10.0))) > 1e-9:
        say("   reference-family selection FAILED: psi=%r (expected -10)" % r4.psi_deg)
    # explicit reference_family override
    r5 = g.estimate_angle([vpa, vpb], mode="A", f_px=f, reference_family=0)
    ok = ok and abs(g.fold180_deg(r5.psi_deg - 80.0)) <= 1e-9
    say("   %-32s psi=%-10s (explicit reference_family=0) %s"
        % ("A explicit reference family",
           ("%.3f" % r5.psi_deg) if r5.psi_deg is not None else "None",
           "PASS" if abs(g.fold180_deg(r5.psi_deg - 80.0)) <= 1e-9 else "FAIL"))
    report["results"]["T7_d24_fields"] = {
        "rows": rows,
        "note": "D24 (2026-12-13, lead-approved): psi_deg is folded; psi_ambiguous "
                "must be True for a single-family result; facing is 'wall' when two "
                "families corroborate (vision only sees walls in front, 'away' can "
                "only come from the D18 lidar prior); psi_ambiguous=True must never "
                "be used as a directed angle for turning."}
    return check("T7_d24_fields", ok, "%d/%d cases"
                 % (sum(1 for r in rows if r["pass"]), len(rows)))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> int:
    say("selfcheck.py -- stage-2 geometry verification (D17 convention)")
    say("run: python plugins/visual_angle/selfcheck.py   seed=%d" % SEED)
    say("D17: psi = atan2(n x h, n . h), n toward robot, folded to (-90,+90];")
    say("     0 deg = dog faces the wall; +-90 deg = parallel to the wall; CCW positive")
    say("Go2 f from 95.33 deg horizontal FOV and 1280 px: %.6f px" % g.f_from_fov())
    say()
    t1 = test_roundtrip()
    t2 = test_sign()
    t3 = test_self_calibration()
    t4 = test_unavailable()
    t5 = test_homography()
    t6 = test_estimate_angle()
    t7 = test_d24_fields()
    say()
    ok = all([t1, t2, t3, t4, t5, t6, t7])
    say("RESULT: %s  (T1 roundtrip=%s T2 sign=%s T3 selfcal=%s T4 unavailable=%s "
        "T5 homography=%s T6 estimate_angle=%s T7 D24=%s)"
        % ("PASS" if ok else "FAIL", t1, t2, t3, t4, t5, t6, t7))
    report["pass"] = bool(ok)
    (OUT / "selfcheck_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / "selfcheck_report.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
