"""selfcheck_estimator.py -- unit tests for the stage-3 estimator on synthetic line images.

The real-photo benchmark (``bench_real.py``) has no ground truth.  This script builds
images with *known* vanishing points by drawing straight lines through them, so the
estimator's mode-A / mode-B wiring, the D24 single-family path and the RANSAC path
can be checked against analytically known psi.  It is a unit test, not accuracy
evidence on real data.

Run:
    myenv/bin/python plugins/visual_angle/selfcheck_estimator.py
Outputs:
    plugins/visual_angle/out/selfcheck_estimator_report.{json,txt}
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import dataclasses as _dc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import estimator as E                      # noqa: E402
import geometry as g                       # noqa: E402

OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

W, H = 640, 360
F = 291.535121          # Go2 95.33 deg at 640 px wide
CX, CY = W / 2.0, H / 2.0


# --------------------------------------------------------------------------
# synthetic images
# --------------------------------------------------------------------------
def draw_family(canvas, vp, n_lines=10, color=255, thickness=2):
    """Draw n_line segments whose infinite lines all pass through `vp`."""
    u0, v0 = vp
    anchors = []
    # spread anchors along the image border (excluding near the VP row/column)
    for k in range(n_lines):
        t = (k + 0.5) / n_lines
        # alternate left/right/top/bottom edges
        m = k % 4
        if m == 0:
            anchors.append((2.0, 20.0 + t * (H - 40.0)))
        elif m == 1:
            anchors.append((W - 2.0, 20.0 + t * (H - 40.0)))
        elif m == 2:
            anchors.append((20.0 + t * (W - 40.0), 2.0))
        else:
            anchors.append((20.0 + t * (W - 40.0), H - 2.0))
    drawn = 0
    for p in anchors:
        dx, dy = p[0] - u0, p[1] - v0
        n = math.hypot(dx, dy)
        if n < 1e-6:
            continue
        far = (u0 - dx / n * 3000, v0 - dy / n * 3000)
        ok, c1, c2 = cv2.clipLine((0, 0, W, H), (int(round(far[0])), int(round(far[1]))),
                                  (int(round(p[0])), int(round(p[1]))))
        if ok and math.hypot(c1[0] - c2[0], c1[1] - c2[1]) >= 60:
            cv2.line(canvas, c1, c2, color, thickness, cv2.LINE_AA)
            drawn += 1
    return drawn


def family_psi(u_vp, f=F, pitch_deg=0.0):
    """D17 psi for one family at 640x360, principal point at the centre."""
    f_eff = g.f_effective(f, pitch_deg)
    delta = math.degrees(math.atan2(u_vp - CX, f_eff))
    return g.fold180_deg(delta - 90.0)


def two_family_image(f=F):
    """Image whose lines belong to two orthogonal horizontal wall families."""
    vp1 = (400.0, CY)
    # orthogonality for a level camera: (u1-cx)(u2-cx) = -f^2
    u2 = CX - f * f / (vp1[0] - CX)
    vp2 = (u2, CY)
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    n1 = draw_family(canvas, vp1, 10, color=(235, 235, 235), thickness=2)
    n2 = draw_family(canvas, vp2, 10, color=(215, 215, 215), thickness=2)
    return canvas, vp1, vp2, n1, n2


# --------------------------------------------------------------------------
def test_determinism(say, check, report) -> bool:
    say()
    say("T6. D27 确定性：同一输入连跑 3 次，psi/vps/solver 必须逐位一致；默认路径=solver 穷举")
    img2, _vp1, _vp2, _d1, _d2 = two_family_image()
    runs = [E.estimate_wall_angle(img2, mode="A", f_px=F, pitch_deg=0.0,
                                  return_debug=True) for _ in range(3)]
    psi_same = all(runs[0].psi_deg == r.psi_deg for r in runs[1:])
    vps_same = all(runs[0].vps == r.vps for r in runs[1:])
    solver_same = all((runs[0].debug.get("solver") == r.debug.get("solver"))
                      for r in runs[1:])
    degraded_false = all(r.solver_degraded is False for r in runs)
    say("   psi: %s   vps_equal=%s   solver=%r   solver_degraded=%s"
        % ([("%.6f" % r.psi_deg) if r.psi_deg is not None else None for r in runs],
           vps_same, runs[0].debug.get("solver"),
           [r.solver_degraded for r in runs]))
    report["results"]["T6_determinism"] = {
        "psi_values": [r.psi_deg for r in runs],
        "psi_identical": psi_same, "vps_identical": vps_same,
        "solver_identical": solver_same,
        "solver": runs[0].debug.get("solver"),
        "solver_degraded_all_false": degraded_false}
    ok = psi_same and vps_same and solver_same and degraded_false
    return check("T6_determinism", ok,
                 "psi_equal=%s vps_equal=%s default_exhaustive=%s"
                 % (psi_same, vps_same, degraded_false))


# --------------------------------------------------------------------------
def main() -> int:
    rows = []
    report = {"script": "plugins/visual_angle/selfcheck_estimator.py",
              "run_command": "myenv/bin/python plugins/visual_angle/selfcheck_estimator.py",
              "note": "synthetic line images with known vanishing points: a unit test "
                      "for the estimator wiring, NOT real-photo accuracy evidence",
              "results": {}}
    text = []

    def say(s=""):
        text.append(s)

    def check(name, ok, detail):
        report["results"][name] = {"pass": bool(ok), "detail": detail}
        say("   %-46s %s  (%s)" % (name, "PASS" if ok else "FAIL", detail))
        return ok

    say("selfcheck_estimator.py -- synthetic line images with known VPs")
    say("run: myenv/bin/python plugins/visual_angle/selfcheck_estimator.py")
    say("frame %dx%d, f=%.3f px (Go2 95.33 deg at 640 px)" % (W, H, F))
    say()

    all_ok = True

    # ---- T1: two families, mode A (known f) --------------------------------
    say("T1. two orthogonal families, mode A (f known)")
    img2, vp1, vp2, d1, d2 = two_family_image()
    cv2.imwrite(str(OUT / "synthetic_two_family.png"), img2)
    psi1 = family_psi(vp1[0])
    psi2 = family_psi(vp2[0])
    psi_expected = min([psi1, psi2], key=abs)      # reference = most head-on family
    cfg_headon = _dc.replace(E.DEFAULT_CONFIG, reference_rule="most_head_on")
    r = E.estimate_wall_angle(img2, mode="A", f_px=F, pitch_deg=0.0,
                              config=cfg_headon)
    say("   drawn lines: %d + %d; expected psi1=%+.3f psi2=%+.3f -> reference=%+.3f"
        % (d1, d2, psi1, psi2, psi_expected))
    say("   estimator: available=%s reason=%s psi=%s f/W=%s n_inl=%s ambiguous=%s facing=%s"
        % (r.available, r.reason,
           ("%.3f" % r.psi_deg) if r.psi_deg is not None else "None",
           r.f_over_w, r.n_inliers, r.psi_ambiguous, r.facing))
    err = (abs(g.fold180_deg(r.psi_deg - psi_expected))
           if r.available and r.psi_deg is not None else float("inf"))
    all_ok &= check("T1_mode_A_two_families", r.available and err <= 0.5,
                    "|dpsi|=%.3f deg (tol 0.5), f/W=%.4f" % (err, r.f_over_w or -1))
    all_ok &= check("T1_D24_two_families", (not r.psi_ambiguous) and r.facing == "wall",
                    "ambiguous=%s facing=%s" % (r.psi_ambiguous, r.facing))
    say()

    # ---- T2: two families, mode B (self-calibrated f) -----------------------
    say("T2. same image, mode B (f self-calibrated)")
    rb = E.estimate_wall_angle(img2, mode="B", config=cfg_headon)
    say("   available=%s reason=%s psi=%s f/W=%s (true f/W=%.4f)"
        % (rb.available, rb.reason,
           ("%.3f" % rb.psi_deg) if rb.psi_deg is not None else "None",
           rb.f_over_w, F / W))
    errb = (abs(g.fold180_deg(rb.psi_deg - psi_expected))
            if rb.available and rb.psi_deg is not None else float("inf"))
    all_ok &= check("T2_mode_B_two_families",
                    rb.available and errb <= 0.5,
                    "|dpsi|=%.3f deg, f/W err=%+.4f"
                    % (errb, (rb.f_over_w or -1) - F / W))
    all_ok &= check("T2_mode_B_D24", (not rb.psi_ambiguous) and rb.facing == "wall",
                    "ambiguous=%s facing=%s" % (rb.psi_ambiguous, rb.facing))
    say()

    # ---- T3: single family, mode A -> available but ambiguous (D24) --------
    say("T3. single family, mode A -> D24 must flag psi_ambiguous=True / facing=None")
    img1 = np.zeros((H, W, 3), dtype=np.uint8)
    n1 = draw_family(img1, vp1, 10, color=(235, 235, 235), thickness=2)
    cv2.imwrite(str(OUT / "synthetic_single_family.png"), img1)
    r1 = E.estimate_wall_angle(img1, mode="A", f_px=F, pitch_deg=0.0)
    say("   drawn lines=%d; expected psi=%+.3f; estimator available=%s reason=%s psi=%s "
        "ambiguous=%s facing=%s turning=%s n_families=%d"
        % (n1, psi1, r1.available, r1.reason,
           ("%.3f" % r1.psi_deg) if r1.psi_deg is not None else "None",
           r1.psi_ambiguous, r1.facing, r1.usable_for_turning, r1.n_families))
    err1 = (abs(g.fold180_deg(r1.psi_deg - psi1))
            if r1.available and r1.psi_deg is not None else float("inf"))
    all_ok &= check("T3_single_family_available", r1.available and err1 <= 1.0,
                    "|dpsi|=%.3f deg (tol 1.0)" % err1)
    all_ok &= check("T3_D24_single_family",
                    r1.psi_ambiguous is True and r1.facing is None
                    and r1.usable_for_turning is False,
                    "ambiguous=%s facing=%s turning=%s"
                    % (r1.psi_ambiguous, r1.facing, r1.usable_for_turning))
    say()

    # ---- T4: too few lines -> structured unavailable ----------------------
    say("T4. blank image -> structured unavailable")
    blank = np.zeros((H, W, 3), dtype=np.uint8)
    r4 = E.estimate_wall_angle(blank, mode="A", f_px=F, pitch_deg=0.0)
    all_ok &= check("T4_too_few_lines",
                    (not r4.available) and r4.reason == "too_few_lines"
                    and r4.psi_deg is None,
                    "available=%s reason=%s psi=%r"
                    % (r4.available, r4.reason, r4.psi_deg))
    nonstanding = E.estimate_wall_angle(img2, mode="A", f_px=F, pitch_deg=0.0,
                                        posture="sitting")
    all_ok &= check("T4_posture_not_standing",
                    (not nonstanding.available)
                    and nonstanding.reason == g.POSTURE_NOT_STANDING,
                    "available=%s reason=%s" % (nonstanding.available,
                                                nonstanding.reason))
    say()

    # ---- T5: RANSAC path is exercised when the pair space is large --------
    say("T5. RANSAC path (force max_candidates=80 and a tiny exhaustive limit)")
    cfg = _dc.replace(E.DEFAULT_CONFIG, max_candidates=80, ransac_pair_limit=10)
    cfg = _dc.replace(cfg, reference_rule="most_head_on")
    # mode B (f unknown) uses the pair search -> this is the path that can be
    # degraded to RANSAC; mode A solves each family with the known f
    r5 = E.estimate_wall_angle(img2, mode="B", config=cfg, return_debug=True)
    solver = r5.debug.get("solver") if isinstance(r5.debug, dict) else None
    err5 = (abs(g.fold180_deg(r5.psi_deg - psi_expected))
            if r5.available and r5.psi_deg is not None else float("inf"))
    say("   solver=%r available=%s psi=%s |dpsi|=%.3f"
        % (solver, r5.available,
           ("%.3f" % r5.psi_deg) if r5.psi_deg is not None else "None", err5))
    all_ok &= check("T5_ransac_path_used",
                    r5.available and isinstance(solver, str) and "ransac" in solver
                    and r5.solver_degraded is True,
                    "solver=%r solver_degraded=%s" % (solver, r5.solver_degraded))
    all_ok &= check("T5_ransac_result", err5 <= 0.5, "|dpsi|=%.3f deg" % err5)
    say()

    t6 = test_determinism(say, check, report)
    all_ok = all_ok and t6
    report["pass"] = bool(all_ok)
    say("RESULT: %s" % ("PASS" if all_ok else "FAIL"))
    (OUT / "selfcheck_estimator_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / "selfcheck_estimator_report.txt").write_text(
        "\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
