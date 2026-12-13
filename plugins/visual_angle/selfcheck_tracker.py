"""selfcheck_tracker.py -- unit tests for the D22 temporal fusion (WallAngleTracker).

Covers the requirements that are cheap to test with synthetic observations:
    T1 yaw compensation correctness (rotation invariance of the fused state)
    T2 outlier (wrong-family) rejection and covariance inflation
    T3 unavailable frames do not pollute the state (and the real update() path)
    T4 D24 three-field output is preserved (single-family support -> ambiguous)
    T5 reset() and re-acquisition after a run of rejected observations
    T6 determinism: same sequence -> bit-identical outputs (D27 spirit)
    T7 covariance falls on consistent observations and rises on disagreement

Run:  myenv/bin/python plugins/visual_angle/selfcheck_tracker.py     (exit 0 = PASS)
"""
from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import geometry as g                       # noqa: E402
import tracker as T                        # noqa: E402

OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

report: dict = {"script": "plugins/visual_angle/selfcheck_tracker.py",
                "run_command": "myenv/bin/python plugins/visual_angle/selfcheck_tracker.py",
                "tests": [], "pass": False}
text: list[str] = []


def say(s=""):
    text.append(s)
    print(s)


def check(name: str, ok: bool, detail: str = "") -> bool:
    report["tests"].append({"name": name, "pass": bool(ok), "detail": detail})
    say("   %-34s %s  (%s)" % (name, "PASS" if ok else "FAIL", detail))
    return ok


def obs(psi, ambiguous=False, conf=0.85, available=True, sigma=0.02,
        reason="ok"):
    """A duck-typed WallAngleResult (only the fields the tracker reads)."""
    return types.SimpleNamespace(
        available=available, reason=reason, psi_deg=psi,
        psi_ambiguous=ambiguous,
        facing=("wall" if (available and not ambiguous) else None),
        usable_for_turning=(available and not ambiguous),
        confidence=conf, sigma_psi_deg=sigma, strict_usable=False)


def naive_seq(true_phi=37.0, yaws=(0, 10, 20, 30, 40, 50), ambiguous=False):
    """Observations of a fixed wall while the robot turns; psi = yaw - phi (D17)."""
    return [obs(g.fold180_deg(y - true_phi), ambiguous=ambiguous) for y in yaws], yaws


def main() -> int:
    all_ok = True
    say("selfcheck_tracker.py -- D22 temporal fusion unit tests")
    say("run: myenv/bin/python plugins/visual_angle/selfcheck_tracker.py")
    say()

    # ---------------------------------------------------------------- T1
    say("T1. yaw compensation: a fixed wall + rotating robot -> stable absolute state")
    true_phi = 37.0
    seq, yaws = naive_seq(true_phi, yaws=(-60, -40, -20, 0, 20, 40, 60, 80))
    tr = T.WallAngleTracker()
    errs, dir_errs = [], []
    for o, y in zip(seq, yaws):
        st = tr.update_with_result(o, y)
        gt_psi = g.fold180_deg(y - true_phi)
        errs.append(abs(g.fold180_deg(st.psi_deg - gt_psi)))
        dir_errs.append(abs(g.fold180_deg(st.absolute_dir_deg - true_phi)))
    say("   input psi changes with yaw (%.1f..%.1f deg); fused absolute err max %.3f deg"
        % (min(g.fold180_deg(y - true_phi) for y in yaws),
           max(g.fold180_deg(y - true_phi) for y in yaws), max(dir_errs)))
    say("   fused psi error vs GT: %s" % ", ".join("%.3f" % e for e in errs))
    all_ok &= check("T1_yaw_compensation",
                    max(dir_errs) <= 0.5 and max(errs) <= 0.5,
                    "max |state-phi|=%.3f deg (tol 0.5), max |psi psi_gt|=%.3f deg"
                    % (max(dir_errs), max(errs)))
    # rotation invariance: rotating the whole input by +90 deg leaves the state alone
    seq2 = [obs(g.fold180_deg((y + 90) - true_phi)) for y in yaws]
    tr2 = T.WallAngleTracker()
    for o, y in zip(seq2, [y + 90 for y in yaws]):
        st2 = tr2.update_with_result(o, y)
    all_ok &= check("T1_rotation_invariance",
                    abs(g.fold180_deg(st2.absolute_dir_deg - tr.state_dir_deg)) <= 0.5,
                    "state shift %.4f deg (tol 0.5)"
                    % abs(g.fold180_deg(st2.absolute_dir_deg - tr.state_dir_deg)))
    say()

    # ---------------------------------------------------------------- T2
    say("T2. outlier rejection: a wrong-family (+90 deg) observation must not drag state")
    seq, yaws = naive_seq(10.0, yaws=(0, 10, 20, 30), ambiguous=False)
    tr = T.WallAngleTracker()
    for o, y in zip(seq, yaws):
        tr.update_with_result(o, y)
    phi_before = tr.state_dir_deg
    sig_before = tr.state_sigma_deg
    acc_before = tr._n_accepted
    flip = obs(g.fold180_deg(seq[-1].psi_deg + 90.0))    # 90 deg off
    st = tr.update_with_result(flip, yaws[-1])
    say("   state before %.3f (sigma %.3f); flip observation residual=%.1f deg, accepted=%s"
        % (phi_before, sig_before, st.observation["residual_deg"],
           st.observation["accepted"]))
    all_ok &= check("T2_flip_rejected",
                    st.observation["rejected"] is True and tr._n_rejected == 1
                    and tr._n_accepted == acc_before,
                    "rejected=%s n_rejected=%d"
                    % (st.observation["rejected"], tr._n_rejected))
    all_ok &= check("T2_state_unchanged",
                    abs(g.fold180_deg(tr.state_dir_deg - phi_before)) <= 0.05,
                    "state shift %.4f deg (tol 0.05)"
                    % abs(g.fold180_deg(tr.state_dir_deg - phi_before)))
    all_ok &= check("T2_sigma_inflated", tr.state_sigma_deg > sig_before,
                    "sigma %.3f -> %.3f" % (sig_before, tr.state_sigma_deg))
    say()

    # ---------------------------------------------------------------- T3
    say("T3. unavailable frames do not pollute the state")
    seq, yaws = naive_seq(25.0, yaws=(0, 10), ambiguous=False)
    tr = T.WallAngleTracker()
    for o, y in zip(seq, yaws):
        tr.update_with_result(o, y)
    snap = tr.state()
    for _ in range(3):
        st = tr.update_with_result(obs(None, available=False, reason="too_few_lines"), 0.0)
    say("   state before %s" % json.dumps(snap, default=str))
    say("   state after  %s" % json.dumps(tr.state(), default=str))
    state_keys = ("absolute_dir_deg", "sigma_deg", "n_accepted", "n_rejected",
                  "two_family_support", "single_family_support")
    same = all(abs((tr.state()[k] or 0) - (snap[k] or 0)) < 1e-12
               for k in state_keys)
    all_ok &= check("T3_state_untouched", same and tr._n_unavailable == 3,
                    "state fields identical=%s n_unavailable=%d"
                    % (same, tr._n_unavailable))
    all_ok &= check("T3_hold_output",
                    st.available is True and st.reason == "hold"
                    and st.observation.get("accepted") is False,
                    "available=%s reason=%s" % (st.available, st.reason))
    # real update(image) path with a blank frame -> estimator unavailable, same rules
    import cv2
    tr2 = T.WallAngleTracker(T.TrackerConfig(mode="A", f_px=291.535))
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    st_blank = tr2.update(blank, yaw_deg=12.0)
    all_ok &= check("T3_blank_image_no_state",
                    st_blank.available is False and tr2.state_sigma_deg is None,
                    "available=%s reason=%s" % (st_blank.available, st_blank.reason))
    say()

    # ---------------------------------------------------------------- T4
    say("T4. D24 preserved: single-family support stays ambiguous, two-family resolves")
    tr = T.WallAngleTracker()
    for y in (0, 10, 20, 30, 40):
        st = tr.update_with_result(obs(g.fold180_deg(y - 15.0), ambiguous=True), y)
    say("   after 5 single-family obs: ambiguous=%s facing=%s turning=%s"
        % (st.psi_ambiguous, st.facing, st.usable_for_turning))
    ok1 = (st.psi_ambiguous is True and st.facing is None
           and st.usable_for_turning is False)
    for y in (50, 60, 70):
        st = tr.update_with_result(obs(g.fold180_deg(y - 15.0), ambiguous=False), y)
    say("   after 3 two-family obs:   ambiguous=%s facing=%s turning=%s"
        % (st.psi_ambiguous, st.facing, st.usable_for_turning))
    ok2 = (st.psi_ambiguous is False and st.facing == "wall"
           and st.usable_for_turning is True)
    all_ok &= check("T4_single_family_ambiguous", ok1, "")
    all_ok &= check("T4_two_family_resolved", ok2, "")
    say()

    # ---------------------------------------------------------------- T5
    say("T5. reset() and re-acquisition after a run of rejected observations")
    tr = T.WallAngleTracker()
    for y in (0, 10):
        tr.update_with_result(obs(g.fold180_deg(y - 5.0)), y)
    have = tr.has_state
    tr.reset()
    all_ok &= check("T5_reset", (not tr.has_state) and tr.state_dir_deg is None,
                    "has_state %s -> %s" % (have, tr.has_state))
    # initialise on the old wall (phi=+5), then feed 5 consecutive 90-deg flips:
    # each is rejected, and the 5th re-acquires the state to the new wall.
    tr.update_with_result(obs(g.fold180_deg(0.0 - 5.0)), 0.0)
    observed = 0
    st = None
    for y in (20, 30, 40, 50, 60):
        st = tr.update_with_result(obs(g.fold180_deg(y - 95.0)), y)
        observed += 1
    expected = g.fold180_deg(95.0)
    say("   after %d flips: reacquired=%s state=%.1f deg (fold180(95)=%.1f) rejects=%d"
        % (observed, st.reacquired, tr.state_dir_deg, expected, st.n_rejected))
    all_ok &= check("T5_reacquire", st.reacquired is True
                    and abs(g.fold180_deg(tr.state_dir_deg - expected)) <= 1.0,
                    "state=%.2f (target %.2f) reacquired=%s"
                    % (tr.state_dir_deg, expected, st.reacquired))
    say()

    # ---------------------------------------------------------------- T6
    say("T6. determinism: same sequence twice -> identical outputs (D27 spirit)")
    seq, yaws = naive_seq(33.3, yaws=(-30, -15, 0, 15, 30), ambiguous=False)
    outs = []
    for _ in range(2):
        tr = T.WallAngleTracker()
        outs.append([tr.update_with_result(o, y) for o, y in zip(seq, yaws)])
    same = all(
        (a.psi_deg == b.psi_deg and a.sigma_deg == b.sigma_deg
         and a.psi_ambiguous == b.psi_ambiguous and a.n_accepted == b.n_accepted
         and a.n_rejected == b.n_rejected)
        for a, b in zip(outs[0], outs[1]))
    all_ok &= check("T6_determinism", same, "psi/sigma/flags identical=%s" % same)
    say()

    # ---------------------------------------------------------------- T7
    say("T7. covariance falls on consistent observations, rises on disagreement")
    tr = T.WallAngleTracker(T.TrackerConfig(gate_min_deg=15.0))
    sigmas = []
    for y in (0, 10, 20, 30, 40, 50):
        st = tr.update_with_result(obs(g.fold180_deg(y - 20.0)), y)
        sigmas.append(st.sigma_deg)
    say("   sigma after each consistent frame: %s"
        % ", ".join("%.3f" % s for s in sigmas))
    falling = all(sigmas[i + 1] < sigmas[i] + 1e-9 for i in range(len(sigmas) - 1))
    sig0 = sigmas[-1]
    # disagreement = an observation outside the gate: it must be rejected and
    # inflate sigma (the in-gate circular mean adds precision by design)
    st = tr.update_with_result(obs(g.fold180_deg(50.0 - 20.0 + 90.0)), 50)
    say("   after one 90-deg-off observation: accepted=%s sigma %.3f -> %.3f"
        % (st.observation.get("accepted"), sig0, st.sigma_deg))
    rising_ok = (st.observation.get("accepted") is False
                 and st.sigma_deg > sig0)
    all_ok &= check("T7_sigma_falls", falling, "strictly falling=%s" % falling)
    all_ok &= check("T7_sigma_rises", rising_ok,
                    "rejected=%s sigma %.3f -> %.3f"
                    % (st.observation.get("accepted"), sig0, st.sigma_deg))
    say()

    report["pass"] = bool(all_ok)
    (OUT / "selfcheck_tracker_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "selfcheck_tracker_report.txt").write_text(
        "\n".join(text) + "\n", encoding="utf-8")
    say("RESULT: %s" % ("PASS" if all_ok else "FAIL"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
