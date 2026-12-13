"""bench_tracker.py -- evaluation of the D22 temporal fusion (WallAngleTracker).

One command:

    myenv/bin/python plugins/visual_angle/bench_tracker.py

Data sources
------------
* **synthetic (truth sigma=0)**: reuses the frames rendered by `bench_synth.py`
  (`out/synth_apt_0/`), no re-render needed.  A "sequence" is a run of frames whose
  ground-truth *front wall* is the same (robot turning in place, or walking between
  positions while that wall stays ahead), fed in yaw order.  The yaw fed to the
  tracker is the benchmark's exact camera yaw (perfect odometry; yaw noise is NOT
  modelled).  Per-frame estimator results carry the D18 prior (= deployment mode).
  The visual-only (no prior) stream is reported as a diagnostic: without the lidar
  prior the single-frame output can describe the perpendicular wall family (~90 deg
  away) for oblique frames, which temporal fusion cannot repair -- that is a family
  selection problem, not a temporal one.
* **real photos (no truth)**: the same 20 gallery photos and 8 perturbations as
  `bench_real.py`; the camera is static, so yaw=0 and stability (not accuracy) is
  measured.

Metrics (see METRICS.md section J)
  A. synthetic: per-frame error single-frame vs fused (median/p90/max/flip rate),
     coverage, signed bias (not only spread), convergence after frames 1/2/3/5/10;
  A4. full 36-frame yaw sweeps (wall switches) -> re-acquisition; ablations;
  A5. visual-only diagnostic (why the D18 prior is a prerequisite);
  B. real photos: stability (D28 three columns) single-frame vs fused + flip frames;
  C. ablations: no outlier rejection, no yaw compensation;
  D. latency: tracker increment and total per frame.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import types

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2                                  # noqa: E402
import bench_real as BR                     # noqa: E402
import estimator as E                       # noqa: E402
import geometry as g                        # noqa: E402
import tracker as T                         # noqa: E402

OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20260101
MIN_SEG = 5
CONV_FRAMES = (1, 2, 3, 5, 10)


# --------------------------------------------------------------------------
def stats(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "median": round(float(np.median(v)), 3),
            "p90": round(float(np.percentile(v, 90)), 3),
            "max": round(float(v.max()), 3),
            "min": round(float(v.min()), 3),
            "mean": round(float(v.mean()), 3)}


def circ_sd(vals):
    return BR.circ_sd_mod180([x for x in vals if x is not None])


def flip_rate(errs):
    if not errs:
        return None
    return round(sum(1 for e in errs if e > 15.0) / len(errs), 4)


def nearest_wall_err(state_dir, wall_dirs):
    if state_dir is None or not wall_dirs:
        return None
    return min(abs(g.fold180_deg(state_dir - d)) for d in wall_dirs)


def load_synth(data_dir: Path):
    gt_path = data_dir / "ground_truth.json"
    if not gt_path.exists():
        raise SystemExit("synthetic frames missing at %s -- run bench_synth.py first"
                         % data_dir)
    return json.loads(gt_path.read_text(encoding="utf-8"))


def synth_results(doc, data_dir: Path, f_true: float):
    """One estimator run per GT-valid frame: visual only and with the D18 prior."""
    out = []
    for fr in doc["frames"]:
        if fr.get("psi_folded_deg") is None:
            continue
        bgr = cv2.imread(str(data_dir / fr["file"]), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        t0 = time.perf_counter()
        res0 = E.estimate_wall_angle(bgr, mode="A", f_px=f_true, pitch_deg=0.0)
        dt0 = (time.perf_counter() - t0) * 1000.0
        prior = g.fold180_deg(fr["wall_angle_deg"] + 90.0 - fr["yaw_deg"])
        res1 = E.estimate_wall_angle(bgr, mode="A", f_px=f_true, pitch_deg=0.0,
                                     wall_directions=[prior])
        out.append({"frame": fr, "res_noprior": res0, "res_prior": res1,
                    "est_ms": dt0})
    return out


def wall_key(fr) -> str:
    return "%.1f" % float(fr["wall_angle_deg"])


def build_segments(recs):
    """Constant-front-wall sequences (rot = turning at one position; mixed =
    walking between positions with the same wall ahead).  Deterministic order."""
    by_pos: dict = {}
    for r in recs:
        by_pos.setdefault((round(r["frame"]["x"], 2), round(r["frame"]["y"], 2)),
                          []).append(r)
    rot = []
    for pos, rows in sorted(by_pos.items()):
        rows = sorted(rows, key=lambda r: r["frame"]["yaw_deg"])
        cur = []
        for r in rows:
            if cur and wall_key(cur[-1]["frame"]) != wall_key(r["frame"]):
                if len(cur) >= MIN_SEG:
                    rot.append({"kind": "rot", "position": pos, "rows": cur})
                cur = []
            cur.append(r)
        if len(cur) >= MIN_SEG:
            rot.append({"kind": "rot", "position": pos, "rows": cur})
    by_wall: dict = {}
    for r in recs:
        by_wall.setdefault(wall_key(r["frame"]), []).append(r)
    mixed = []
    for key, rows in sorted(by_wall.items()):
        positions = {(round(r["frame"]["x"], 2), round(r["frame"]["y"], 2))
                     for r in rows}
        if len(positions) < 2 or len(rows) < MIN_SEG:
            continue
        rows = sorted(rows, key=lambda r: (round(r["frame"]["x"], 2),
                                           round(r["frame"]["y"], 2),
                                           r["frame"]["yaw_deg"]))[:12]
        mixed.append({"kind": "mixed", "wall_key": key, "rows": rows})
    return rot, mixed


def eval_sequence(rows, which, cfg):
    """Feed a sequence through a fresh tracker; compare to the folded GT."""
    tr = T.WallAngleTracker(cfg)
    e_single, e_fused, s_single, s_fused = [], [], [], []
    seq = []
    for i, r in enumerate(rows):
        res = r[which]
        st = tr.update_with_result(res, float(r["frame"]["yaw_deg"]))
        gt = float(r["frame"]["psi_folded_deg"])
        if res.available and res.psi_deg is not None:
            e_single.append(abs(g.fold180_deg(res.psi_deg - gt)))
            s_single.append(g.fold180_deg(res.psi_deg - gt))
        if st.available and st.psi_deg is not None:
            e_fused.append(abs(g.fold180_deg(st.psi_deg - gt)))
            s_fused.append(g.fold180_deg(st.psi_deg - gt))
        seq.append({"index": i + 1, "est": res, "fused": st,
                    "fr": r["frame"]})
    return {"seq": seq, "e_single": e_single, "e_fused": e_fused,
            "s_single": s_single, "s_fused": s_fused}


def synth_part(doc, recs, rot, mixed, f_true):
    rep = {"n_frames_total": len(recs), "n_rot_sequences": len(rot),
           "n_mixed_sequences": len(mixed), "min_seq_len": MIN_SEG}
    segs = rot + mixed
    rep["n_sequences"] = len(segs)

    def aggregate(which, cfg):
        e, sgn, conv = [], [], {k: [] for k in CONV_FRAMES}
        paired_single, paired_fused = [], []
        per_seq, tracker_ms = [], []
        n_frames = rej = reacq = 0
        for seg in segs:
            ev = eval_sequence(seg["rows"], which, cfg)
            e += ev["e_fused"]
            sgn += ev["s_fused"]
            for x in ev["seq"]:
                if (x["est"].available and x["est"].psi_deg is not None
                        and x["fused"].available and x["fused"].psi_deg is not None):
                    gt = float(x["fr"]["psi_folded_deg"])
                    paired_single.append(abs(g.fold180_deg(x["est"].psi_deg - gt)))
                    paired_fused.append(abs(g.fold180_deg(x["fused"].psi_deg - gt)))
            n_frames += len(ev["seq"])
            for x in ev["seq"]:
                tracker_ms.append(x["fused"].latency_ms)
                rej += 1 if x["fused"].observation.get("rejected") else 0
                reacq += 1 if x["fused"].reacquired else 0
                if x["index"] in conv and x["fused"].available \
                        and x["fused"].psi_deg is not None:
                    conv[x["index"]].append(
                        abs(g.fold180_deg(x["fused"].psi_deg
                                          - float(x["fr"]["psi_folded_deg"]))))
            per_seq.append({"kind": seg["kind"],
                            "id": seg.get("position", seg.get("wall_key")),
                            "n": len(seg["rows"]),
                            "single": stats(ev["e_single"]),
                            "fused": stats(ev["e_fused"]),
                            "single_flip": flip_rate(ev["e_single"]),
                            "fused_flip": flip_rate(ev["e_fused"])})
        return {"err_deg": stats(e), "flip_rate_gt15": flip_rate(e),
                "signed_mean_deg": round(float(np.mean(sgn)), 4) if sgn else None,
                "signed_median_deg": round(float(np.median(sgn)), 4) if sgn else None,
                "n_frames_in_sequences": n_frames,
                "rejected_obs": rej, "reacquired": reacq,
                "convergence": {str(k): stats(conv[k]) for k in CONV_FRAMES},
                "tracker_latency_ms": stats(tracker_ms),
                "paired": {"n": len(paired_single),
                           "single": stats(paired_single),
                           "fused": stats(paired_fused)},
                "per_sequence": per_seq}

    # controlled outlier injection: replace every 5th observation by a wrong-family
    # (+90 deg) one.  This is a synthetic stress test of the rejection mechanism,
    # clearly labelled; real-photo flips are the natural case (section B).
    def injected_rows(rows):
        out = []
        for i, r in enumerate(rows):
            if i % 5 == 3:
                res = r["res_prior"]
                if res.available and res.psi_deg is not None:
                    fake = types.SimpleNamespace(
                        available=True, reason="ok",
                        psi_deg=g.fold180_deg(res.psi_deg + 90.0),
                        psi_ambiguous=False, facing="wall",
                        usable_for_turning=True, confidence=res.confidence,
                        sigma_psi_deg=res.sigma_psi_deg, strict_usable=False)
                    out.append({"frame": r["frame"], "res_prior": fake,
                                "res_noprior": r["res_noprior"],
                                "est_ms": r["est_ms"], "injected": True})
                    continue
            out.append(dict(r, injected=False))
        return out

    def injection_eval(cfg):
        e, flips, n = [], 0, 0
        for seg in segs:
            tr = T.WallAngleTracker(cfg)
            for r in injected_rows(seg["rows"]):
                st = tr.update_with_result(r["res_prior"],
                                           float(r["frame"]["yaw_deg"]))
                n += 1
                if st.available and st.psi_deg is not None:
                    er = abs(g.fold180_deg(st.psi_deg
                                           - float(r["frame"]["psi_folded_deg"])))
                    e.append(er)
                    flips += 1 if er > 15.0 else 0
        return {"n_frames": n, "err_deg": stats(e),
                "flip_rate_gt15": round(flips / len(e), 4) if e else None}

    # single-frame baseline on the same frames (D18-prior stream)
    e_s, s_s = [], []
    for seg in segs:
        for r in seg["rows"]:
            res = r["res_prior"]
            gt = float(r["frame"]["psi_folded_deg"])
            if res.available and res.psi_deg is not None:
                e_s.append(abs(g.fold180_deg(res.psi_deg - gt)))
                s_s.append(g.fold180_deg(res.psi_deg - gt))
    rep["single"] = {"err_deg": stats(e_s), "flip_rate_gt15": flip_rate(e_s),
                     "signed_mean_deg": round(float(np.mean(s_s)), 4) if s_s else None,
                     "signed_median_deg": round(float(np.median(s_s)), 4)
                     if s_s else None}
    rep["fused"] = aggregate("res_prior", T.TrackerConfig())
    rep["ablation_no_yaw"] = aggregate("res_prior",
                                       T.TrackerConfig(yaw_compensation=False))
    rep["ablation_no_reject"] = aggregate("res_prior",
                                          T.TrackerConfig(outlier_reject=False))
    rep["latency"] = {"tracker_update_ms": rep["fused"]["tracker_latency_ms"],
                      "estimator_single_frame_ms": stats([r["est_ms"] for r in recs])}
    rep["injected_outliers"] = {
        "note": "controlled stress test: every 5th observation is replaced by a "
                "wrong-family (+90 deg) reading; NOT real data",
        "default": injection_eval(T.TrackerConfig()),
        "no_outlier_reject": injection_eval(T.TrackerConfig(outlier_reject=False))}

    # diagnostic: visual-only stream (no D18 prior)
    def visual_single():
        e, sgn = [], []
        for seg in segs:
            for r in seg["rows"]:
                res = r["res_noprior"]
                gt = float(r["frame"]["psi_folded_deg"])
                if res.available and res.psi_deg is not None:
                    e.append(abs(g.fold180_deg(res.psi_deg - gt)))
                    sgn.append(g.fold180_deg(res.psi_deg - gt))
        return {"err_deg": stats(e), "flip_rate_gt15": flip_rate(e),
                "signed_mean_deg": round(float(np.mean(sgn)), 4) if sgn else None}
    vf = aggregate("res_noprior", T.TrackerConfig())
    rep["visual_only_diagnostic"] = {
        "note": "no D18 prior: single-frame reference family is ambiguous for oblique "
                "frames (perpendicular wall ~90 deg away); temporal fusion cannot fix "
                "this family-selection problem",
        "single": visual_single(),
        "fused": {"err_deg": vf["err_deg"], "flip_rate_gt15": vf["flip_rate_gt15"]}}

    # full 36-frame yaw sweeps (wall switches -> re-acquisition)
    wall_dirs = sorted({g.fold180_deg(float(w["angle_deg"]) + 90.0)
                        for w in doc.get("walls", [])})
    by_pos = {}
    for r in recs:
        by_pos.setdefault((round(r["frame"]["x"], 2), round(r["frame"]["y"], 2)),
                          []).append(r)

    def sweep_eval(cfg):
        errs, state_errs, flips = [], [], 0
        n_frames = n_reacq = n_rej = 0
        for pos, rows in sorted(by_pos.items()):
            rows = sorted(rows, key=lambda r: r["frame"]["yaw_deg"])
            if len(rows) < MIN_SEG:
                continue
            tr = T.WallAngleTracker(cfg)
            for r in rows:
                st = tr.update_with_result(r["res_prior"],
                                           float(r["frame"]["yaw_deg"]))
                n_frames += 1
                n_reacq += 1 if st.reacquired else 0
                n_rej += 1 if st.observation.get("rejected") else 0
                if st.available and st.psi_deg is not None:
                    e = abs(g.fold180_deg(st.psi_deg
                                          - float(r["frame"]["psi_folded_deg"])))
                    errs.append(e)
                    flips += 1 if e > 15.0 else 0
                se = nearest_wall_err(st.absolute_dir_deg, wall_dirs)
                if se is not None:
                    state_errs.append(se)
        return {"n_frames": n_frames, "n_reacquired": n_reacq,
                "n_rejected_obs": n_rej,
                "err_vs_gt_front_wall_deg": stats(errs),
                "flip_rate_gt15": round(flips / len(errs), 4) if errs else None,
                "state_err_vs_nearest_gt_wall_deg": stats(state_errs)}
    rep["full_sweep"] = {"n_positions": len(by_pos),
                         "default": sweep_eval(T.TrackerConfig()),
                         "no_outlier_reject": sweep_eval(
                             T.TrackerConfig(outlier_reject=False)),
                         "no_yaw_compensation": sweep_eval(
                             T.TrackerConfig(yaw_compensation=False))}
    return rep


def real_part():
    rng = np.random.default_rng(SEED)
    files = sorted(p for p in Path(BR.SRC).iterdir()
                   if p.suffix.lower() in BR.IMG_EXT)
    imgs = []
    for p in files:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        runs = [("base", E.estimate_wall_angle(bgr, mode="B"))]
        for name in BR.VARIANT_NAMES:
            raw = BR.perturb(bgr, name, rng)
            runs.append((name, E.estimate_wall_angle(raw, mode="B")))
        base_psi = runs[0][1].psi_deg if runs[0][1].available else None
        if base_psi is None:
            imgs.append({"name": p.name, "skipped": "base unavailable"})
            continue

        def run_tracker(cfg):
            tr = T.WallAngleTracker(cfg)
            out = []
            for _name, r in runs:
                st = tr.update_with_result(r, 0.0)
                if st.available and st.psi_deg is not None:
                    out.append(st.psi_deg)
            return out

        single_psis = [r.psi_deg for _n, r in runs
                       if r.available and r.psi_deg is not None]
        fused_psis = run_tracker(T.TrackerConfig())
        noreject_psis = run_tracker(T.TrackerConfig(outlier_reject=False))

        def flips(psis):
            return sum(1 for psi in psis
                       if abs(BR.circ_diff_mod180(psi, base_psi)) > 15.0)
        imgs.append({
            "name": p.name,
            "n_single": len(single_psis), "n_fused": len(fused_psis),
            "single_sd_deg": (round(circ_sd(single_psis), 3)
                              if circ_sd(single_psis) is not None else None),
            "fused_sd_deg": (round(circ_sd(fused_psis), 3)
                             if circ_sd(fused_psis) is not None else None),
            "noreject_sd_deg": (round(circ_sd(noreject_psis), 3)
                                if circ_sd(noreject_psis) is not None else None),
            "single_flips": flips(single_psis),
            "fused_flips": flips(fused_psis),
            "noreject_flips": flips(noreject_psis),
            "base_psi_deg": round(base_psi, 3)})

    def col(key):
        return [r.get(key) for r in imgs if r.get(key) is not None]
    return {"n_images": len(imgs),
            "single_sd_deg": stats(col("single_sd_deg")),
            "fused_sd_deg": stats(col("fused_sd_deg")),
            "noreject_sd_deg": stats(col("noreject_sd_deg")),
            "single_flip_frames": int(sum(r.get("single_flips", 0) for r in imgs)),
            "fused_flip_frames": int(sum(r.get("fused_flips", 0) for r in imgs)),
            "noreject_flip_frames": int(sum(r.get("noreject_flips", 0) for r in imgs)),
            "per_image": imgs}


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default="apt_0")
    ap.add_argument("--data", default=None)
    ap.add_argument("--no-real", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data) if args.data else OUT / ("synth_" + args.scene)
    doc = load_synth(data_dir)
    f_true = float(doc["camera"]["focal_px"])
    t0 = time.perf_counter()
    text: list[str] = []

    def say(s=""):
        text.append(s)
        print(s)

    cfg = T.TrackerConfig()
    say("bench_tracker.py -- D22 temporal fusion evaluation")
    say("run: myenv/bin/python plugins/visual_angle/bench_tracker.py")
    say("synthetic: %s (ReplicaCAD frames from bench_synth.py, GT sigma=0)" % data_dir)
    say("real photos: %s (no GT; static camera, yaw=0)" % BR.SRC)
    say()

    recs = synth_results(doc, data_dir, f_true)
    rot, mixed = build_segments(recs)
    rep = {"script": "plugins/visual_angle/bench_tracker.py",
           "run_command": "myenv/bin/python plugins/visual_angle/bench_tracker.py",
           "seed": SEED,
           "data_source": "ReplicaCAD synthetic benchmark (truth sigma=0) + gallery "
                          "photos (no truth)",
           "tracker_config": {
               "fusion": "circular (mod 180) precision-weighted mean on the "
                         "rotation-invariant absolute wall direction phi=yaw-psi",
               "gate_sigma": cfg.gate_sigma, "gate_min_deg": cfg.gate_min_deg,
               "gate_max_deg": cfg.gate_max_deg, "max_rejects": cfg.max_rejects,
               "init_sigma_deg": cfg.init_sigma_deg,
               "obs_sigma": "max(analytic sigma, base_conf_sigma*(1-conf)+min_obs_sigma)",
               "odometry": "synthetic uses the benchmark's exact camera yaw (perfect "
                           "odometry); yaw noise not modelled",
               "d24": "only two-family support resolves facing; single-family support "
                      "stays psi_ambiguous=True / not usable for turning"},
           "synth": synth_part(doc, recs, rot, mixed, f_true)}
    S = rep["synth"]
    say("[synthetic] frames=%d, sequences=%d (rot %d + mixed %d)"
        % (S["n_frames_total"], S["n_sequences"], S["n_rot_sequences"],
           S["n_mixed_sequences"]))
    say("   constant-front-wall sequences (turning/walking); per-frame D18 prior =")
    say("   deployment mode; yaw = exact benchmark yaw (perfect odometry)")
    say()
    say("== A. per-frame error in sequences: single-frame vs fused")
    say("   %-15s %5s %9s %9s %9s %9s %12s"
        % ("", "n", "median", "p90", "max", "flip>15", "signed_mean"))
    for label, key in (("single-frame", "single"), ("fused (tracker)", "fused")):
        e = S[key]
        say("   %-15s %5d %9.3f %9.3f %9.3f %9.1f%% %+12.3f"
            % (label, e["err_deg"]["n"], e["err_deg"]["median"],
               e["err_deg"]["p90"], e["err_deg"]["max"],
               100 * (e["flip_rate_gt15"] or 0), e["signed_mean_deg"] or 0))
    say("   fused covers %d frames vs single-frame available %d; rejected obs=%d, "
        "re-acquired=%d"
        % (S["fused"]["n_frames_in_sequences"], S["single"]["err_deg"]["n"],
           S["fused"]["rejected_obs"], S["fused"]["reacquired"]))
    pr = S["fused"]["paired"]
    say("   paired (frames where both exist, n=%d): single median=%s p90=%s | "
        "fused median=%s p90=%s"
        % (pr["n"], pr["single"].get("median"), pr["single"].get("p90"),
           pr["fused"].get("median"), pr["fused"].get("p90")))
    say()
    say("== A2. convergence within a sequence (error after frame k)")
    say("   %-4s %6s %9s %9s"
        % ("k", "n", "fused_med", "fused_p90"))
    for k, d in S["fused"]["convergence"].items():
        say("   %-4s %6d %9s %9s" % (k, d.get("n", 0), d.get("median"), d.get("p90")))
    say()
    say("== C1. ablation: no yaw compensation (fuse psi directly)")
    e = S["ablation_no_yaw"]
    say("   n=%d median=%s p90=%s max=%s flip=%.1f%%"
        % (e["err_deg"].get("n", 0), e["err_deg"].get("median"),
           e["err_deg"].get("p90"), e["err_deg"].get("max"),
           100 * (e["flip_rate_gt15"] or 0)))
    say("== C2a. controlled outlier injection (every 5th obs replaced by +90 deg)")
    for label, key in (("default", "default"), ("no rejection", "no_outlier_reject")):
        e = S["injected_outliers"][key]
        say("   %-14s n=%d median=%s p90=%s max=%s flip=%.1f%%"
            % (label, e["n_frames"], e["err_deg"].get("median"),
               e["err_deg"].get("p90"), e["err_deg"].get("max"),
               100 * (e["flip_rate_gt15"] or 0)))
    say("== C2b. ablation: no outlier rejection (same clean sequences)")
    e = S["ablation_no_reject"]
    say("   n=%d median=%s p90=%s max=%s flip=%.1f%%"
        % (e["err_deg"].get("n", 0), e["err_deg"].get("median"),
           e["err_deg"].get("p90"), e["err_deg"].get("max"),
           100 * (e["flip_rate_gt15"] or 0)))
    say()
    fs = S["full_sweep"]
    say("== A3. full 36-frame yaw sweeps (fast turning across wall switches)")
    say("   state error vs the NEAREST GT wall (the fused state must stay a real "
        "wall), plus rejection diagnostics:")
    for label, key in (("default (reject+reacquire)", "default"),
                       ("no outlier rejection", "no_outlier_reject"),
                       ("no yaw compensation", "no_yaw_compensation")):
        d = fs[key]
        se = d["state_err_vs_nearest_gt_wall_deg"]
        say("   %-26s n=%3d state median=%s p90=%s max=%s rej=%d reacq=%d"
            % (label, se.get("n", 0), se.get("median"), se.get("p90"),
               se.get("max"), d["n_rejected_obs"], d["n_reacquired"]))
    say("   error vs the *current* GT front wall is NOT reported as a fusion metric:")
    say("   yaw steps 10 deg/frame so the front wall switches every ~5 frames; a")
    say("   tracker that intentionally holds its wall cannot follow that target.")
    say()
    vd = S["visual_only_diagnostic"]
    say("== A4. diagnostic: visual-only stream (NO D18 prior)")
    say("   single: median=%s p90=%s flip=%.1f%% | fused: median=%s flip=%.1f%%"
        % (vd["single"]["err_deg"].get("median"),
           vd["single"]["err_deg"].get("p90"),
           100 * (vd["single"]["flip_rate_gt15"] or 0),
           vd["fused"]["err_deg"].get("median"),
           100 * (vd["fused"]["flip_rate_gt15"] or 0)))
    say("   -> without the prior both are ~90 deg off for oblique frames: wrong wall "
        "FAMILY is not a temporal problem")
    say()

    if not args.no_real:
        R = real_part()
        rep["real"] = R
        say("== B. real photos (static camera, yaw=0, no GT): stability (D28 3 cols)")
        say("   %-18s %9s %9s %9s" % ("", "median", "p90", "max"))
        for label, key in (("single-frame", "single_sd_deg"),
                           ("fused (tracker)", "fused_sd_deg"),
                           ("no rejection", "noreject_sd_deg")):
            d = R[key]
            say("   %-18s %9s %9s %9s"
                % (label, d.get("median"), d.get("p90"), d.get("max")))
        say("   flip frames (>15 deg vs baseline): single=%d fused=%d noreject=%d"
            % (R["single_flip_frames"], R["fused_flip_frames"],
               R["noreject_flip_frames"]))
        rep["real_summary"] = {
            "single_sd_deg": R["single_sd_deg"], "fused_sd_deg": R["fused_sd_deg"],
            "noreject_sd_deg": R["noreject_sd_deg"],
            "single_flip_frames": R["single_flip_frames"],
            "fused_flip_frames": R["fused_flip_frames"],
            "noreject_flip_frames": R["noreject_flip_frames"]}
    say()

    L = S["latency"]
    rep["elapsed_s"] = round(time.perf_counter() - t0, 1)
    say("== D. latency")
    say("   tracker increment: median=%.4f ms p90=%.4f ms max=%.4f ms"
        % (L["tracker_update_ms"].get("median", 0),
           L["tracker_update_ms"].get("p90", 0), L["tracker_update_ms"].get("max", 0)))
    say("   estimator single frame (mode A, 640x360): median=%.3f ms"
        % L["estimator_single_frame_ms"].get("median", 0))
    say()
    say("NOTE: synthetic numbers use the exact benchmark yaw as odometry; truth is "
        "sigma=0. Do not mix with the real-photo table.")
    (OUT / "bench_tracker_report.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / "bench_tracker_report.txt").write_text(
        "\n".join(text) + "\n", encoding="utf-8")
    print("written %s" % (OUT / "bench_tracker_report.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
