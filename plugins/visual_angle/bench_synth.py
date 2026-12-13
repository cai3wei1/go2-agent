"""bench_synth.py -- absolute angle accuracy on the ReplicaCAD synthetic benchmark (D25).

    myenv/bin/python plugins/visual_angle/bench_synth.py --scene apt_0

Read-only data source: /home/student/replicacad-bench (rendered frames + reports
stay under this plugin's out/).  Ground truth is computed from the exact camera
pose and wall geometry: truth sigma = 0.

Angle: D17/D24 folded psi; every score compares the estimator's folded psi with
ground_truth.json psi_folded_deg (unfolded truth is never used for scoring).

Family selection vs geometry: the two detected wall families are perpendicular, so
their folded psi differ by 90 deg.  The truth refers to the wall in front of the
camera; choosing which detected family that is needs external information.  The
project's answer is the D18 lidar prior, so:
  * PRIMARY table = mode A + D18 prior.  The prior is simulated as the exact wall
    normal bearing from the benchmark geometry: a perfect, zero-error lidar proxy.
    It isolates the visual geometry accuracy and is an UPPER BOUND for the
    integrated system (a +-2 deg noisy prior variant is also reported).
  * SECONDARY = without prior (the estimator's own deterministic reference rule);
    its error is dominated by picking the wrong wall family (~90 deg).
  * ORACLE (diagnostic) = best of the detected families vs GT.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import cv2                                  # noqa: E402
import estimator as E                       # noqa: E402
import geometry as g                        # noqa: E402

OUT = HERE / "out"
OUT.mkdir(parents=True, exist_ok=True)

BENCH_ROOT = Path("/home/student/replicacad-bench")
SCENE = "apt_0"
YAW_STEP = 10.0
SEED = 20260101

# 8 positions x 36 yaws = 288 rendered frames; 239 have a wall in the heading ray
# (>=200 GT-valid frames).  Positions chosen deterministically (METRICS.md I.1).
DEFAULT_POSITIONS = (
    (-0.18, 0.94), (1.02, 1.54), (1.62, 2.74), (3.42, 3.94),
    (-1.98, 0.34), (0.42, -5.66), (2.82, -7.46), (0.42, -7.46),
)
F_SCALES = (0.98, 1.02, 0.95, 1.05, 0.90, 1.10)
F_SCALE_LABELS = {0.98: "f x0.98 (-2%)", 1.02: "f x1.02 (+2%)",
                  0.95: "f x0.95 (-5%)", 1.05: "f x1.05 (+5%)",
                  0.90: "f x0.90 (-10%)", 1.10: "f x1.10 (+10%)"}
PRIOR_NOISE_DEG = 2.0
PRIOR_NOISE_TRIALS = 5


# --------------------------------------------------------------------------
def ensure_rendered(data_dir: Path, scene: str, positions, yaw_step: float,
                    force: bool, bench_root: Path) -> dict:
    gt_path = data_dir / "ground_truth.json"
    if gt_path.exists() and not force:
        return json.loads(gt_path.read_text(encoding="utf-8"))
    if not bench_root.exists():
        raise SystemExit("replicacad-bench not found at %s" % bench_root)
    sys.path.insert(0, str(bench_root))
    from src import fetch, scene as scene_mod, render, walls   # noqa: E402

    print("[render] building %s ..." % scene)
    info = fetch.ensure_scene(scene, bench_root / "assets", verbose=False)
    built = scene_mod.build(info["config"], info["stage"], info["lighting"],
                            bench_root / "assets")
    wall_list = walls.dedupe_walls(walls.extract_walls(built.stage))
    yaws = [-180.0 + k * yaw_step for k in range(int(round(360.0 / yaw_step)))]
    poses = [{"x": x, "y": y, "yaw_deg": yaw} for (x, y) in positions for yaw in yaws]
    print("[render] %d poses -> %s" % (len(poses), data_dir))
    doc = render.render_sweep(built, data_dir, poses, wall_list=wall_list,
                              scene_name=scene)
    print("[render] frames: %d, wall in view: %d"
          % (len(doc["frames"]),
             sum(1 for f in doc["frames"] if f.get("psi_deg") is not None)))
    return doc


def err_deg(psi_est, gt_folded):
    return abs(g.fold180_deg(psi_est - gt_folded))


def stats(vals) -> dict:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "median": round(float(np.median(v)), 3),
            "p90": round(float(np.percentile(v, 90)), 3),
            "max": round(float(v.max()), 3),
            "mean": round(float(v.mean()), 3)}


def bucket_of(abs_gt: float) -> str:
    if abs_gt <= 30.0:
        return "|psi_gt|<=30"
    if abs_gt <= 60.0:
        return "30<|psi_gt|<=60"
    return "|psi_gt|>60"


def prior_normal_bearing_deg(frame) -> float:
    """Perfect-lidar proxy: wall normal bearing in robot frame, deg mod 180.

    n_rel = wall_angle_deg + 90 - yaw_deg (mod 180); derived from the benchmark
    geometry, not from the psi answer.
    """
    return g.fold180_deg(frame["wall_angle_deg"] + 90.0 - frame["yaw_deg"])


def family_candidates(res, f_px, pitch_deg=0.0, cx=320.0):
    out = []
    for vp in res.vps:
        if vp is None:
            continue
        e = g.psi_from_vp(vp[0], f_px, pitch_deg, g.POSTURE_STANDING,
                          principal_x=cx)
        if e.available:
            out.append(e)
    return out


def summarize_result(res, gt):
    return {
        "available": res.available, "reason": res.reason,
        "psi_deg": res.psi_deg, "psi_ambiguous": res.psi_ambiguous,
        "facing": res.facing, "strict_usable": res.strict_usable,
        "sigma_psi_deg": res.sigma_psi_deg, "f_px": res.f_px,
        "f_over_w": res.f_over_w, "n_families": res.n_families,
        "n_inliers": list(res.n_inliers), "coverage": res.coverage,
        "confidence": round(res.confidence, 4),
        "solver_degraded": res.solver_degraded,
        "latency_ms": res.latency_ms,
        "err_deg": (round(err_deg(res.psi_deg, gt), 4)
                    if res.available and res.psi_deg is not None else None),
        "vps": [[round(v[0], 2), round(v[1], 2)] if v else None for v in res.vps],
    }


# --------------------------------------------------------------------------
def main() -> int:
    global BENCH_ROOT
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default=SCENE)
    ap.add_argument("--bench-root", default=str(BENCH_ROOT))
    ap.add_argument("--data", default=None)
    ap.add_argument("--yaw-step", type=float, default=YAW_STEP)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()
    BENCH_ROOT = Path(args.bench_root)
    data_dir = Path(args.data) if args.data else OUT / ("synth_" + args.scene)
    data_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    rng = np.random.default_rng(SEED)
    report = {
        "script": "plugins/visual_angle/bench_synth.py",
        "run_command": "myenv/bin/python plugins/visual_angle/bench_synth.py "
                       "--scene %s" % args.scene,
        "seed": SEED,
        "data_source": "ReplicaCAD synthetic benchmark (replicacad-bench, read-only "
                       "%s); ground truth computed from the exact camera pose and wall "
                       "geometry, sigma=0" % str(BENCH_ROOT),
        "scene": args.scene, "yaw_step_deg": args.yaw_step,
        "positions": [list(p) for p in DEFAULT_POSITIONS],
        "angle": "D17/D24 folded psi (-90,90]; 0=facing wall, +-90=parallel; "
                 "scored against psi_folded_deg only",
        "prior": "D18 prior = exact wall-normal bearing from benchmark geometry "
                 "(perfect zero-error lidar proxy); primary table is an upper bound",
        "frames": [],
    }
    text: list[str] = []

    def say(s=""):
        text.append(s)

    say("bench_synth.py -- ReplicaCAD synthetic benchmark (truth sigma=0)")
    say("run: myenv/bin/python plugins/visual_angle/bench_synth.py --scene %s" % args.scene)
    say("data: %s (read-only); frames under %s" % (BENCH_ROOT, data_dir))
    say("D17/D24 folded psi; scored against psi_folded_deg (unfolded truth not used)")
    say()
    if args.no_render and not (data_dir / "ground_truth.json").exists():
        raise SystemExit("ground truth missing and --no-render given")
    doc = ensure_rendered(data_dir, args.scene, DEFAULT_POSITIONS, args.yaw_step,
                          args.render, BENCH_ROOT)
    cam = doc["camera"]
    f_true = float(cam["focal_px"])
    W = int(round(cam["principal_point"][0] * 2))
    cx = float(cam["principal_point"][0])
    frames = doc["frames"]
    report["camera"] = {"hfov_deg": cam["hfov_deg"], "focal_px": f_true,
                        "width_px": W,
                        "height_px": int(round(cam["principal_point"][1] * 2)),
                        "pitch_deg": 0.0, "principal_point": cam["principal_point"]}
    report["n_frames_rendered"] = len(frames)
    report["n_frames_with_wall_truth"] = sum(
        1 for fr in frames if fr.get("psi_folded_deg") is not None)
    say("[data] frames rendered: %d, GT-valid (wall in view): %d, focal=%.3f px"
        % (len(frames), report["n_frames_with_wall_truth"], f_true))
    say()

    per_frame = []
    t_est = time.perf_counter()
    for fr in frames:
        gt = fr.get("psi_folded_deg")
        if gt is None:
            continue
        bgr = cv2.imread(str(data_dir / fr["file"]), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        prior = prior_normal_bearing_deg(fr)
        rec = {"file": fr["file"], "x": fr["x"], "y": fr["y"],
               "yaw_deg": fr["yaw_deg"], "psi_gt_deg": fr["psi_deg"],
               "psi_folded_gt_deg": gt, "abs_gt_deg": round(abs(gt), 3),
               "wall_distance_m": fr.get("wall_distance_m"),
               "wall_angle_deg": fr.get("wall_angle_deg"),
               "prior_normal_rel_deg": round(prior, 3),
               "clipped_frac": fr.get("clipped_frac"), "mean_px": fr.get("mean_px")}
        ra = E.estimate_wall_angle(bgr, mode="A", f_px=f_true, pitch_deg=0.0,
                                   wall_directions=[prior])
        rec["A_prior"] = summarize_result(ra, gt)
        ra0 = E.estimate_wall_angle(bgr, mode="A", f_px=f_true, pitch_deg=0.0)
        rec["A_noprior"] = summarize_result(ra0, gt)
        noisy = []
        for _ in range(PRIOR_NOISE_TRIALS):
            p = g.fold180_deg(prior + float(rng.normal(0.0, PRIOR_NOISE_DEG)))
            r = E.estimate_wall_angle(bgr, mode="A", f_px=f_true, pitch_deg=0.0,
                                      wall_directions=[p])
            noisy.append((r.available, r.psi_deg, r.reason))
        e_noisy = [err_deg(p, gt) for ok, p, _ in noisy if ok and p is not None]
        rec["A_noisy_prior"] = {"n_trials": len(noisy),
                                "n_available": sum(1 for ok, _p, _r in noisy if ok),
                                "err_deg": (round(float(np.median(e_noisy)), 4)
                                            if e_noisy else None)}
        rb = E.estimate_wall_angle(bgr, mode="B", wall_directions=[prior])
        rec["B_prior"] = summarize_result(rb, gt)
        rb0 = E.estimate_wall_angle(bgr, mode="B")
        rec["B_noprior"] = summarize_result(rb0, gt)
        fams = family_candidates(ra0, f_true, 0.0, cx)
        oe = [err_deg(e.psi_deg, gt) for e in fams]
        rec["oracle_family_err_deg"] = round(min(oe), 4) if oe else None
        rec["n_family_candidates"] = len(fams)
        if ra.available:
            sens = {}
            for scale in F_SCALES:
                rs = E.estimate_wall_angle(bgr, mode="A", f_px=f_true * scale,
                                           pitch_deg=0.0, wall_directions=[prior])
                sens[F_SCALE_LABELS[scale]] = (
                    round(err_deg(rs.psi_deg, gt), 4)
                    if rs.available and rs.psi_deg is not None else None)
            rec["f_sensitivity_err_deg"] = sens
        per_frame.append(rec)
    report["n_scored_frames"] = len(per_frame)
    report["estimation_wall_s"] = round(time.perf_counter() - t_est, 1)
    say("[estimator] GT-valid frames processed: %d (%.1f s)"
        % (len(per_frame), report["estimation_wall_s"]))
    say()

    M = {"primary": {}, "primary_buckets": {}, "primary_by_ambiguous": {},
         "availability": {}, "flips": {}, "no_prior": {}, "oracle": {},
         "noisy_prior": {}, "mode_b": {}, "f_sensitivity": {}, "latency": {},
         "positions": [], "real_photo_relation": {}}

    def errs(rows, key):
        return [r[key]["err_deg"] for r in rows if r[key].get("err_deg") is not None]

    ap_rows = [r for r in per_frame if r["A_prior"]["available"]]
    e_ap = errs(ap_rows, "A_prior")
    M["primary"] = {"rule": "mode A + D18 prior (perfect lidar proxy)",
                    "err_deg": stats(e_ap), "n_scored": len(e_ap),
                    "flip_rate_gt15": (round(sum(1 for x in e_ap if x > 15.0)
                                             / len(e_ap), 4) if e_ap else None)}
    say("== 1. PRIMARY: mode A, external f=%.3f px, pitch=0, D18 prior" % f_true)
    st = stats(e_ap)
    say("   |psi_est-psi_gt|: n=%d median=%.3f p90=%.3f max=%.3f mean=%.3f deg"
        % (st["n"], st["median"], st["p90"], st["max"], st["mean"]))
    say("   flip (>15 deg): %d/%d = %.1f%%"
        % (sum(1 for x in e_ap if x > 15.0), len(e_ap),
           100 * sum(1 for x in e_ap if x > 15.0) / max(1, len(e_ap))))
    say()

    buckets = {"|psi_gt|<=30": [], "30<|psi_gt|<=60": [], "|psi_gt|>60": []}
    for r in ap_rows:
        e = r["A_prior"].get("err_deg")
        if e is not None:
            buckets[bucket_of(abs(r["psi_folded_gt_deg"]))].append(e)
    M["primary_buckets"] = {k: stats(v) | {
        "flip_rate_gt15": (round(sum(1 for x in v if x > 15.0) / len(v), 4)
                           if v else None)} for k, v in buckets.items()}
    say("== 2. error by GT angle bucket (folded |psi_gt|)")
    for k, v in buckets.items():
        s2 = stats(v)
        if s2["n"]:
            say("   %-16s n=%3d median=%7.3f p90=%7.3f max=%7.3f flip>15=%4.1f%%"
                % (k, s2["n"], s2["median"], s2["p90"], s2["max"],
                   100 * sum(1 for x in v if x > 15.0) / len(v)))
    say()

    for amb in (False, True):
        rows = [r for r in ap_rows if r["A_prior"]["psi_ambiguous"] is amb]
        e = errs(rows, "A_prior")
        M["primary_by_ambiguous"][str(amb)] = stats(e) | {
            "flip_gt15": sum(1 for x in e if x > 15.0)}
        if e:
            s2 = stats(e)
            say("   psi_ambiguous=%-5s n=%3d median=%7.3f p90=%7.3f max=%7.3f"
                % (amb, s2["n"], s2["median"], s2["p90"], s2["max"]))
    say()

    avail = {"available": 0, "strict": 0, "unavailable": 0}
    reasons = {}
    for r in per_frame:
        a = r["A_prior"]
        if a["available"]:
            avail["available"] += 1
            if a.get("strict_usable"):
                avail["strict"] += 1
        else:
            avail["unavailable"] += 1
            reasons[a["reason"]] = reasons.get(a["reason"], 0) + 1
    n_tot = len(per_frame)
    M["availability"] = {"counts": avail, "reasons": reasons, "n_frames": n_tot,
                         "available_rate": round(avail["available"] / max(1, n_tot), 3),
                         "strict_rate": round(avail["strict"] / max(1, n_tot), 3)}
    say("== 3. availability (mode A + prior)")
    say("   available=%d/%d (%.1f%%), strict=%d (%.1f%%), unavailable=%d; reasons=%s"
        % (avail["available"], n_tot, 100 * avail["available"] / max(1, n_tot),
           avail["strict"], 100 * avail["strict"] / max(1, n_tot),
           avail["unavailable"], reasons))
    say()

    flips = [r for r in ap_rows if r["A_prior"].get("err_deg") is not None
             and r["A_prior"]["err_deg"] > 15.0]
    flip_by_bucket, flip_by_pos = {}, {}
    for r in flips:
        k = bucket_of(abs(r["psi_folded_gt_deg"]))
        flip_by_bucket[k] = flip_by_bucket.get(k, 0) + 1
        pos = "(%.2f,%.2f)" % (r["x"], r["y"])
        flip_by_pos[pos] = flip_by_pos.get(pos, 0) + 1
    pos_rows = {}
    for r in ap_rows:
        if r["A_prior"].get("err_deg") is None:
            continue
        pos = "(%.2f,%.2f)" % (r["x"], r["y"])
        pos_rows.setdefault(pos, []).append(r["A_prior"]["err_deg"])
    M["flips"] = {"n": len(flips),
                  "rate": round(len(flips) / max(1, len(ap_rows)), 4),
                  "by_angle_bucket": flip_by_bucket, "by_position": flip_by_pos}
    M["positions"] = [{"position": k, "n": len(v),
                       "median_err_deg": round(float(np.median(v)), 3),
                       "max_err_deg": round(float(np.max(v)), 3),
                       "flip_count": sum(1 for x in v if x > 15.0)}
                      for k, v in sorted(pos_rows.items())]
    say("== 4. flips (error>15deg) and where they concentrate")
    say("   flips=%d/%d (%.1f%%) by bucket=%s by position=%s"
        % (len(flips), len(ap_rows), 100 * len(flips) / max(1, len(ap_rows)),
           flip_by_bucket, flip_by_pos))
    say()

    np_rows = [r for r in per_frame if r["A_noprior"]["available"]]
    e_np = errs(np_rows, "A_noprior")
    e_or = [r["oracle_family_err_deg"] for r in np_rows
            if r.get("oracle_family_err_deg") is not None]
    agree = sum(1 for r in np_rows
                if r["A_noprior"].get("err_deg") is not None
                and r["A_noprior"]["err_deg"] <= 15.0)
    M["no_prior"] = {"rule": E.DEFAULT_CONFIG.reference_rule,
                     "err_deg": stats(e_np), "n_scored": len(e_np),
                     "family_selection_correct_rate": round(
                         agree / max(1, len(e_np)), 4),
                     "flip_rate_gt15": (round(sum(1 for x in e_np if x > 15.0)
                                              / max(1, len(e_np)), 4))}
    M["oracle"] = {"err_deg": stats(e_or),
                   "note": "best of the detected families vs folded GT (upper bound "
                           "of the angle geometry; not deployable)"}
    say("== 5. without D18 prior (default reference rule %r)"
        % E.DEFAULT_CONFIG.reference_rule)
    s2 = stats(e_np)
    say("   n=%d median=%s p90=%s max=%s; family selection correct (err<=15)=%.1f%%"
        % (s2["n"], s2.get("median"), s2.get("p90"), s2.get("max"),
           100 * agree / max(1, len(e_np))))
    s3 = stats(e_or)
    say("   oracle (best family, NOT deployable): n=%d median=%s p90=%s max=%s"
        % (s3["n"], s3.get("median"), s3.get("p90"), s3.get("max")))
    say()

    noisy_err = [r["A_noisy_prior"]["err_deg"] for r in per_frame
                 if r["A_noisy_prior"].get("err_deg") is not None]
    noisy_av = sum(r["A_noisy_prior"]["n_available"] for r in per_frame)
    noisy_tot = sum(r["A_noisy_prior"]["n_trials"] for r in per_frame)
    M["noisy_prior"] = {"sigma_deg": PRIOR_NOISE_DEG,
                        "trials_per_frame": PRIOR_NOISE_TRIALS,
                        "available_rate": round(noisy_av / max(1, noisy_tot), 3),
                        "err_deg": stats(noisy_err)}
    say("== 6. D18 prior +-%.1f deg noise (%d draws/frame): median=%s p90=%s avail=%.1f%%"
        % (PRIOR_NOISE_DEG, PRIOR_NOISE_TRIALS, stats(noisy_err).get("median"),
           stats(noisy_err).get("p90"), 100 * noisy_av / max(1, noisy_tot)))
    say()

    b_rows = [r for r in per_frame if r["B_prior"]["available"]]
    e_b = errs(b_rows, "B_prior")
    e_b0 = errs([r for r in per_frame if r["B_noprior"]["available"]], "B_noprior")
    M["mode_b"] = {"prior_err_deg": stats(e_b),
                   "prior_available": len(b_rows),
                   "prior_available_rate": round(len(b_rows) / max(1, n_tot), 3),
                   "noprior_err_deg": stats(e_b0)}
    say("== 7. mode A vs mode B (self-calibrated f)")
    say("   A+prior: n=%d median=%s p90=%s ; B+prior: n=%d avail=%.1f%% median=%s p90=%s"
        % (stats(e_ap)["n"], stats(e_ap)["median"], stats(e_ap)["p90"],
           stats(e_b)["n"], 100 * len(b_rows) / max(1, n_tot),
           stats(e_b).get("median"), stats(e_b).get("p90")))
    say()

    sens_tab = {}
    for label in F_SCALE_LABELS.values():
        vals = [r["f_sensitivity_err_deg"][label] for r in per_frame
                if r.get("f_sensitivity_err_deg", {}).get(label) is not None]
        sens_tab[label] = stats(vals)
    M["f_sensitivity"] = sens_tab
    say("== 8. f sensitivity (mode A + prior; error vs folded GT)")
    say("   %-18s %6s %10s %10s" % ("f scale", "n", "median", "p90"))
    for label, s2 in sens_tab.items():
        if s2.get("n"):
            say("   %-18s %6d %10.3f %10.3f"
                % (label, s2["n"], s2["median"], s2["p90"]))
    say()

    lat = [r["A_prior"]["latency_ms"] for r in per_frame
           if r["A_prior"].get("latency_ms")]
    latb = [r["B_prior"]["latency_ms"] for r in per_frame
            if r["B_prior"].get("latency_ms")]
    M["latency"] = {"mode_a_ms": stats(lat), "mode_b_ms": stats(latb)}
    say("== 9. latency (640x360, WSL/CPU, no GPU)")
    say("   A+prior: median=%s p90=%s ms ; B: median=%s p90=%s ms"
        % (stats(lat).get("median"), stats(lat).get("p90"),
           stats(latb).get("median"), stats(latb).get("p90")))
    say()

    rp = OUT / "bench_real_report.json"
    if rp.exists():
        real = json.loads(rp.read_text(encoding="utf-8"))
        agg = real.get("aggregate", {})
        M["real_photo_relation"] = {
            "photo_stability_psi_circ_sd_deg": agg.get("psi_circ_sd_mod180_deg"),
            "photo_stability_flip_frames_gt15deg":
                agg.get("stability_flip_frames_gt15deg"),
            "synthetic_primary_err_deg": stats(e_ap),
            "synthetic_noprior_family_selection_correct_rate":
                M["no_prior"]["family_selection_correct_rate"],
            "note": "photo stability is a precision measure without GT; synthetic is "
                    "absolute error with GT sigma=0; different quantities, both "
                    "reported, never merged."}
        say("== 10. relation to the real-photo benchmark (different quantity, not merged)")
        say("   photos: psi stability median=%s deg (p90 %s), flip frames>15=%s"
            % (agg.get("psi_circ_sd_mod180_deg", {}).get("median"),
               agg.get("psi_circ_sd_mod180_deg", {}).get("p90"),
               agg.get("stability_flip_frames_gt15deg")))
        say("   synthetic (this table, WITH perfect prior): median=%s deg"
            % stats(e_ap).get("median"))
        say()

    report["metrics"] = M
    report["per_frame"] = per_frame
    report["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    (OUT / ("bench_synth_%s.json" % args.scene)).write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / ("bench_synth_%s.txt" % args.scene)).write_text(
        "\n".join(text) + "\n", encoding="utf-8")
    say()
    say("NOTE: ReplicaCAD synthetic benchmark, truth from camera pose (sigma=0). "
        "D18 prior is a perfect-lidar proxy -> primary table is an upper bound; "
        "never mix with the real-photo table.")
    say("written %s" % (OUT / ("bench_synth_%s.json" % args.scene)))
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
