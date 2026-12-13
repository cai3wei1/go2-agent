"""03_homography_gt.py -- synthetic-yaw ground truth on the real photos.

Two levels of synthetic GT, both built from the two-orthogonal-VP model of probe 02
(f_hat and the two vanishing points of a photo):

  1. SEGMENT-DOMAIN (exact geometry, no resampling): the detected segments are
     mapped by the pure-rotation homography H = K R_y(phi) K^-1 with K from f_hat.
     Lines map to lines, vanishing points map to H*v, so the warped folded heading
     offset is known exactly under the assumed camera model.  Re-running the VP
     solver on the mapped segments measures the solver's end-to-end geometry error.

  2. IMAGE-DOMAIN (real re-detection): the photo itself is warped with the same H
     and the whole detector + solver runs again.  This adds resampling and frame
     border effects; BORDER_REFLECT_101 is used so the frame border does not become
     a strong artificial straight line.  It measures detector sensitivity under a
     known geometric change.

What this proves and what it does not
  * it validates the estimator's geometry and end-to-end numerical error under a
    known synthetic yaw, on real image texture;
  * the GT is exact only *relative to the estimated f_hat* (the camera model the
    estimator itself uses); it is NOT a verification of absolute angle against the
    real room.  The image-domain warp is a projective distortion, not a physical
    re-projection of the scene.
  * large |phi| moves content out of frame; valid-pixel fraction is reported.

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/visual_angle/probe/03_homography_gt.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

PROBE = Path("/home/student/go2-agent/plugins/visual_angle/probe")
OUT = PROBE / "out"
OUT.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("probe02", PROBE / "02_real_photo_probe.py")
p02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p02)

THETAS_DEG = [-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0]


def homography_yaw(f, cx, cy, pitch, theta):
    """H = K R(axis = world up, angle = theta) K^-1.

    The rotation axis is the WORLD vertical expressed in this photo's (pitched)
    camera frame, not the camera's own y axis: rotating about the camera y axis
    would introduce roll when the camera is pitched, which breaks the model.  The
    camera frame here is x-right / y-down / z-forward; with optical-axis elevation
    `pitch` the world-up direction in this frame is (0, -cos(pitch), sin(pitch)).
    """
    cp, sp = math.cos(pitch), math.sin(pitch)
    axis = np.array([0.0, -cp, sp], dtype=float)
    axis /= np.linalg.norm(axis)
    K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
    R = cv2.Rodrigues(axis * theta)[0]
    return K @ R @ np.linalg.inv(K)


def map_point(H, p):
    q = H @ np.array([p[0], p[1], 1.0])
    if abs(q[2]) < 1e-12:
        return None
    return np.array([q[0] / q[2], q[1] / q[2]])


def map_segments(segs, H):
    out = []
    for s in segs:
        a = map_point(H, (s[0], s[1]))
        b = map_point(H, (s[2], s[3]))
        if a is None or b is None:
            continue
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if not (np.isfinite(L) and L > 1.0):
            continue
        out.append((a[0], a[1], b[0], b[1], L))
    return np.array(out, dtype=float)


def predicted_from(H, vp1, vp2, cx, cy, W):
    v1 = map_point(H, vp1)
    v2 = map_point(H, vp2)
    if v1 is None or v2 is None:
        return None
    f2p = -((v1[0] - cx) * (v2[0] - cx) + (v1[1] - cy) * (v2[1] - cy))
    if f2p <= 0:
        return None
    fp = math.sqrt(f2p)
    dp = 0.5 * (v1[1] + v2[1]) - cy
    f_eff_p = math.sqrt(fp * fp + dp * dp)
    psi_p = p02.fold_half90(math.atan2(v1[0] - cx, f_eff_p))
    return {"f_px": fp, "f_over_W": fp / W, "psi_rel_deg": math.degrees(psi_p),
            "pitch_deg": math.degrees(math.atan2(dp, fp)),
            "vp1": [float(v1[0]), float(v1[1])],
            "vp2": [float(v2[0]), float(v2[1])]}


def main():
    t0 = time.perf_counter()
    files = sorted([p for p in p02.SRC.iterdir() if p.suffix.lower() in p02.IMG_EXT])
    rep = {"probe": "03_homography_gt",
           "taken_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "thetas_deg": THETAS_DEG,
           "note": "synthetic-yaw GT is exact relative to the estimator's own camera "
                   "model K(f_hat, centre); it validates geometry and end-to-end "
                   "numerical error, not absolute accuracy against the real room.",
           "images": []}
    text = ["03_homography_gt -- known synthetic yaw on real photos",
            "H = K R_y(phi) K^-1, K from the photo's own self-calibrated f",
            "GT psi' = folded bearing of H*vp under the same model", ""]
    err_seg = {th: [] for th in THETAS_DEG}
    err_img = {th: [] for th in THETAS_DEG}
    shift_seg = {th: [] for th in THETAS_DEG}

    for p in files:
        img, gray = p02.load_gray(p)
        if gray is None:
            continue
        Himg, W = gray.shape[:2]
        cx, cy = W / 2.0, Himg / 2.0
        segs = p02.detect_lsd(gray)
        base = p02.analyse_segments(segs, W, Himg)
        rec = {"name": p.name, "ok_base": bool(base.get("ok")), "runs": []}
        if not base.get("ok"):
            rep["images"].append(rec)
            continue
        f = base["f_px"]
        pitch_rad = math.radians(base["pitch_deg"]) if base.get("pitch_deg") is not None else 0.0
        vp1, vp2 = np.array(base["vp1"], float), np.array(base["vp2"], float)
        psi_base_deg = base["psi_rel1_deg"]
        rec["base"] = {"f_px": f, "f_over_W": base["f_over_W"],
                       "psi_rel_deg": psi_base_deg,
                       "pitch_deg": base["pitch_deg"], "coverage": base["coverage"],
                       "n_support": base["n_support"]}
        for th_deg in THETAS_DEG:
            phi = math.radians(th_deg)
            Hm = homography_yaw(f, cx, cy, pitch_rad, phi)
            pred = predicted_from(Hm, vp1, vp2, cx, cy, W)
            if pred is None:
                continue
            run = {"theta_deg": th_deg, "pred": pred}
            # ---- 1. segment-domain: exact geometry, no resampling
            segs_t = map_segments(segs, Hm)
            res_seg = p02.analyse_segments(segs_t, W, Himg)
            if res_seg.get("ok"):
                # a folded offset (mod 90 deg) must be differenced modulo 90 deg;
                # using a 360 deg wrap would turn a 1 deg difference across the
                # +-45 deg fold boundary into a fake 89 deg error.
                err = math.degrees(p02.fold_half90(
                    math.radians(res_seg["psi_rel1_deg"] - pred["psi_rel_deg"])))
                shift = math.degrees(p02.fold_half90(
                    math.radians(pred["psi_rel_deg"] - psi_base_deg)))
                shift_err = math.degrees(p02.fold_half90(math.radians(shift - th_deg)))
                run["seg"] = {"psi_est_deg": res_seg["psi_rel1_deg"],
                              "err_deg": round(err, 4),
                              "shift_vs_theta_deg": round(shift_err, 4),
                              "f_over_W_est": res_seg["f_over_W"],
                              "pitch_est_deg": res_seg["pitch_deg"],
                              "n_inl1": res_seg["n_inl1"],
                              "n_inl2": res_seg["n_inl2"],
                              "usable": res_seg["usable"]}
                err_seg[th_deg].append(err)
                shift_seg[th_deg].append(shift_err)
            # ---- 2. image-domain: warp + full re-detection
            warped = cv2.warpPerspective(gray, Hm, (W, Himg),
                                         flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REFLECT_101)
            ones = np.full_like(gray, 255)
            valid = cv2.warpPerspective(ones, Hm, (W, Himg), flags=cv2.INTER_NEAREST,
                                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid_frac = float(valid.mean()) / 255.0
            res_img = p02.analyse_segments(p02.detect_lsd(warped), W, Himg)
            run["valid_pixel_fraction"] = round(valid_frac, 3)
            if res_img.get("ok"):
                err = math.degrees(p02.fold_half90(
                    math.radians(res_img["psi_rel1_deg"] - pred["psi_rel_deg"])))
                run["img"] = {"psi_est_deg": res_img["psi_rel1_deg"],
                              "err_deg": round(err, 4),
                              "f_over_W_est": res_img["f_over_W"],
                              "pitch_est_deg": res_img["pitch_deg"],
                              "n_inl1": res_img["n_inl1"],
                              "n_inl2": res_img["n_inl2"],
                              "usable": res_img["usable"]}
                err_img[th_deg].append(err)
            rec["runs"].append(run)
        rep["images"].append(rec)

    def agg_of(errs, shifts=None):
        out = {}
        for th in THETAS_DEG:
            e = np.asarray(errs[th], dtype=float)
            row = {"n": int(len(e))}
            if len(e):
                row.update({
                    "err_mean_deg": round(float(e.mean()), 3),
                    "err_sd_deg": round(float(e.std(ddof=1)), 3) if len(e) > 1 else None,
                    "err_max_abs_deg": round(float(np.abs(e).max()), 3)})
            if shifts is not None:
                s = np.asarray(shifts[th], dtype=float)
                if len(s):
                    row["shift_vs_theta_mean_deg"] = round(float(s.mean()), 3)
                    row["shift_vs_theta_max_abs_deg"] = round(float(np.abs(s).max()), 3)
            out["theta_%+d" % th] = row
        return out

    rep["segment_domain"] = agg_of(err_seg, shift_seg)
    rep["image_domain"] = agg_of(err_img)
    valid_fracs = {}
    for th in THETAS_DEG:
        vals = [r["valid_pixel_fraction"] for im in rep["images"] for r in im["runs"]
                if r["theta_deg"] == th and "valid_pixel_fraction" in r]
        if vals:
            valid_fracs["theta_%+d" % th] = {"median": round(float(np.median(vals)), 3),
                                             "min": round(float(min(vals)), 3)}
    rep["valid_pixel_fraction"] = valid_fracs
    rep["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (OUT / "03_homography_gt.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    text.append("segment-domain (mapped segments, no resampling): end-to-end psi error")
    text.append("%-7s %4s %12s %12s %12s %12s" %
                ("theta", "n", "err_mean", "err_sd", "err_max", "validpx"))
    for th in THETAS_DEG:
        a = rep["segment_domain"]["theta_%+d" % th]
        vf = valid_fracs.get("theta_%+d" % th, {})
        text.append("%-7.0f %4d %12s %12s %12s %12s" % (
            th, a.get("n", 0), a.get("err_mean_deg", "n/a"),
            a.get("err_sd_deg", "n/a"), a.get("err_max_abs_deg", "n/a"),
            vf.get("median", "n/a")))
    text.append("")
    text.append("image-domain (warp + full re-detection, BORDER_REFLECT_101):")
    text.append("%-7s %4s %12s %12s %12s" %
                ("theta", "n", "err_mean", "err_sd", "err_max"))
    for th in THETAS_DEG:
        a = rep["image_domain"]["theta_%+d" % th]
        text.append("%-7.0f %4d %12s %12s %12s" % (
            th, a.get("n", 0), a.get("err_mean_deg", "n/a"),
            a.get("err_sd_deg", "n/a"), a.get("err_max_abs_deg", "n/a")))
    text.append("")
    text.append("sign check (folded offset should shift by +theta; segment domain):")
    for th in THETAS_DEG:
        a = rep["segment_domain"]["theta_%+d" % th]
        if "shift_vs_theta_mean_deg" in a:
            text.append("  theta=%+6.1f  mean=%+8.4f deg  max_abs=%7.4f deg"
                        % (th, a["shift_vs_theta_mean_deg"],
                           a["shift_vs_theta_max_abs_deg"]))
    text.append("")
    text.append("images with a usable baseline result: %d / %d"
                % (sum(1 for im in rep["images"] if im["ok_base"]), len(rep["images"])))
    text.append("NOTE: synthetic GT is exact only relative to the estimated K(f_hat); "
                "absolute accuracy vs the real room is NOT verified.")
    text.append("elapsed %.1f s" % rep["elapsed_s"])
    (OUT / "03_homography_gt.txt").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
