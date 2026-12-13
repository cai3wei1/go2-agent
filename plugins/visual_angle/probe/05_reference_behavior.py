"""05_reference_behavior.py -- run the external reference implementation, read-only,
on a few of the 20 photos to record its actual behaviour (not to reuse its code).

The reference lives OUTSIDE this repository:
    /mnt/c/Users/Lenovo/Desktop/pytest/图像处理/视觉robot/detect_vanishing_point.py
It is imported from that path only; nothing is copied into the repo.

What is recorded: number of long segments it keeps, how many vanishing points it
reports, their coordinates and its confidence score.  This is context for the
"what to borrow / what not to borrow" evaluation in DESIGN.md -- it is not a
comparison of angle accuracy (the reference produces no angle at all).

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/visual_angle/probe/05_reference_behavior.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

SRC = Path("/mnt/c/Users/Lenovo/Desktop/pytest/图像处理/视觉robot")
REF = SRC / "detect_vanishing_point.py"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}
MAX_SIDE = 1200
N_IMAGES = 6


def main():
    rep = {"probe": "05_reference_behavior",
           "reference_path": str(REF),
           "note": "external reference, imported read-only; it outputs vanishing "
                   "points, not an angle, so this is behavioural context only",
           "images": []}
    text = ["05_reference_behavior -- the external reference on 6 of the 20 photos",
            "reference: %s" % REF, ""]

    if not REF.exists():
        text.append("reference not found; nothing measured")
        (OUT / "05_reference_behavior.txt").write_text("\n".join(text) + "\n",
                                                       encoding="utf-8")
        return
    spec = importlib.util.spec_from_file_location("ref_dvp", REF)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)

    files = sorted([p for p in SRC.iterdir() if p.suffix.lower() in IMG_EXT])
    pick = [files[i] for i in (0, 3, 8, 10, 13, 19) if i < len(files)]
    for p in pick:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        if max(h, w) > MAX_SIDE:
            s = MAX_SIDE / float(max(h, w))
            img = cv2.resize(img, (int(round(w * s)), int(round(h * s))),
                             interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]
        t0 = time.perf_counter()
        segs, edges = ref.extract_structural_lines(img)
        t_feat = time.perf_counter() - t0
        t0 = time.perf_counter()
        vps = ref.find_vanishing_points(segs, img.shape) if len(segs) >= 3 else []
        t_vp = time.perf_counter() - t0
        rec = {"name": p.name, "proc_size": [int(w), int(h)],
               "n_long_segments": int(len(segs)),
               "t_feature_ms": round(1000 * t_feat, 1),
               "t_vp_ms": round(1000 * t_vp, 1),
               "n_vps": int(len(vps)),
               "vps": [{"vp": [round(float(v["vp"][0]), 1),
                               round(float(v["vp"][1]), 1)],
                        "n_inliers": int(len(v["inliers"])),
                        "confidence": round(float(v.get("confidence", 0.0)), 4)}
                       for v in vps]}
        if segs:
            lens = np.array([s.length for s in segs])
            rec["segment_len_px"] = {"median": round(float(np.median(lens)), 1),
                                     "max": round(float(lens.max()), 1)}
        rep["images"].append(rec)
        text.append("%-18s %4dx%-4d long_segs=%3d  vps=%d  t_feat=%6.1f ms  t_vp=%6.1f ms"
                    % (p.name, w, h, len(segs), len(vps), 1000 * t_feat, 1000 * t_vp))
        for k, v in enumerate(vps):
            text.append("    VP%d (%8.1f, %8.1f)  inliers=%2d  conf=%.3f"
                        % (k + 1, v["vp"][0], v["vp"][1],
                           len(v["inliers"]), v.get("confidence", 0.0)))
    (OUT / "05_reference_behavior.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "05_reference_behavior.txt").write_text("\n".join(text) + "\n",
                                                   encoding="utf-8")
    print("wrote 05_reference_behavior.{json,txt}")


if __name__ == "__main__":
    main()
