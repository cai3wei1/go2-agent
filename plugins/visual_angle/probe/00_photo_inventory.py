"""Inventory the 20 reference photos, verify they carry no EXIF, and build a contact
sheet for visual inspection."""
import json
import math
from pathlib import Path

import cv2
import numpy as np

SRC = Path("/mnt/c/Users/Lenovo/Desktop/pytest/图像处理/视觉robot")
OUT = Path("/home/student/go2-agent/plugins/visual_angle/probe/out")
OUT.mkdir(parents=True, exist_ok=True)

exts = {".png", ".jpg", ".jpeg", ".bmp"}
files = sorted([p for p in SRC.iterdir() if p.suffix.lower() in exts])
rep = {"src": str(SRC), "n_files": len(files), "images": []}

thumbs = []
TILE = 320
for p in files:
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        rep["images"].append({"name": p.name, "error": "cv2.imread failed"})
        continue
    h, w = img.shape[:2]
    # EXIF: PIL is the easy path; OpenCV does not expose it.
    exif_tags = None
    exif_focal = None
    try:
        from PIL import Image
        with Image.open(p) as im:
            ex = im.getexif()
            exif_tags = len(ex)
            exif_focal = ex.get(37386)  # FocalLength
    except Exception as exc:  # noqa: BLE001
        exif_tags = "err:%s" % exc
    rep["images"].append({
        "name": p.name, "bytes": int(p.stat().st_size),
        "w": int(w), "h": int(h),
        "exif_entries": exif_tags, "exif_FocalLength": exif_focal,
        "gray_mean": round(float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()), 2),
        "gray_std": round(float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).std()), 2),
    })
    s = TILE / max(w, h)
    t = cv2.resize(img, (int(round(w * s)), int(round(h * s))),
                   interpolation=cv2.INTER_AREA)
    canvas = np.full((TILE + 22, TILE, 3), 245, dtype=np.uint8)
    y0 = (TILE - t.shape[0]) // 2
    x0 = (TILE - t.shape[1]) // 2
    canvas[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] = t
    cv2.putText(canvas, "%02d" % len(thumbs), (6, TILE + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    thumbs.append(canvas)

cols = 5
rows = int(math.ceil(len(thumbs) / cols))
sheet = np.full((rows * (TILE + 22), cols * TILE, 3), 245, dtype=np.uint8)
for i, t in enumerate(thumbs):
    r, c = divmod(i, cols)
    sheet[r * (TILE + 22):(r + 1) * (TILE + 22), c * TILE:(c + 1) * TILE] = t
cv2.imwrite(str(OUT / "photo_contact_sheet.png"), sheet)

with open(OUT / "00_photo_inventory.json", "w", encoding="utf-8") as f:
    json.dump(rep, f, indent=1, ensure_ascii=False)

# also list EXIF count explicitly in a tiny text file
lines = ["n_files=%d" % len(files)]
n_exif = 0
for d in rep["images"]:
    if isinstance(d.get("exif_entries"), int) and d["exif_entries"] > 0:
        n_exif += 1
    lines.append("%-22s %4dx%-4d exif=%s focal=%s" %
                 (d["name"], d["w"], d["h"], d.get("exif_entries"), d.get("exif_FocalLength")))
lines.insert(1, "files_with_exif=%d / %d" % (n_exif, len(files)))
(OUT / "00_photo_inventory.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
