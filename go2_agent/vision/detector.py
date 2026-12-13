"""
detector.py -- local object detection for the robot's camera.

YOLO11s on CPU. Deliberately not on GPU: this machine has an RTX 5060
(Blackwell, compute capability sm_120) and the installed torch 2.5.1+cu121 only
ships kernels up to sm_90, so any CUDA op fails with "no kernel image is
available for execution on the device". CPU inference measures ~60 ms per
1280x720 frame, which is ample for on-demand use, so the GPU stays unused until
torch is upgraded.

What this class is for: fast, local, offline "what is in front of me". What it
cannot do, and why `deepseek_vision.py` exists alongside it:

  * COCO's 80 classes cover people, furniture, vehicles and everyday objects --
    **not** humanoid robots, robotic arms, cardboard boxes or whiteboards. In a
    robotics lab the interesting obstacles are exactly the ones it misses. A
    measured example: it found 0 detections above conf 0.25 in a scene holding
    two humanoid robots and a robot arm.
  * It cannot read text or answer questions about a scene.

So detection answers "is there a chair/person/tv", and anything semantic or
fine-grained goes to the multimodal API.
"""

from __future__ import annotations

from .. import calibration as cal

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger("go2.vision.detector")

# Ultralytics tries to write settings to ~/.config/Ultralytics, which is not
# writable here; without this it warns on every process start.
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")


@dataclass
class Detection:
    """One detected object, in both pixel and normalised coordinates."""

    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    image_width: int
    image_height: int

    @property
    def box(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area_ratio(self) -> float:
        """Fraction of the frame this box covers."""
        frame = max(1, self.image_width * self.image_height)
        return (self.width * self.height) / frame

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def zone(self) -> str:
        """Which horizontal third of the frame, and which vertical half."""
        cx, cy = self.center
        col = ("left" if cx < self.image_width / 3
               else "right" if cx > 2 * self.image_width / 3 else "center")
        row = "top" if cy < self.image_height / 2 else "bottom"
        return f"{row}-{col}"

    @property
    def bearing_deg(self) -> float:
        """Horizontal angle of this box's centre from straight ahead, in degrees.

        Positive is right. Linear in the pixel column, which is exact at the
        frame centre and a few degrees off at the edges -- see
        `bearing_error_deg` for the size of that.
        """
        return cal.pixel_to_angle_deg(self.center[0], self.image_width)

    @property
    def bearing_error_deg(self) -> float:
        """How wrong `bearing_deg` could be at this column.

        From the two measured fields of view bounding the distortion. Reported
        per detection so an edge-of-frame reading is visibly less trustworthy
        than a centred one, instead of both looking equally precise.
        """
        return cal.pixel_to_angle_error_deg(self.center[0], self.image_width)

    def vertical(self) -> str:
        """Where the box sits vertically, as words plus a fraction.

        Words because that is what the model reasons with; the fraction because
        "above centre" alone cannot distinguish "a bit" from "almost gone".
        """
        if self.image_height <= 0:
            return "unknown"
        cy = self.center[1]
        third = self.image_height / 3.0
        where = "上" if cy < third else "下" if cy > 2 * third else "中"
        return f"{where}（偏移中心 {round((cy - self.image_height / 2) / (self.image_height / 2), 2)} 倍半屏高）"

    def cut_off(self) -> list[str]:
        """Frame edges this box touches, e.g. ["top", "left"], else [].

        The signal for "too close to see". A box running off the top means the
        object is taller than the frame at this distance, which no amount of
        turning fixes -- the robot has to back up or lower the camera.
        """
        if self.image_width <= 0 or self.image_height <= 0:
            return []
        x1, y1, x2, y2 = self.box
        edges = []
        # A few pixels of slack: boxes often land exactly on the border.
        if x1 <= 2:
            edges.append("left")
        if x2 >= self.image_width - 2:
            edges.append("right")
        if y1 <= 2:
            edges.append("top")
        if y2 >= self.image_height - 2:
            edges.append("bottom")
        return edges

    # -- rough physical size ------------------------------------------------

    def approx_height_m(self, distance_m: float,
                        camera_height_m: float = cal.CAMERA_HEIGHT_M,
                        fov_v_deg: float = cal.FOV_VERTICAL_DEG) -> dict:
        """Estimate the object's real height from its pixel span and a distance.

        Assumptions, all of which the caller should relay when the number matters:
        the camera is level, the distance is the horizontal range to the object, and
        the vertical FOV is derived from the horizontal one.

        Returns a dict rather than a float so the assumptions and the error band
        travel with the number. A bare height here would be the most confident
        wrong-looking figure in the system.
        """
        if distance_m is None or distance_m <= 0 or self.image_height <= 0:
            return {"ok": False, "reason": "缺少距离，无法估算高度"}

        import math as _m

        half = self.image_height / 2.0
        tan_half = _m.tan(_m.radians(fov_v_deg) / 2.0)

        def angle_up(px: float) -> float:
            # Positive above the optical axis.
            return _m.atan((half - px) / half * tan_half)

        x1, y1, x2, y2 = self.box
        h_top = camera_height_m + distance_m * _m.tan(angle_up(y1))
        h_bottom = camera_height_m + distance_m * _m.tan(angle_up(y2))
        height = h_top - h_bottom

        # The dominant error is the distance: a lidar sector minimum can be much
        # closer than the object itself. 25% either way is a defensible band and is
        # reported instead of a spurious precision.
        err = abs(height) * 0.25
        out: dict = {
            "ok": True,
            "height_m": round(height, 2),
            "height_m_range": [round(max(0.0, height - err), 2),
                               round(height + err, 2)],
            "top_m": round(h_top, 2),
            "bottom_m": round(h_bottom, 2),
            "assumes": ("相机水平、距离为水平距离、垂直视野由水平视野推算"
                        f"（{fov_v_deg:.0f}°）"),
            "error_note": "距离取自雷达扇区最小值，可能比物体近得多，误差按 ±25% 给出",
        }

        # ---- consistency with the floor -------------------------------------
        #
        # A base below the floor means the distance and the box cannot both be
        # right. A base on the frame's bottom edge means the object stands on the
        # ground, and that alone fixes the distance -- a second estimate needing no
        # lidar. Comparing the two is the point of doing this at all.
        y2 = self.box[3]
        a_bottom = angle_up(y2)          # negative: below the optical axis
        # Always computed when the base is below the axis: if the box bottom is on
        # screen at all, the floor contact is what fixes the range. The old version
        # only did this within 6 px of the edge, which skipped exactly the cases
        # that needed it.
        d_frame = None
        if a_bottom < -1e-3:
            d_frame = round(camera_height_m / _m.tan(-a_bottom), 2)

        if h_bottom < -0.15:
            out["ok"] = False
            out["problem"] = ("框底推出来的高度在地面以下，说明距离和框不自洽——"
                              "多半是雷达测到的是更近的东西，不是这个物体")
            if d_frame:
                out["distance_from_frame_m"] = d_frame
                out["note"] = (f"按框底贴地反推，它其实在约 {d_frame} 米处，"
                               f"不是 {round(distance_m, 2)} 米。用这个距离重算更可信。")
            return out

        if d_frame is not None:
            out["distance_from_frame_m"] = d_frame
            ratio = d_frame / distance_m if distance_m else 0
            if ratio < 0.6 or ratio > 1.7:
                out["warning"] = (f"雷达说 {round(distance_m, 2)} 米，按框底贴地反推是 "
                                  f"{d_frame} 米，两者差得多。高度按雷达距离算会更离谱，"
                                  f"建议按 {d_frame} 米理解，或者走近再测一次")
        return out

    def framing(self) -> str:
        """One line a model can act on: which way, how far, and whether it is
        fully visible."""
        side = "右" if self.bearing_deg > 3 else "左" if self.bearing_deg < -3 else "正前"
        bits = [f"{side}偏 {abs(self.bearing_deg):.0f}°"]
        if self.bearing_error_deg >= 2:
            bits.append(f"（画面边缘，误差约 ±{self.bearing_error_deg:.1f}°）")
        cut = self.cut_off()
        if cut:
            bits.append(f"画面被裁切：{'/'.join(cut)}")
        return "，".join(bits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "box": [round(v) for v in self.box],
            "center": [round(v) for v in self.center],
            "size": [round(self.width), round(self.height)],
            "area_ratio": round(self.area_ratio, 4),
            "zone": self.zone(),
            # Horizontal angle from straight ahead, positive to the right, in the
            # same convention as the body-relative bearing the spatial memory
            # uses. This is the number a turn can be computed from.
            "bearing_deg": round(self.bearing_deg, 1),
            "bearing_error_deg": round(self.bearing_error_deg, 1),
            # Pixels right of centre. Signed, so the model can say "偏移中心 120
            # 像素，在右边" rather than only "right".
            "offset_x_px": round(self.center[0] - self.image_width / 2),
            # Fraction of half the frame, -1 to 1. Vertical is a fraction rather
            # than degrees because only the horizontal FOV was measured.
            "offset_x_frac": round((self.center[0] - self.image_width / 2)
                                   / max(1.0, self.image_width / 2), 3),
            "offset_y_frac": round((self.center[1] - self.image_height / 2)
                                   / max(1.0, self.image_height / 2), 3),
            "vertical": self.vertical(),
            # Which edges the box runs off. Empty when the whole object is visible.
            "cut_off": self.cut_off(),
        }


@dataclass
class DetectionResult:
    detections: list[Detection] = field(default_factory=list)
    image_width: int = 0
    image_height: int = 0
    inference_ms: float = 0.0
    device: str = "cpu"
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def by_label(self) -> dict[str, list[Detection]]:
        out: dict[str, list[Detection]] = {}
        for d in self.detections:
            out.setdefault(d.label, []).append(d)
        return out

    def summary(self) -> list[dict[str, Any]]:
        return [d.to_dict() for d in self.detections]

    def describe(self) -> str:
        """One line per label, for feeding a language model."""
        if self.error:
            return f"检测失败：{self.error}"
        if not self.detections:
            return (f"没有检测到 YOLO 认识的物体（{self.image_width}x{self.image_height}）。"
                    f"注意：该模型只认识 COCO 的 80 类，人形机器人、机械臂、纸箱等"
                    f"不在其中，所以'没检测到'不等于'前方没东西'。")
        groups = self.by_label()
        parts = []
        for label, items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            best = max(items, key=lambda d: d.area_ratio)
            parts.append(
                f"{label} x{len(items)}（最大占画面 {best.area_ratio*100:.1f}%，"
                f"位置 {best.zone()}）")
        return (f"{len(self.detections)} 个目标：" + "；".join(parts)
                + f"。耗时 {self.inference_ms:.0f} ms")


class YoloDetector:
    """Loads the model once and reuses it. Loading costs a second or two."""

    def __init__(self, weights: str | Path, conf: float = 0.25,
                 imgsz: int = 640, device: str = "cpu") -> None:
        self.weights = str(weights)
        self.conf = float(conf)
        self.imgsz = int(imgsz)
        self.device = device
        self._model: Any = None
        self._load_ms: Optional[float] = None
        self._warmed = False

    # -- loading ----------------------------------------------------------

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        if not Path(self.weights).exists():
            raise FileNotFoundError(
                f"YOLO weights not found: {self.weights}\n"
                f"Fetch them with:\n"
                f"  curl -sSL -o {self.weights} "
                f"https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/"
                f"{Path(self.weights).name}")
        from ultralytics import YOLO

        t0 = time.monotonic()
        self._model = YOLO(self.weights)
        self._load_ms = (time.monotonic() - t0) * 1000
        log.info("loaded %s in %.0f ms", Path(self.weights).name, self._load_ms)

    def warm_up(self) -> None:
        """Run one blank frame so the first real call is not slower."""
        if self._warmed or self._model is None:
            return
        import numpy as np

        self._model.predict(np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8),
                            device=self.device, verbose=False, imgsz=self.imgsz)
        self._warmed = True

    @property
    def class_names(self) -> dict[int, str]:
        self.load()
        return dict(self._model.names)

    # -- inference --------------------------------------------------------

    def detect(self, frame: Any, conf: Optional[float] = None) -> DetectionResult:
        """Detect objects in an RGB numpy array (HxWx3)."""
        try:
            self.load()
            self.warm_up()
        except Exception as exc:  # noqa: BLE001
            return DetectionResult(error=f"{type(exc).__name__}: {exc}")

        if frame is None:
            return DetectionResult(error="no frame supplied")

        h, w = int(frame.shape[0]), int(frame.shape[1])
        # Ultralytics expects BGR; our frames are RGB.
        bgr = frame[:, :, ::-1] if frame.ndim == 3 else frame
        t0 = time.monotonic()
        try:
            result = self._model.predict(
                bgr, device=self.device, verbose=False, imgsz=self.imgsz,
                conf=self.conf if conf is None else float(conf))[0]
        except Exception as exc:  # noqa: BLE001
            return DetectionResult(image_width=w, image_height=h,
                                   error=f"{type(exc).__name__}: {exc}")
        dt = (time.monotonic() - t0) * 1000

        detections: list[Detection] = []
        boxes = getattr(result, "boxes", None)
        if boxes is not None:
            names = result.names
            for b in boxes:
                xyxy = [float(v) for v in b.xyxy[0]]
                detections.append(Detection(
                    label=str(names[int(b.cls[0])]),
                    confidence=float(b.conf[0]),
                    x1=xyxy[0], y1=xyxy[1], x2=xyxy[2], y2=xyxy[3],
                    image_width=w, image_height=h,
                ))
        detections.sort(key=lambda d: -d.area_ratio)
        return DetectionResult(detections=detections, image_width=w,
                               image_height=h, inference_ms=dt,
                               device=self.device)

    def annotate(self, frame: Any, result: Optional[DetectionResult] = None,
                 conf: Optional[float] = None) -> Any:
        """Return a copy of the frame with boxes drawn (BGR, for cv2.imwrite)."""
        import cv2

        self.load()
        bgr = frame[:, :, ::-1].copy()
        res = result if result is not None else self.detect(frame, conf)
        for d in res.detections:
            x1, y1, x2, y2 = (int(v) for v in d.box)
            cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 200, 0), 2)
            cv2.putText(bgr, f"{d.label} {d.confidence:.2f}", (x1, max(12, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 0), 2)
        return bgr

    # -- spatial reasoning ------------------------------------------------

    @staticmethod
    def path_blocked(result: DetectionResult, min_area_ratio: float = 0.06,
                     bottom_only: bool = True) -> tuple[bool, str]:
        """Crude "is something big in the way" check from boxes alone.

        This is a stopgap until lidar gives real ranging. It is honest about
        being pixel-based: a large box low in the frame means *something* is
        close, whatever it is. Because it depends on a detected box rather than
        on a class, it still misses untrained obstacles -- which is precisely
        why lidar is the intended answer.
        """
        if not result.ok:
            return False, f"无法判断（检测失败：{result.error}）"

        offenders = []
        for d in result.detections:
            if d.area_ratio < min_area_ratio:
                continue
            if bottom_only:
                # The lower centre of the frame is the ground the robot is about
                # to walk onto; a big box up in the sky is not in the way.
                row, _, col = d.zone().partition("-")
                if row != "bottom" or col != "center":
                    continue
            offenders.append(d)

        if not offenders:
            return False, (f"画面下部中央没有大块遮挡物（面积阈值 "
                           f"{min_area_ratio*100:.0f}%）。注意这只看 YOLO 认识的类别，"
                           f"未训练过的物体会被漏掉。")
        biggest = max(offenders, key=lambda d: d.area_ratio)
        return True, (f"前方可能有障碍：{biggest.label} 占画面 "
                      f"{biggest.area_ratio*100:.1f}%（位置 {biggest.zone()}）")
