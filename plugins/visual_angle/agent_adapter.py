"""
agent_adapter.py -- 视觉夹角插件的 agent 适配层（DESIGN.md 7.5 的实现）。

职责边界（照文档，不自行加戏）：
  * 输入：数帧相机画面 + 位姿/IMU + 雷达墙面方向（D18 先验）；
  * 处理：estimator（模式 A，焦距用实测值）+ WallAngleTracker 时序融合（D22）；
  * 输出：D24 三段式（角度 / 是否可用 / 不确定度）+ 一句中文给 LLM 转述。

硬性要求（DESIGN.md 7.5）：
  1. 不可用时文本必须"不可用/不要据此转向"，且不得出现任何角度数字；
  2. 文本带数据来源与适用范围（现阶段 = 未真机验证）；
  3. 视觉角度不直接用于开环转向（只给对齐判断，不返回转向指令）；
  4. 非站立姿态 → 不可用，不给角度（D21）。

焦距（"直接用实测值"）：Go2 95.33°/1280 px → 583.07；仿真 640×360 → 291.535；
两者同比值，故 f = 0.4555 × 图像宽度。俯仰取 IMU rpy[1]（D21）。
"""
from __future__ import annotations

import json
import math
import time
import urllib.request
from typing import Any, Callable, Optional, Sequence

import numpy as np

import estimator as E
import tracker as T

F_OVER_W = 583.07 / 1280.0
STANDING_BODY_HEIGHT_M = 0.27      # 坐下约 0.20–0.24 m（驱动没有 posture 字段）

_UNAVAILABLE_TEXT = {
    "posture_not_standing": "不可用：机器狗不是站立姿态，相机俯仰失效。"
                            "先恢复站立，不要据此转向。",
    "pitch_out_of_range": "不可用：相机俯仰超出可视范围。不要据此转向。",
    "too_few_lines": "不可用：画面结构线太少（对着空墙或暗处）。"
                     "换个方向或靠近墙面再试，不要据此转向。",
    "no_orthogonal_pair": "不可用：没找到相互垂直的两组墙线。"
                          "换能看到两面墙的角度，不要据此转向。",
    "no_match": "不可用：视觉候选与雷达墙面方向对不上，拒绝猜测。不要据此转向。",
    "ambiguous": "不可用：两个候选都说得通，拒绝猜。不要据此转向。",
    "image_decode_failed": "不可用：相机画面解码失败。不要据此转向。",
    "estimator_error": "不可用：夹角估计器出错（画面或参数异常）。不要据此转向。",
    "no_frame": "不可用：没拿到相机画面。不要据此转向。",
}


class AdapterError(RuntimeError):
    pass


def _get(base: str, path: str, timeout: float = 6.0) -> bytes:
    with urllib.request.urlopen(base.rstrip("/") + path, timeout=timeout) as r:
        return r.read()


def _json(base: str, path: str, timeout: float = 6.0) -> dict:
    return json.loads(_get(base, path, timeout).decode("utf-8"))


def _frame_width(jpeg: bytes) -> Optional[int]:
    try:
        import cv2
        img = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        return int(img.shape[1]) if img is not None else None
    except Exception:  # noqa: BLE001
        return None


def describe_wall_alignment(fused: dict, *, source_note: str,
                            prior_note: Optional[str] = None) -> str:
    """一句中文 + JSON 块。不可用时绝不出现角度数字。"""
    if not fused.get("available", False):
        reason = str(fused.get("reason") or "unavailable")
        text = _UNAVAILABLE_TEXT.get(reason, f"不可用（reason={reason}）：不要据此转向。")
    else:
        psi = fused.get("psi_deg")
        sigma = fused.get("sigma_deg")
        conf = float(fused.get("confidence") or 0.0)
        facing = fused.get("facing")
        what = {"wall": "正对墙面", "away": "背对墙面"}.get(facing or "", "朝向待定")
        sigma_txt = (f"，标准差 {float(sigma):.1f}°"
                     if isinstance(sigma, (int, float)) else "")
        if fused.get("usable_for_turning") and isinstance(psi, (int, float)):
            text = (f"可用：狗{what}（ψ={float(psi):.1f}°{sigma_txt}，"
                    f"置信度 {conf:.2f}）。")
        else:
            text = ("有角度但不可用于转向：朝向未定（单族线，存在 180° 歧义）。"
                    "不要据此转向。")
    lines = [text, f"数据来源：{source_note}；适用范围：未真机验证。"]
    if prior_note:
        lines.append(prior_note)
    payload = {
        k: v for k, v in (
            ("psi_deg", fused.get("psi_deg")),
            ("sigma_deg", fused.get("sigma_deg")),
            ("facing", fused.get("facing")),
            ("usable_for_turning", bool(fused.get("usable_for_turning"))),
            ("confidence", fused.get("confidence")),
            ("reason", fused.get("reason")),
        ) if v is not None
    }
    payload["note"] = "视觉角度只用于对齐/纠偏判断，不要直接开环转向"
    lines.append(json.dumps(payload, ensure_ascii=False))
    return "\n".join(lines)


class WallAngleService:
    """一次性测量服务（每次新建 tracker，无长期状态）。"""

    def __init__(self, driver_base: str = "http://127.0.0.1:8800",
                 wall_dirs_provider: Optional[Callable[[float], Sequence[float]]] = None):
        self.base = driver_base.rstrip("/")
        self.wall_dirs_provider = wall_dirs_provider  # provider(yaw_deg) -> 机体系 mod180

    def _fail(self, reason: str, source_note: str, latency_ms: float, **extra) -> dict:
        fused = {"available": False, "reason": reason}
        out = {"ok": True, "available": False, "reason": reason,
               "source": source_note,
               "text": describe_wall_alignment(fused, source_note=source_note),
               "latency_ms": round(latency_ms, 1)}
        out.update(extra)
        return out

    def measure(self, frames: int = 3, gap_s: float = 0.15) -> dict:
        t0 = time.perf_counter()
        frames = max(1, min(int(frames), 10))
        try:
            st = _json(self.base, "/status")
        except Exception as exc:  # noqa: BLE001
            return self._fail("no_frame", "驱动不可用", (time.perf_counter() - t0) * 1000,
                              error=f"status: {exc}")
        tel = st.get("telemetry") or {}
        rpy = tel.get("rpy") or [0.0, 0.0, 0.0]
        bh = tel.get("body_height")
        yaw_deg = math.degrees(float(rpy[2]))
        try:
            sim = bool(_json(self.base, "/health").get("sim"))
        except Exception:  # noqa: BLE001
            sim = False
        source_note = ("仿真相机画面 + 视觉消失点估计（模式 A，f=实测值）" if sim
                       else "真机相机画面 + 视觉消失点估计（模式 A，f=实测值）")

        if isinstance(bh, (int, float)) and float(bh) < STANDING_BODY_HEIGHT_M:
            return self._fail("posture_not_standing", source_note,
                              (time.perf_counter() - t0) * 1000,
                              body_height_m=round(float(bh), 3))

        wall_dirs: Optional[tuple] = None
        prior_note = "先验：无雷达墙面方向，按单族处理"
        if self.wall_dirs_provider is not None:
            try:
                dirs = [float(d) % 180.0 for d in self.wall_dirs_provider(yaw_deg)]
                if dirs:
                    wall_dirs = tuple(dirs)
                    prior_note = (f"先验：雷达墙面方向 {len(dirs)} 个"
                                  f"（机体系 mod180）")
            except Exception as exc:  # noqa: BLE001
                prior_note = f"先验：取雷达墙面方向失败（{type(exc).__name__}），按单族处理"

        # 先取一帧：宽度决定 f_px，而 f_px 必须放进 TrackerConfig（tracker 会把它
        # 传给 estimator；再在 update() 里传一次会报 multiple values）。
        try:
            first = _get(self.base, "/camera/frame")
        except Exception as exc:  # noqa: BLE001
            return self._fail("no_frame", source_note,
                              (time.perf_counter() - t0) * 1000, error=str(exc))
        w = _frame_width(first)
        if not w:
            return self._fail("image_decode_failed", source_note,
                              (time.perf_counter() - t0) * 1000,
                              error="camera frame could not be decoded")
        f_px = F_OVER_W * float(w)
        tr = T.WallAngleTracker(T.TrackerConfig(mode="A", f_px=f_px,
                                                wall_directions=wall_dirs))
        imu = (float(rpy[0]), float(rpy[1]), float(rpy[2]))
        last = None
        jpeg = first
        for i in range(frames):
            if i > 0:
                try:
                    jpeg = _get(self.base, "/camera/frame")
                except Exception:  # noqa: BLE001
                    break
            try:
                last = tr.update(jpeg, yaw_deg=yaw_deg, imu_rpy=imu,
                                 posture="standing", timestamp=time.time())
            except Exception as exc:  # noqa: BLE001
                return self._fail("estimator_error", source_note,
                                  (time.perf_counter() - t0) * 1000,
                                  error=f"{type(exc).__name__}: {exc}",
                                  frame_width_px=w, f_px=round(f_px, 1))
            if i + 1 < frames:
                time.sleep(gap_s)
        if last is None:
            return self._fail("no_frame", source_note,
                              (time.perf_counter() - t0) * 1000)

        fused = {
            "available": bool(last.available),
            "reason": last.reason,
            "psi_deg": (round(last.psi_deg, 2)
                        if last.psi_deg is not None else None),
            "sigma_deg": (round(last.sigma_deg, 2)
                          if last.sigma_deg is not None else None),
            "facing": last.facing,
            "usable_for_turning": bool(last.usable_for_turning),
            "confidence": round(float(last.confidence), 3),
        }
        return {
            "ok": True,
            **fused,
            "frames_used": frames,
            "n_accepted": int(last.n_accepted),
            "n_rejected": int(last.n_rejected),
            "prior_wall_dirs_deg": list(wall_dirs) if wall_dirs else None,
            "frame_width_px": w,
            "f_px": round(f_px, 1),
            "source": source_note,
            "sim": sim,
            "yaw_deg": round(yaw_deg, 1),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "text": describe_wall_alignment(fused, source_note=source_note,
                                            prior_note=prior_note),
            "note": "视觉角度只用于对齐/纠偏判断，不要直接开环转向",
        }


_SERVICE: Optional[WallAngleService] = None


def service(driver_base: str = "http://127.0.0.1:8800",
            wall_dirs_provider: Optional[Callable[[float], Sequence[float]]] = None
            ) -> WallAngleService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = WallAngleService(driver_base, wall_dirs_provider)
    elif wall_dirs_provider is not None:
        _SERVICE.wall_dirs_provider = wall_dirs_provider
    return _SERVICE
