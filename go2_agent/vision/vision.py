"""
vision.py -- one entry point that picks the right vision tool for the question.

The division of labour, and the reason both exist:

    YoloDetector      fast, local, offline. Answers "is there a *known* object?"
                      ~60 ms on CPU. Blind to anything outside COCO's 80 classes.
    DeepSeekVision    slow, networked, semantic. Answers "what is this / what does
                      it say / can I get through". Costs tokens and seconds.

`Go2Vision` runs detection first because it is nearly free, and only reaches for
the API when the cheap answer is not good enough -- no detections at all, or the
caller explicitly asked for a description. That ordering matters: a robot asking
"is the path clear" hundreds of times a minute should not be making hundreds of
API calls, but when the camera sees a lab full of robots YOLO cannot name, the
multimodal path is what makes the answer useful.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from .deepseek_vision import DeepSeekVision, VisionAnswer
from .detector import DetectionResult, YoloDetector

log = logging.getLogger("go2.vision")


@dataclass
class SceneReport:
    """Combined answer: what detection saw, plus interpretation if requested."""

    detection: DetectionResult
    description: Optional[VisionAnswer] = None
    escalated: bool = False
    escalation_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "detections": self.detection.summary(),
            "detection_count": len(self.detection.detections),
            "detection_ms": round(self.detection.inference_ms, 1),
            "image": [self.detection.image_width, self.detection.image_height],
        }
        if self.detection.error:
            out["detection_error"] = self.detection.error
        if self.description is not None:
            out["description"] = self.description.text
            out["description_ok"] = self.description.ok
            out["description_model"] = self.description.model
            out["description_s"] = round(self.description.elapsed_s, 2)
            if self.description.error:
                out["description_error"] = self.description.error
        out["escalated"] = self.escalated
        if self.escalation_reason:
            out["escalation_reason"] = self.escalation_reason
        return out

    def as_text(self) -> str:
        """Compact text for a language model."""
        lines = [f"YOLO 检测（{self.detection.inference_ms:.0f} ms）：{self.detection.describe()}"]
        if self.description is not None:
            if self.description.ok:
                lines.append(f"多模态描述（{self.description.model}，"
                             f"{self.description.elapsed_s:.1f}s）：{self.description.text}")
            else:
                lines.append(f"多模态描述失败：{self.description.error}")
        elif self.escalated:
            lines.append(f"已升级到多模态但未返回：{self.escalation_reason}")
        return "\n".join(lines)


class Go2Vision:
    """Owns the detector and the API client; decides which to use."""

    def __init__(self, weights: str, api_key: str = "",
                 base_url: str = "https://api.deepseek.com",
                 model: str = "deepseek-chat", conf: float = 0.25,
                 device: str = "cpu", timeout: float = 60.0) -> None:
        self.detector = YoloDetector(weights=weights, conf=conf, device=device)
        self.remote = DeepSeekVision(api_key=api_key, base_url=base_url,
                                     model=model, timeout=timeout)
        self.last_report: Optional[SceneReport] = None

    # -- capability -------------------------------------------------------

    def status(self) -> dict[str, Any]:
        return {
            "detector": {
                "weights": self.detector.weights,
                "loaded": self.detector.loaded,
                "device": self.detector.device,
                "conf": self.detector.conf,
                "classes": len(self.detector.class_names) if self.detector.loaded else None,
            },
            "remote": {
                "configured": self.remote.configured,
                "model": self.remote.model,
                "base_url": self.remote.base_url,
            },
        }

    def load(self) -> None:
        """Load the local model eagerly so the first question is not slow."""
        self.detector.load()
        self.detector.warm_up()

    # -- main entry points ------------------------------------------------

    def look(self, frame: Any, question: Optional[str] = None,
             force_remote: bool = False,
             escalate_if_empty: bool = True) -> SceneReport:
        """Detect, and optionally interpret.

        `question` asks the remote model something specific. `force_remote`
        skips straight to it. `escalate_if_empty` (default) sends the frame to
        the remote model when detection found nothing -- because on this robot
        "nothing detected" frequently means "there is something there but it is
        not one of COCO's 80 classes", and silently reporting that as "clear"
        would be dangerous.
        """
        detection = self.detector.detect(frame)
        report = SceneReport(detection=detection)

        needs_remote = force_remote or question is not None
        if not needs_remote and escalate_if_empty and detection.ok and not detection.detections:
            needs_remote = True
            report.escalated = True
            report.escalation_reason = (
                "YOLO 没有检测到任何已知类别的物体（该模型只认 COCO 80 类），"
                "改用多模态确认前方情况")

        if needs_remote:
            if question:
                report.description = self.remote.answer(frame, question)
            else:
                report.description = self.remote.describe(frame)

        self.last_report = report
        return report

    def detect_only(self, frame: Any) -> DetectionResult:
        """Fast path: no network, no tokens."""
        return self.detector.detect(frame)

    def path_blocked(self, frame: Any, min_area_ratio: float = 0.06,
                     use_remote_fallback: bool = True) -> dict[str, Any]:
        """A yes/no answer to "can I drive forward", with the reasoning.

        Detection is tried first. If it sees nothing, the remote model is asked
        specifically about obstacles -- because the dangerous failure mode here
        is answering "clear" when the obstacle simply was not a COCO class.
        """
        detection = self.detector.detect(frame)
        blocked, why = YoloDetector.path_blocked(detection, min_area_ratio)

        out: dict[str, Any] = {
            "blocked": blocked,
            "reason": why,
            "detection_count": len(detection.detections),
            "method": "yolo",
        }

        if not blocked and not detection.detections and use_remote_fallback:
            answer = self.remote.check_obstacles(frame)
            out["method"] = "yolo+remote"
            out["remote_ok"] = answer.ok
            if answer.ok:
                first_line = answer.text.strip().splitlines()[0].strip()
                # The prompt asks for 有/没有 on the first line; treat anything
                # that is not a clear "没有" as a possible obstacle rather than
                # assuming safety.
                says_blocked = "有" in first_line and "没有" not in first_line
                out["blocked"] = says_blocked
                out["reason"] = ("YOLO 未识别出物体，多模态判断：" + answer.text.strip())
                out["remote_verdict"] = first_line
            else:
                out["reason"] = (why + f"；多模态确认失败（{answer.error}），"
                                       f"无法排除未知障碍，建议谨慎前进")
                out["blocked"] = None       # unknown, not "clear"
            out["remote_s"] = round(answer.elapsed_s, 2)

        return out
