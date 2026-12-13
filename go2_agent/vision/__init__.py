"""
vision -- seeing the world: local detection plus multimodal understanding.

    detector.py         YOLO11s on CPU (~60 ms/frame). Fast, local, offline.
                        Recognises COCO's 80 classes only.
    deepseek_vision.py  DeepSeek's multimodal endpoint. Slower, networked,
                        understands scenes, reads text, answers questions.
    vision.py           Go2Vision: runs detection first, escalates to the API
                        when detection is not enough.

Usage:

    from go2_agent.vision import Go2Vision

    vision = Go2Vision(weights="models/yolo11s.pt", api_key="...")
    vision.load()

    report = vision.look(frame)                      # detect, escalate if empty
    report = vision.look(frame, question="左边能过吗？")
    verdict = vision.path_blocked(frame)             # {"blocked": bool|None, ...}

Why two models rather than one: measured on this robot, YOLO returns 0
detections above conf 0.25 in a lab containing two humanoid robots and a robotic
arm -- none of those are COCO classes -- while DeepSeek's multimodal model
described the same frame correctly in Chinese. So detection is the cheap
frequent check and the API is the accurate occasional one.

Known limitation, stated plainly: obstacle avoidance is meant to come from the
lidar, not from this. `path_blocked` is a pixel-occupancy stopgap that can only
see obstacles it can classify.
"""

from __future__ import annotations

from .deepseek_vision import DeepSeekVision, VisionAnswer  # noqa: F401
from .detector import Detection, DetectionResult, YoloDetector  # noqa: F401
from .vision import Go2Vision, SceneReport  # noqa: F401

__all__ = [
    "Go2Vision",
    "SceneReport",
    "YoloDetector",
    "Detection",
    "DetectionResult",
    "DeepSeekVision",
    "VisionAnswer",
]
