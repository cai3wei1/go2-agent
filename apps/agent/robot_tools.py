"""
robot_tools.py -- the agent's hands and eyes.

Everything the agent can do to the robot goes through the driver service over
HTTP. Nothing here talks to WebRTC directly: the driver owns the single session,
and a second connection attempt would be rejected by the robot (and could break
the live video stream the user is watching).

Two ideas shape this module:

1. **Tools are the only interface.** The model cannot reach the robot except by
   calling one of these functions, so the tool layer is where safety is
   enforced and where the audit trail comes from.
2. **Every tool answers in facts, not promises.** A motion call returns what
   actually happened (measured displacement, elapsed time, errors), because a
   model that only hears "ok" cannot notice that the robot did not move.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import httpx

log = logging.getLogger("go2.agent.tools")


@dataclass
class ToolResult:
    ok: bool
    data: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"ok": self.ok}
        if self.error:
            out["error"] = self.error
        out.update(self.data)
        return out

    def as_text(self) -> str:
        """Compact text form, for stuffing into a model message."""
        if not self.ok:
            return f"FAILED: {self.error}"
        import json
        return json.dumps(self.data, ensure_ascii=False, default=str)


class RobotClient:
    """Thin async HTTP client for the robot driver."""

    def __init__(self, base_url: str, status_timeout: float = 5.0,
                 action_timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.status_timeout = status_timeout
        self.action_timeout = action_timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=None)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def _get(self, path: str, timeout: float) -> ToolResult:
        if self._client is None:
            return ToolResult(False, error="robot client not started")
        try:
            r = await self._client.get(path, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(False, error=f"driver unreachable: {type(exc).__name__}: {exc}")
        if r.status_code >= 400:
            return ToolResult(False, error=f"driver returned HTTP {r.status_code}: {r.text[:200]}")
        try:
            return ToolResult(True, data=r.json())
        except Exception as exc:  # noqa: BLE001
            return ToolResult(False, error=f"driver sent non-JSON: {exc}")

    async def _post(self, path: str, payload: Optional[dict] = None,
                    timeout: float = 30.0) -> ToolResult:
        if self._client is None:
            return ToolResult(False, error="robot client not started")
        try:
            r = await self._client.post(path, json=payload or {}, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(False, error=f"driver unreachable: {type(exc).__name__}: {exc}")
        if r.status_code >= 400:
            return ToolResult(False, error=f"driver returned HTTP {r.status_code}: {r.text[:200]}")
        try:
            return ToolResult(True, data=r.json())
        except Exception as exc:  # noqa: BLE001
            return ToolResult(False, error=f"driver sent non-JSON: {exc}")

    # -- driver endpoints -------------------------------------------------

    async def health(self) -> ToolResult:
        return await self._get("/health", self.status_timeout)

    async def status(self) -> ToolResult:
        return await self._get("/status", self.status_timeout)

    async def actions(self) -> ToolResult:
        return await self._get("/actions", self.status_timeout)

    async def do_action(self, name: str, params: dict[str, Any],
                        confirm: bool = False) -> ToolResult:
        return await self._post("/action",
                                {"name": name, "params": params, "confirm": confirm},
                                timeout=self.action_timeout)

    async def stop(self) -> ToolResult:
        return await self._post("/stop", timeout=15.0)

    async def camera_start(self, fps: float = 5.0) -> ToolResult:
        return await self._post("/camera/start", {"fps": fps}, timeout=20.0)

    async def camera_stop(self) -> ToolResult:
        return await self._post("/camera/stop", timeout=20.0)

    # -- lidar ------------------------------------------------------------
    # The sensing runs in the driver, because it needs the WebRTC session and
    # `unitree_webrtc_connect` (WSL only). These are thin reads of an answer the
    # driver has already computed.

    async def surroundings(self) -> ToolResult:
        """Eight sector distances (body frame) plus a stuck verdict."""
        return await self._get("/surroundings", timeout=10.0)

    async def lidar_status(self) -> ToolResult:
        return await self._get("/lidar/status", self.status_timeout)

    async def lidar_obstacles(self, min_clearance: float = 0.6,
                              half_angle: float = 25.0) -> ToolResult:
        return await self._get(
            f"/lidar/obstacles?min_clearance={min_clearance}&half_angle={half_angle}",
            self.status_timeout)

    async def lidar_clearance(self, direction: str = "front",
                              half_angle: float = 30.0) -> ToolResult:
        return await self._get(
            f"/lidar/clearance?direction={direction}&half_angle={half_angle}",
            self.status_timeout)

    # -- movement helpers -------------------------------------------------
    # Thin wrappers so multi-step routines (scan, walk-toward) read as a
    # sequence of intentions rather than a pile of payload dicts.

    async def turn_left(self, degrees: float, rate: float = 1.0) -> ToolResult:
        return await self.do_action("turn_left",
                                    {"degrees": float(degrees), "rate": float(rate)})

    async def turn_right(self, degrees: float, rate: float = 1.0) -> ToolResult:
        return await self.do_action("turn_right",
                                    {"degrees": float(degrees), "rate": float(rate)})

    async def walk_forward(self, distance: float,
                           speed: float = 0.25) -> ToolResult:
        return await self.do_action("walk_forward",
                                    {"distance": float(distance),
                                     "speed": float(speed)})

    async def frame_jpeg(self) -> Optional[bytes]:
        """The newest camera frame as JPEG bytes, or None."""
        if self._client is None:
            return None
        try:
            r = await self._client.get("/camera/frame", timeout=self.status_timeout)
            if r.status_code == 200:
                return r.content
            log.info("frame fetch returned HTTP %s: %s", r.status_code, r.text[:120])
            return None
        except Exception as exc:  # noqa: BLE001
            log.info("frame fetch failed: %s", exc)
            return None

    async def frame_rgb(self) -> Any:
        """The newest camera frame decoded to an HxWx3 RGB numpy array, or None.

        The vision code needs pixels, not a JPEG container, so decoding happens
        here once instead of at each call site. Note the channel order: OpenCV
        decodes to BGR, and everything downstream (YOLO input, the annotation
        overlay) expects RGB.
        """
        jpeg = await self.frame_jpeg()
        if not jpeg:
            return None
        try:
            import cv2
            import numpy as np

            arr = np.frombuffer(jpeg, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                log.info("could not decode the camera frame")
                return None
            return bgr[:, :, ::-1]
        except Exception as exc:  # noqa: BLE001
            log.info("frame decode failed: %s", exc)
            return None


# --------------------------------------------------------------------------
# tool descriptions handed to the model
# --------------------------------------------------------------------------

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_robot_status",
            "description": (
                "读取机器狗的当前状态：连接状态、姿态、机体高度、速度、"
                "姿态角(rpy)、温度、error_code。在决定任何动作之前先调用它，"
                "确认狗是站着的、连接正常。"
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_robot_actions",
            "description": "列出机器狗支持的全部动作及其参数、取值范围、是否为危险动作。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "do_robot_action",
            "description": (
                "让机器狗执行一个动作。动作名必须来自 list_robot_actions。"
                "常用：stand_up(站起)、stand_down(趴下)、walk_forward(前进)、"
                "walk_backward(后退)、strafe(横移)、turn(转向)、spin(转圈)、"
                "stop(停止)、hello(打招呼)、dance(跳舞)、balance_stand(平衡站立)。"
                "参数用人类单位：距离用米，角度用度，速度用米/秒。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "动作名"},
                    "params": {
                        "type": "object",
                        "description": "动作参数，例如 {\"distance\": 1.0, \"speed\": 0.3}",
                    },
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "emergency_stop",
            "description": "立即让机器狗停止移动（StopMove）。任何时候都可用，不需要确认。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "camera_control",
            "description": "打开或关闭机器狗摄像头。看画面之前必须先打开。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["start", "stop"],
                               "description": "start 打开，stop 关闭"},
                    "fps": {"type": "number", "description": "取帧频率，默认 5"},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "look_through_camera",
            "description": (
                "看一眼机器狗当前看到的画面。返回一帧图像，用于回答"
                "\"前面有什么\"\"能不能过去\"这类空间问题。"
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]
