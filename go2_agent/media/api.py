"""
api.py -- the media interface an agent (or any other program) calls.

Mirrors the shape of `go2_agent.actions`: plain async functions that take the
media object as their first argument, each carrying a `tool_schema()` so a
language model can call them without bespoke glue.

Deliberately NOT in `actions/`: motion lives there, media lives here. The two
packages do not import each other; both sit on top of `go2_core`.
"""

from __future__ import annotations

import base64
import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .media import Go2Media

MEDIA_TOOLS: dict[str, "MediaToolSpec"] = {}


@dataclass
class MediaToolSpec:
    name: str
    fn: Any
    description: str
    params_zh: dict[str, str] = field(default_factory=dict)
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)

    def signature(self) -> dict[str, Any]:
        sig = inspect.signature(self.fn)
        out: dict[str, Any] = {}
        for pname, param in sig.parameters.items():
            if pname in ("media",):
                continue
            annotation = param.annotation
            if annotation is inspect.Parameter.empty:
                kind = "any"
            elif annotation in (int, float):
                kind = "number"
            elif annotation is bool:
                kind = "boolean"
            elif annotation is str:
                kind = "string"
            else:
                kind = getattr(annotation, "__name__", "any")
            item: dict[str, Any] = {
                "type": kind,
                "description": self.params_zh.get(pname, ""),
            }
            if param.default is not inspect.Parameter.empty:
                item["default"] = param.default
            if pname in self.bounds:
                item["minimum"], item["maximum"] = self.bounds[pname]
            out[pname] = item
        return out

    def tool_schema(self) -> dict[str, Any]:
        """OpenAI/DeepSeek-style function-calling schema."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.signature(),
                    "required": [
                        n for n, p in inspect.signature(self.fn).parameters.items()
                        if n not in ("media",)
                        and p.default is inspect.Parameter.empty
                    ],
                },
            },
        }


def media_tool(name: str, description: str,
               params_zh: Optional[dict[str, str]] = None,
               bounds: Optional[dict[str, tuple[float, float]]] = None):
    """Register an async function as a callable media tool."""

    def decorator(fn):
        if name in MEDIA_TOOLS:
            raise ValueError(f"duplicate media tool: {name!r}")
        MEDIA_TOOLS[name] = MediaToolSpec(
            name=name, fn=fn, description=description,
            params_zh=params_zh or {}, bounds=bounds or {},
        )
        return fn

    return decorator


# --------------------------------------------------------------------------
# tools
# --------------------------------------------------------------------------

@media_tool(
    "camera_start",
    "打开机器狗摄像头，开始获取画面（不打开就没有画面）",
    params_zh={"fps": "取帧频率，1~15，默认 5"},
    bounds={"fps": (1.0, 15.0)},
)
async def camera_start(media: Go2Media, fps: float = 5.0) -> dict[str, Any]:
    await media.start_video(fps=fps)
    # Wait briefly for the first frame so the caller learns whether it worked.
    deadline = time.monotonic() + 6.0
    while time.monotonic() < deadline and media.latest_frame() is None:
        import asyncio
        await asyncio.sleep(0.2)
    return {
        "ok": media.latest_frame() is not None,
        "fps": media.video.fps,
        "health": media.health(),
        "info": media.video.info(),
    }


@media_tool("camera_stop", "关闭摄像头，停止取帧（省 CPU）")
async def camera_stop(media: Go2Media) -> dict[str, Any]:
    await media.stop_video()
    return {"ok": True, "running": media.video_running}


@media_tool("camera_status", "查询摄像头状态：是否在跑、收到多少帧、画面是否新鲜")
async def camera_status(media: Go2Media) -> dict[str, Any]:
    return {"running": media.video_running, "health": media.health(),
            "info": media.video.info()}


@media_tool(
    "look",
    "看一眼当前的画面：返回最新一帧的 JPEG（base64）。用于判断前方有什么、"
    "能不能通过等空间感知问题。",
    params_zh={"quality": "JPEG 质量 30~95，默认 80", "max_age_s": "画面最大可接受陈旧度（秒）"},
    bounds={"quality": (30.0, 95.0), "max_age_s": (0.0, 10.0)},
)
async def look(media: Go2Media, quality: int = 80,
               max_age_s: float = 2.0) -> dict[str, Any]:
    """Return the newest frame as base64 JPEG, for a vision model or the UI.

    `max_age_s` guards against handing back a stale picture as if it were live:
    if the camera is off or the stream has stalled, this reports that instead of
    silently returning an old frame, because a vision model cannot tell.
    """
    age = media.video_age()
    if media.latest_frame() is None:
        return {"ok": False,
                "error": "no frame yet -- call camera_start() first",
                "health": media.health()}
    if age is not None and age > max_age_s:
        return {"ok": False,
                "error": f"newest frame is {age:.1f}s old (limit {max_age_s}s)",
                "age_s": round(age, 3),
                "health": media.health()}

    jpeg = media.latest_jpeg(quality)
    if jpeg is None:
        return {"ok": False, "error": "could not encode the current frame"}

    frame = media.latest_frame()
    return {
        "ok": True,
        "age_s": round(age, 3) if age is not None else None,
        "width": frame.width,
        "height": frame.height,
        "bytes": len(jpeg),
        "seq": frame.seq,
        "jpeg_base64": base64.b64encode(jpeg).decode("ascii"),
    }


async def run_media_tool(media: Go2Media, name: str,
                         params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Call a media tool by name, clamping numeric parameters to their bounds."""
    params = dict(params or {})
    spec = MEDIA_TOOLS.get(name)
    if spec is None:
        return {"ok": False, "error": f"unknown media tool {name!r}",
                "available": sorted(MEDIA_TOOLS)}

    for pname, (low, high) in spec.bounds.items():
        if pname in params and isinstance(params[pname], (int, float)):
            raw = float(params[pname])
            params[pname] = max(low, min(high, raw))

    try:
        result = await spec.fn(media, **params)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if isinstance(result, dict):
        return result
    return {"ok": True, "result": result}


def list_media_tools() -> list[str]:
    return sorted(MEDIA_TOOLS)


def media_tool_schemas() -> list[dict[str, Any]]:
    return [MEDIA_TOOLS[n].tool_schema() for n in list_media_tools()]
