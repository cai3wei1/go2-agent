"""
media -- the robot's camera (and later, its microphone).

Kept separate from `go2_agent.actions` on purpose: actions move the robot, media
observes it. Neither imports the other; both depend on `go2_core`.

    from go2_agent.media import Go2Media

    media = Go2Media(fps=5)
    media.register(controller)          # BEFORE controller.connect()
    await controller.connect()
    await media.start_video()           # sends switchVideoChannel(True) itself

    jpeg = media.latest_jpeg()          # newest frame, or None
    print(media.health())               # is the picture actually flowing?

Files:

    video.py    the stream: pull frames, keep only the newest, encode JPEG
    media.py    Go2Media facade: attach / start / stop, plus fan-out to viewers
    api.py      agent-facing tools + tool schemas (camera_start, look, ...)

Two hardware facts are baked in here because getting either wrong means a black
screen with no error: the robot's camera stays off until `switchVideoChannel(True)`
is sent, and the WebRTC library drops video frames unless its track handler is
patched before the handshake (done in `go2_core`).
"""

from __future__ import annotations

from .api import (  # noqa: F401
    MEDIA_TOOLS,
    camera_start,
    camera_status,
    camera_stop,
    list_media_tools,
    look,
    media_tool,
    media_tool_schemas,
    run_media_tool,
)
from .media import Go2Media  # noqa: F401
from .video import Frame, FrameBroadcaster, VideoStream  # noqa: F401

__all__ = [
    "Go2Media",
    "VideoStream",
    "Frame",
    "FrameBroadcaster",
    "MEDIA_TOOLS",
    "media_tool",
    "run_media_tool",
    "list_media_tools",
    "media_tool_schemas",
    "camera_start",
    "camera_stop",
    "camera_status",
    "look",
]
