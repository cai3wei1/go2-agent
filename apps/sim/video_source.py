"""
video_source.py -- make the renderer look like a `VideoStream` to the media layer.

The driver's video path is:

    /camera/frame        -> media.latest_jpeg()      -> stream.latest_jpeg()
    /ws/video            -> broadcaster._loop()      -> stream.latest() -> frame.to_jpeg()

Both pull from the same `VideoStream` object, and the broadcaster only forwards a
frame when its `seq` changes. So the whole job is to supply something with the same
small surface -- `latest()`, `latest_jpeg()`, `running`, `fps`, `info()` -- that
renders on demand instead of decoding a WebRTC track.

That is why this exists rather than a separate `/sim/camera` route: with a matching
source, the **control UI needs no changes at all**. Its existing video panel and
socket work against the simulator unmodified, which is exactly the property that
makes the simulator trustworthy -- the same code path as hardware.

Rendering is gated on `fps` and on `seq`, so a 10 Hz broadcaster polling a 5 fps
source encodes each frame once rather than twice.
"""
from __future__ import annotations

import time
from typing import Any, Optional

from . import camera as cam
from .params import CameraParams


class _Frame:
    """The minimum the broadcaster needs: a sequence number and JPEG bytes."""

    __slots__ = ("seq", "jpeg", "captured_at")

    def __init__(self, seq: int, jpeg: bytes, captured_at: float) -> None:
        self.seq = seq
        self.jpeg = jpeg
        self.captured_at = captured_at

    def to_jpeg(self, quality: Optional[int] = None) -> Optional[bytes]:
        # Re-encoding is pointless: the frame is already JPEG. Returning the bytes
        # keeps the broadcaster's `to_jpeg(...)` call working.
        return self.jpeg


class SimVideoStream:
    """A video source backed by the renderer."""

    def __init__(self, ctl, params: CameraParams, fps: float = 5.0,
                 jpeg_quality: int = 80) -> None:
        self.ctl = ctl
        self.params = params
        self.fps = max(0.5, float(fps))
        self.jpeg_quality = int(jpeg_quality)
        self._seq = 0
        self._latest: Optional[_Frame] = None
        self._last_render = 0.0
        self._started = False
        self._errors = 0
        self._last_error: Optional[str] = None
        # Same keys `mediia.health()` reads from a real VideoStream.
        self.stats: dict[str, Any] = {
            "produced": 0, "received": 0, "dropped": 0, "encode_calls": 0,
        }

    # -- lifecycle ---------------------------------------------------------

    async def start(self, controller: Any = None) -> None:
        self._started = True

    async def stop(self) -> None:
        self._started = False

    @property
    def has_track(self) -> bool:
        # The simulator always has a picture; there is no track to wait for.
        #
        # A property, matching `go2_agent.media.video.VideoStream`. It was a plain
        # method, and `media.health()` reads `v.has_track` as an attribute -- so
        # the check received a bound method, which is always truthy, and passed
        # for the wrong reason.
        return True

    @property
    def running(self) -> bool:
        return self._started

    # -- frames ------------------------------------------------------------

    def _render_now(self) -> Optional[_Frame]:
        try:
            jpeg = cam.render_jpeg(self.ctl.world, self.ctl.true_pose,
                                   self.ctl.camera_height(), self.params,
                                   quality=self.jpeg_quality,
                                   pitch_deg=self.ctl.camera_pitch_deg())
        except Exception as exc:  # noqa: BLE001
            self._errors += 1
            self._last_error = f"{type(exc).__name__}: {exc}"
            return None
        self._seq += 1
        self.stats["produced"] = self._seq
        self.stats["received"] = self._seq
        self._latest = _Frame(self._seq, jpeg, time.monotonic())
        return self._latest

    def latest(self) -> Optional[_Frame]:
        """Newest frame, rendering only when the frame period has elapsed.

        Returning a fresh `seq` on every call would make the broadcaster re-encode
        the same picture at its own poll rate; holding it steady means the stream
        runs at the configured fps regardless of how often it is polled.
        """
        if not self._started:
            self._started = True
        now = time.monotonic()
        if self._latest is not None and (now - self._last_render) < (1.0 / self.fps):
            return self._latest
        self._last_render = now
        return self._render_now() or self._latest

    def latest_jpeg(self, quality: Optional[int] = None) -> Optional[bytes]:
        f = self.latest()
        return f.jpeg if f else None

    def age(self) -> Optional[float]:
        if self._latest is None:
            return None
        return time.monotonic() - self._latest.captured_at

    def info(self) -> dict[str, Any]:
        return {
            "sim": True,
            "fps_target": self.fps,
            "has_track": True,
            "seq": self._seq,
            "age_s": (round(self.age(), 3) if self.age() is not None else None),
            "render_errors": self._errors,
            "last_error": self._last_error,
            "render_scale": self.params.render_scale,
            "size_px": [int(self.params.width_px * self.params.render_scale),
                        int(self.params.height_px * self.params.render_scale)],
        }


async def install(session) -> None:
    """Swap the media layer's video source for the renderer.

    The broadcaster is rebuilt around the new stream because it captured the old one
    at construction. `_fanout_started` is reset so `start_video()` will start the new
    broadcaster rather than assume one is already running.
    """
    from go2_agent.media.video import FrameBroadcaster

    ctl = session.ctl
    params = session.sim_params.camera if session.sim_params else CameraParams()
    stream = SimVideoStream(ctl, params, fps=session.media.video.fps)
    session.media.video = stream
    session.media.video_broadcaster = FrameBroadcaster(stream)
    session.media._fanout_started = False
    await session.media.start_video()
