"""
media.py -- the media facade: one object that owns the robot's video stream.

Kept deliberately thin. Its job is to answer three questions cleanly:

  * how do I attach this to a connected `Go2Controller`?      -> `attach()`
  * how do I start and stop the camera?                       -> `start_video()` / `stop_video()`
  * what does the UI/agent get back?                          -> `latest_jpeg()` / `info()`

The camera is started on demand, never automatically: on this robot a live
video feed costs real CPU on the same event loop that sends motion commands,
so it should only run when somebody is actually watching.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from .video import Frame, FrameBroadcaster, VideoStream

log = logging.getLogger("go2.media")


class Go2Media:
    """Owns the robot's media channels and their lifecycle.

    Attach once after `Go2Controller.connect()`, then start/stop the camera as
    needed. `attach()` must be called before `connect()` for video: see the note
    about the library's frame-dropping handler in `video.py`.
    """

    def __init__(self, fps: float = 5.0, jpeg_quality: int = 80) -> None:
        self.video = VideoStream(fps=fps, jpeg_quality=jpeg_quality)
        self.video_broadcaster = FrameBroadcaster(self.video)
        self._controller: Optional[Any] = None
        self._fanout_started = False

    # -- wiring -----------------------------------------------------------

    def register(self, controller: Any) -> None:
        """Tell the controller to hand us the video track.

        Call this BEFORE `controller.connect()`: the robot's track is delivered
        during the handshake, and the library would otherwise consume it and
        throw the frames away.
        """
        self._controller = controller
        controller.on_video_track(self.video.attach)
        log.info("media registered as the video consumer")

    @property
    def controller(self) -> Optional[Any]:
        return self._controller

    # -- lifecycle --------------------------------------------------------

    async def start_video(self, fps: Optional[float] = None) -> None:
        """Turn the camera on and begin keeping the newest frame.

        No waiting for the track here: `VideoStream.start()` sends the
        `switchVideoChannel(True)` that makes the robot begin encoding, and then
        waits for the track itself. Waiting before that call was backwards --
        the track cannot arrive until the switch is sent.
        """
        if fps is not None:
            self.video.fps = max(0.5, float(fps))

        await self.video.start(self._controller)

        if not self._fanout_started:
            await self.video_broadcaster.start(poll_hz=10.0)
            self._fanout_started = True

    async def stop_video(self) -> None:
        await self.video.stop()
        if self._fanout_started:
            await self.video_broadcaster.stop()
            self._fanout_started = False

    async def close(self) -> None:
        await self.stop_video()

    # -- consumer surface -------------------------------------------------

    @property
    def video_running(self) -> bool:
        return self.video.running

    def latest_frame(self) -> Optional[Frame]:
        return self.video.latest()

    def latest_jpeg(self, quality: Optional[int] = None) -> Optional[bytes]:
        return self.video.latest_jpeg(quality)

    def video_age(self) -> Optional[float]:
        return self.video.age()

    def info(self) -> dict[str, Any]:
        """Everything a status endpoint or UI panel needs, as plain JSON types."""
        return {
            "video": self.video.info(),
            "video_viewers": self.video_broadcaster.subscriber_count,
        }

    def health(self) -> dict[str, Any]:
        """A blunt answer to: is the picture actually flowing?"""
        v = self.video
        age = v.age()
        if not v.has_track:
            state = "no_track"
            detail = "the robot has not delivered a video track yet"
        elif not v.running:
            state = "stopped"
            detail = "the stream is not consuming frames"
        elif v.latest() is None:
            state = "no_frames"
            detail = ("track present but no frame decoded -- the camera is "
                      "probably still switched off (switchVideoChannel)")
        elif age is not None and age > 3.0:
            state = "stale"
            detail = f"newest frame is {age:.1f}s old"
        else:
            state = "ok"
            detail = "frames are arriving"
        return {"state": state, "detail": detail,
                "age_s": round(age, 3) if age is not None else None,
                "produced": v.stats.get("produced"),
                "received": v.stats.get("received")}
