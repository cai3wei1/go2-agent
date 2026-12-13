"""
video.py -- receive the Go2's camera as frames, continuously.

Two robot-specific facts make this more than a `track.recv()` loop, and both
were established by measurement on real hardware, not by reading docs:

1. **The video channel is off by default.** The SDP negotiates a video track and
   a receiver exists, but not a single byte of RTP arrives until the client
   sends `switchVideoChannel(True)` on the data channel (a `{"type":"vid",
   "data":"on"}` message). Without it every read blocks forever and the stream
   looks broken.

2. **The library silently discards video.** Its `on_track` handler in
   `webrtc_driver.init_webrtc` runs *during* `setRemoteDescription`, i.e. inside
   `connect()`, and calls `self.video.track_handler(track)` which dispatches to
   an empty `track_callbacks` list. Registering a callback after `connect()`
   returns is always too late. `go2_core` therefore patches the class method at
   import time and routes the track to whoever registered via
   `Go2Controller.on_video_track()`.

So a working video path is: patch (done in go2_core) + `switchVideoChannel(True)`
+ a single `recv()` loop. This module owns the last part.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

log = logging.getLogger("go2.media.video")


# --------------------------------------------------------------------------
# frame
# --------------------------------------------------------------------------

@dataclass
class Frame:
    """One decoded video frame, plus what it takes to hand it to a web client."""

    array: Any                     # numpy uint8, HxWx3, RGB
    seq: int                       # monotonically increasing
    captured_at: float             # time.monotonic() when produced
    width: int
    height: int
    source_format: str = ""        # whatever PyAV reported (yuv420p, ...)

    def to_jpeg(self, quality: int = 80) -> Optional[bytes]:
        """Encode to JPEG. RGB is swapped to BGR only here, for OpenCV."""
        try:
            import cv2
        except ImportError:
            log.warning("cv2 unavailable -- cannot encode JPEG")
            return None
        try:
            bgr = self.array[:, :, ::-1]
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            return buf.tobytes() if ok else None
        except Exception as exc:  # noqa: BLE001
            log.warning("JPEG encode failed: %s", exc)
            return None

    def to_rgb_array(self) -> Any:
        """The raw RGB array, for anything that wants pixels rather than JPEG."""
        return self.array

    def save(self, path: str, quality: int = 90) -> bool:
        import cv2

        bgr = self.array[:, :, ::-1]
        return bool(cv2.imwrite(path, bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]))


# --------------------------------------------------------------------------
# stream
# --------------------------------------------------------------------------

class VideoStream:
    """Pulls frames from the video track and keeps only the newest.

    Design choices and why:

    * **Keep the latest frame, not a queue.** A queue grows without bound when a
      consumer is slower than the camera, and the latency it adds is invisible
      until it hurts. Dropping stale frames is correct for "show me what the dog
      sees now", which is the only thing this is for.
    * **Rate-limit at the source.** Decoding every frame competes with the
      control loop on the same event loop, and command cadence matters on this
      robot (10 Hz was measurably too slow for walking). So extra frames are
      received and discarded rather than decoded and queued.
    * **Learn the geometry from the first frame.** No size is assumed up front;
      `width`/`height` are only known once a frame exists.
    """

    def __init__(self, fps: float = 5.0, jpeg_quality: int = 80,
                 switch_on_start: bool = True) -> None:
        self.fps = max(0.5, float(fps))
        self.jpeg_quality = int(jpeg_quality)
        self.switch_on_start = switch_on_start

        self._track: Optional[Any] = None
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()
        self._started_at: Optional[float] = None

        # Latest-frame slot. Guarded only by the event loop being single
        # threaded: assignment of a reference is atomic enough for readers.
        self._latest: Optional[Frame] = None
        self._seq = 0

        # Stats, for the UI and for diagnosing "the picture is frozen".
        self.stats: dict[str, Any] = {
            "received": 0,       # frames pulled off the track
            "produced": 0,       # frames kept (after rate limiting)
            "dropped": 0,        # frames discarded by rate limiting
            "encode_calls": 0,
            "decode_errors": 0,
            "max_gap_s": 0.0,
            "first_frame_s": None,
            "width": None,
            "height": None,
            "source_format": None,
            "last_frame_at": None,
            "errors": 0,
            "running": False,
        }

    # -- wiring -----------------------------------------------------------

    def attach(self, track: Any) -> None:
        """Hand over the video track. Called by the Go2Controller callback."""
        self._track = track
        log.info("video track attached (%sx%s)", getattr(track, "width", "?"),
                 getattr(track, "height", "?"))

    @property
    def has_track(self) -> bool:
        return self._track is not None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    # -- lifecycle --------------------------------------------------------

    async def start(self, controller: Any = None) -> None:
        """Begin consuming frames. Idempotent.

        `controller` is only needed for `switch_on_start`: it supplies the data
        channel used to turn the robot's video on.
        """
        if self.running:
            return
        self._stop.clear()
        self._started_at = time.monotonic()
        self.stats["running"] = True

        if self.switch_on_start and controller is not None:
            await self._enable_robot_video(controller)

        self._task = asyncio.create_task(self._loop(), name="go2-video")
        log.info("video stream started at %.1f fps", self.fps)

    async def _enable_robot_video(self, controller: Any) -> None:
        """Send switchVideoChannel(True) and wait for the track.

        Without this the robot never starts encoding, which is the single most
        confusing failure mode this module has: everything looks connected.
        """
        try:
            channel = getattr(getattr(controller, "conn", None), "datachannel", None)
            if channel is None:
                log.warning("no data channel yet -- cannot enable video")
                return
            channel.switchVideoChannel(True)
            log.info("sent switchVideoChannel(True) to enable the camera")
        except Exception as exc:  # noqa: BLE001
            log.warning("could not enable video channel: %s", exc)

        # The track is delivered by the go2_core patch; give it a moment.
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and self._track is None:
            await asyncio.sleep(0.1)
        if self._track is None:
            log.warning("video track did not arrive within 10s")

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None
        self.stats["running"] = False
        log.info("video stream stopped")

    # -- the loop ---------------------------------------------------------

    async def _loop(self) -> None:
        interval = 1.0 / self.fps
        next_produce = time.monotonic()
        last_produced = 0.0

        while not self._stop.is_set():
            if self._track is None:
                await asyncio.sleep(0.2)
                continue

            try:
                frame = await asyncio.wait_for(self._track.recv(), timeout=3.0)
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                log.info("video track ended: %s: %s", type(exc).__name__, exc)
                break

            now = time.monotonic()
            self.stats["received"] += 1

            if self.stats["first_frame_s"] is None:
                self.stats["first_frame_s"] = now - (self._started_at or now)
                self.stats["width"] = getattr(frame, "width", None)
                self.stats["height"] = getattr(frame, "height", None)
                self.stats["source_format"] = str(getattr(frame, "format", ""))
                log.info("first video frame after %.2fs: %sx%s %s",
                         self.stats["first_frame_s"], self.stats["width"],
                         self.stats["height"], self.stats["source_format"])

            # Rate limit: skip decoding entirely for frames we will not keep.
            if now < next_produce:
                self.stats["dropped"] += 1
                continue
            next_produce = now + interval

            if last_produced:
                self.stats["max_gap_s"] = max(self.stats["max_gap_s"], now - last_produced)
            last_produced = now

            array = self._to_rgb(frame)
            if array is None:
                self.stats["decode_errors"] += 1
                continue

            self._seq += 1
            self._latest = Frame(
                array=array,
                seq=self._seq,
                captured_at=now,
                width=int(getattr(frame, "width", array.shape[1])),
                height=int(getattr(frame, "height", array.shape[0])),
                source_format=self.stats["source_format"] or "",
            )
            self.stats["produced"] += 1
            self.stats["last_frame_at"] = now

        self.stats["running"] = False

    @staticmethod
    def _to_rgb(frame: Any) -> Optional[Any]:
        """Normalise any decoded frame to HxWx3 RGB uint8.

        `reformat` is used rather than indexing planes by hand because the
        camera's pixel format is not fixed: yuv420p today, possibly nv12 or
        rgba on other firmware. PyAV handles all of them.
        """
        try:
            rgb = frame.reformat(width=frame.width, height=frame.height, format="rgb24")
            return rgb.to_ndarray(format="rgb24")
        except Exception:  # noqa: BLE001
            try:
                return frame.to_ndarray(format="rgb24")
            except Exception as exc2:  # noqa: BLE001
                log.info("cannot convert frame to RGB: %s", exc2)
                return None

    # -- access -----------------------------------------------------------

    def latest(self) -> Optional[Frame]:
        """The most recent frame, or None if none has arrived yet."""
        return self._latest

    def latest_jpeg(self, quality: Optional[int] = None) -> Optional[bytes]:
        """JPEG bytes of the newest frame -- what a web client wants."""
        frame = self._latest
        if frame is None:
            return None
        self.stats["encode_calls"] += 1
        return frame.to_jpeg(self.jpeg_quality if quality is None else quality)

    def age(self) -> Optional[float]:
        """Seconds since the newest frame was produced, or None if never."""
        if self._latest is None:
            return None
        return time.monotonic() - self._latest.captured_at

    def info(self) -> dict[str, Any]:
        """JSON-serialisable state, for /status and the UI."""
        out = dict(self.stats)
        out["fps_target"] = self.fps
        out["has_track"] = self.has_track
        out["seq"] = self._seq
        age = self.age()
        out["age_s"] = round(age, 3) if age is not None else None
        if self._started_at:
            out["uptime_s"] = round(time.monotonic() - self._started_at, 1)
        return out


# --------------------------------------------------------------------------
# fan-out (for many websocket viewers)
# --------------------------------------------------------------------------

class FrameBroadcaster:
    """Fan a single video stream out to many slow consumers without blocking.

    Each subscriber gets its own "latest frame" slot rather than a queue: a
    browser tab on a slow link should fall behind in *time*, never in *memory*.
    """

    def __init__(self, stream: VideoStream) -> None:
        self.stream = stream
        self._subscribers: dict[int, asyncio.Queue] = {}
        self._next_id = 1
        self._task: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()

    def subscribe(self, maxsize: int = 2) -> tuple[int, asyncio.Queue]:
        sid = self._next_id
        self._next_id += 1
        q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._subscribers[sid] = q
        return sid, q

    def unsubscribe(self, sid: int) -> None:
        self._subscribers.pop(sid, None)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    async def start(self, poll_hz: float = 10.0) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._loop(poll_hz), name="go2-video-fanout")

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None

    async def _loop(self, poll_hz: float) -> None:
        interval = 1.0 / max(1.0, poll_hz)
        last_seq = 0
        while not self._stop.is_set():
            await asyncio.sleep(interval)
            frame = self.stream.latest()
            if frame is None or frame.seq == last_seq:
                continue
            last_seq = frame.seq
            jpeg = frame.to_jpeg(self.stream.jpeg_quality)
            if jpeg is None:
                continue
            for sid, q in list(self._subscribers.items()):
                if q.full():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        q.get_nowait()      # drop the stale one
                with contextlib.suppress(asyncio.QueueFull):
                    q.put_nowait((frame.seq, jpeg))
