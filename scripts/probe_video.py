#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
probe_video.py  （在 WSL 里运行）

只诊断，不推流不动作：机器狗到底有没有在发视频帧？

背景：日志显示库的 `Track received: video` 触发了，但视频 handler 从未被调用，
说明驱动卡在 on_track 里的 `await track.recv()`（取第一帧）。两种可能：
  A. 狗没有真正推视频帧（SDP 里协商了视频轨，但没有 RTP 数据）；
  B. 帧在到，但第一帧永远取不到（例如需要先开视频开关）。

诊断手段：
  1. 拦截 WebRTCVideoChannel.track_handler，记录它何时被调用、拿到的 track；
  2. 看看这个 track 的内部状态（类型、编码、receiver 的 jitter buffer）；
  3. 直接对 track 调 recv()，看能不能在超时内拿到帧 —— 拿到就说明帧在，
     拿不到就说明流里没数据。
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import time
from typing import Any, Optional

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from go2_agent.go2_core import Go2Controller, Go2Target, configure_logging  # noqa: E402
from unitree_webrtc_connect.webrtc_video import WebRTCVideoChannel          # noqa: E402

log = configure_logging(name="go2.probevideo")

LINES: list[str] = []


def out(msg: str) -> None:
    LINES.append(str(msg))


async def main() -> int:
    seen_tracks: list[Any] = []
    handler_called = asyncio.Event()

    # Tap the class-level handler without consuming the track: we only record it.
    original_handler = WebRTCVideoChannel.track_handler

    async def tapped_handler(self: Any, track: Any) -> None:
        seen_tracks.append(track)
        handler_called.set()
        with contextlib.suppress(Exception):
            out("handler called: kind=%s" % getattr(track, "kind", "?"))
        await original_handler(self, track)

    WebRTCVideoChannel.track_handler = tapped_handler

    # Also tap on_track indirectly: record when the driver logs it by watching
    # the connection's video object after connect.
    ctl = Go2Controller(Go2Target(mode="ap"))
    t_connect0 = time.monotonic()
    try:
        await ctl.connect(timeout=25.0, attempts=2, delay=8.0)
    except Exception as exc:  # noqa: BLE001
        out("connect failed: %s: %s" % (type(exc).__name__, exc))
        _write()
        return 2
    out("connected after %.1fs" % (time.monotonic() - t_connect0))

    conn = ctl.conn
    video = getattr(conn, "video", None)
    out("conn.video object: %r" % (video,))
    out("video.track_callbacks: %r" % (getattr(video, "track_callbacks", None),))

    # Inspect the peer connection's receivers -- this is where the track lives.
    pc = getattr(conn, "pc", None)
    out("pc: %r" % (pc,))
    recvs = list(getattr(pc, "getReceivers", lambda: [])())
    out("receivers: %d" % len(recvs))
    for i, r in enumerate(recvs):
        track = getattr(r, "track", None)
        out("  [%d] kind=%s track=%r" % (i, getattr(track, "kind", "?"), track))
        if track is not None:
            out("       kind=%s readyState=%s"
                % (getattr(track, "kind", "?"), getattr(track, "readyState", "?")))
            # aiortc keeps decoded frames in the track's internal queue
            q = getattr(track, "_queue", None)
            if q is not None:
                with contextlib.suppress(Exception):
                    out("       _queue size=%d" % q.qsize())

    # Give the driver a few seconds to reach its warm-up recv()
    out("")
    out("waiting 6s for the driver to reach its warm-up recv() ...")
    await asyncio.sleep(6.0)
    out("handler_called=%s  seen_tracks=%d"
        % (handler_called.is_set(), len(seen_tracks)))

    # If we can grab a track ourselves, try to actually read a frame from it.
    track = next((getattr(r, "track", None) for r in recvs
                  if getattr(getattr(r, "track", None), "kind", None) == "video"), None)
    if track is None:
        out("no video track on any receiver -- the robot negotiated no video")
    else:
        out("")
        out("attempting track.recv() with a 10s timeout ...")
        t0 = time.monotonic()
        try:
            frame = await asyncio.wait_for(track.recv(), timeout=10.0)
            out("GOT FRAME after %.2fs: type=%s" % (time.monotonic() - t0, type(frame)))
            for attr in ("width", "height", "format", "pts", "time_base"):
                out("   %s = %s" % (attr, getattr(frame, attr, "?")))
            q = getattr(track, "_queue", None)
            if q is not None:
                out("   _queue size now=%d" % q.qsize())
        except asyncio.TimeoutError:
            out("TIMEOUT: no video frame within 10s -- the stream carries no data")
            out("(this usually means the robot is not encoding/sending video, "
                "even though the track was negotiated)")
        except Exception as exc:  # noqa: BLE001
            out("recv() raised %s: %s" % (type(exc).__name__, exc))

    WebRTCVideoChannel.track_handler = original_handler
    with contextlib.suppress(Exception):
        await ctl.disconnect()
    _write()
    return 0


def _write() -> None:
    with open("/tmp/probe_video.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        sys.exit(asyncio.run(main()))
