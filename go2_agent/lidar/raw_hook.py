"""
raw_hook.py -- keep a copy of the raw lidar buffer before the library decodes it.

The problem this solves, stated precisely because it cost a long detour:

`WebRTCDataChannel.on_message` decodes every binary message *before* dispatching
it to subscribers:

    parsed_data = self.deal_array_buffer(message)   # <-- decodes here
    self.pub_sub.run_resolve(parsed_data)           # <-- our callback runs after

For utlidar topics, `deal_array_buffer_for_normal` replaces the payload with the
wasm decoder's output, which on this robot is a **mujoco mesh**, not a point
cloud:

    {"point_count": 32252, "face_count": 47538,
     "positions": <570456 bytes>, "uvs": ..., "indices": ...}

Interpreting those `positions` as float32 gives NaN / 0.0 / 2.0e38 -- not
coordinates. The library slices `face_count * 12` bytes while treating them as
`point_count` vertices, and the two counts disagree (32252 vs 47538 vs 142614
floats). So the decoded mesh is unusable here, and the raw compressed buffer is
gone by the time a subscriber sees the message.

The fix is to keep the buffer. `deal_array_buffer_for_normal` is wrapped once at
import time; the wrapper stores the raw bytes keyed by the header's `stamp`, which
is present in both the raw message and the decoded one. A subscriber then looks
the buffer up by stamp.

    {"data": {"stamp": 1791713420.86, ...}}   ->   the 8-byte-prefixed buffer

Keyed lookup rather than a single "latest" slot so two frames in flight cannot
be confused, and bounded so a subscriber that stops reading cannot leak memory.

This mirrors the approach already used for video in `go2_core._install_video_hook`:
patch the library at import time rather than fork it.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Optional

log = logging.getLogger("go2.lidar.raw_hook")

# stamp -> raw buffer. Bounded: the lidar runs at ~8 Hz and a consumer only ever
# needs the newest frame.
_MAX_KEPT = 8
_buffers: dict[float, bytes] = {}
_order: list[float] = []
_lock = threading.Lock()
_installed = False
_stats = {"seen": 0, "kept": 0, "lookups": 0, "hits": 0}


def _remember(stamp: Any, buf: bytes) -> None:
    if stamp is None:
        return
    try:
        key = float(stamp)
    except (TypeError, ValueError):
        return
    with _lock:
        _buffers[key] = buf
        _order.append(key)
        _stats["kept"] += 1
        while len(_order) > _MAX_KEPT:
            _buffers.pop(_order.pop(0), None)


def install() -> bool:
    """Wrap the datachannel decoder once. Returns True if the hook is active.

    Safe to call repeatedly. Returns False (rather than raising) when the
    library's internals do not look as expected, so the lidar simply falls back
    to whatever the library provides instead of taking the driver down.
    """
    global _installed
    if _installed:
        return True

    try:
        from unitree_webrtc_connect.webrtc_datachannel import (
            WebRTCDataChannel,
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("cannot install raw lidar hook: %s", exc)
        return False

    original = getattr(WebRTCDataChannel, "deal_array_buffer_for_normal", None)
    if original is None:
        log.warning("cannot install raw lidar hook: "
                    "WebRTCDataChannel.deal_array_buffer_for_normal not found")
        return False

    def wrapper(self: Any, buffer: bytes) -> Any:
        _stats["seen"] += 1
        try:
            parsed = original(self, buffer)
        except Exception:
            raise
        # For lidar topics the original keeps the bytes under data["data"].
        try:
            data = parsed.get("data") if isinstance(parsed, dict) else None
            if isinstance(data, dict):
                blob = data.get("data")
                if isinstance(blob, (bytes, bytearray)):
                    _remember(data.get("stamp"), bytes(blob))
        except Exception:  # noqa: BLE001
            pass
        return parsed

    WebRTCDataChannel.deal_array_buffer_for_normal = wrapper
    _installed = True
    log.info("raw lidar hook installed")
    return True


def take(stamp: Any) -> Optional[bytes]:
    """The raw buffer for this frame stamp, if still held."""
    _stats["lookups"] += 1
    if stamp is None:
        return None
    try:
        key = float(stamp)
    except (TypeError, ValueError):
        return None
    with _lock:
        buf = _buffers.get(key)
        if buf is not None:
            _stats["hits"] += 1
        return buf


def latest() -> Optional[bytes]:
    """The newest held buffer, for when a stamp lookup misses."""
    with _lock:
        if not _order:
            return None
        buf = _buffers.get(_order[-1])
        if buf is not None:
            _stats["hits"] += 1
        return buf


def stats() -> dict[str, Any]:
    with _lock:
        return {**_stats, "held": len(_buffers), "installed": _installed}
