"""
decoder.py -- compressed voxel map + odom pose -> body-frame obstacle reports.

Getting points out of `rt/utlidar/voxel_map_compressed` took several wrong
attempts, so the two dead ends are recorded here to stop anyone repeating them:

  1. **The library's decoded dict is a trap.** For utlidar topics the
     datachannel replaces the payload with the wasm decoder's output, which is a
     *mujoco mesh* -- `{indices, positions, uvs, point_count, face_count}`. Those
     `positions` are raw vertex bytes (the library slices `face_count * 12` of
     them), not metre coordinates. Reading them as points yields nonsense like
     z = 9.0, 11.0, 13.0 and y = -151 m. It looks like data; it is a mesh.

  2. **The payload nests deeper than it appears.** The callback receives
     `{"data": {"data": <decoded mesh>, ...}}`, so the raw bytes are not at
     `message["data"]["data"]`. The buffer seen on the wire is:

         b'\xcd\x00\xc5!{"type":"msg","topic":"rt/utlidar/voxel_map_compressed",
            "data":{"stamp":...,"frame_id":"odom","resolution":0.05,
                    "src_size":77824,"origin":[-1.275,-4.325,-0.625],
                    "width":[128,128,38]}}' + <lz4 payload>

     i.e. a 4-byte length prefix, the JSON header, then the compressed bytes.

What actually works, and is what this module does: expand the **lz4 bitfield**
and scale the voxel indices by `resolution` and `origin`. That path is proven --
a probe using the library's *native* decoder reported 23,290 points per frame
with bounds x[-1.125, 5.225] y[-4.475, 1.875] z[-0.175, 1.275] metres.

If a pre-expanded metre array ever arrives, it is used directly; everything else
goes through the bitfield expansion. The number of points consumed and the
coordinate bounds are reported in the status so a wrong source is visible from
`/lidar/status` rather than needing another connect cycle to diagnose.
"""

from __future__ import annotations

import json
import logging
import struct
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("go2.lidar.decoder")


@dataclass
class PointCloud:
    """One decoded lidar frame, in metres, in the odom frame."""

    points: Any                       # numpy (N, 3) float64, metres
    origin: Optional[list[float]] = None
    resolution: Optional[float] = None
    received_at: float = 0.0
    source: str = ""

    @property
    def count(self) -> int:
        return 0 if self.points is None else int(len(self.points))

    @property
    def empty(self) -> bool:
        return self.count == 0

    def bounds(self) -> dict[str, list[float]]:
        if self.empty:
            return {}
        import numpy as np
        arr = np.asarray(self.points)
        return {axis: [round(float(arr[:, i].min()), 3), round(float(arr[:, i].max()), 3)]
                for i, axis in enumerate("xyz")}

    def summary(self) -> dict[str, Any]:
        return {"points": self.count, "resolution": self.resolution,
                "origin": self.origin, "bounds": self.bounds(),
                "source": self.source}


def bits_to_points(buf: bytes, origin: Any, resolution: float) -> Any:
    """Expand the lz4-decompressed voxel bitfield into (N, 3) metres.

    Bit set = occupied 5 cm voxel. Layout (from the vendor decoder):

        index = byte_index * 8 + bit      (MSB first within the byte)
        z     = index // 0x800
        n     = index %  0x800
        y     = n // 0x10
        x     = (n % 0x10) * 8 + bit
        point = [x, y, z] * resolution + origin
    """
    import numpy as np

    arr = np.frombuffer(buf, dtype=np.uint8)
    nonzero = np.nonzero(arr)[0]
    if nonzero.size == 0:
        return np.empty((0, 3), dtype=float)

    bits = np.unpackbits(arr[nonzero]).reshape(-1, 8)
    z = nonzero // 0x800
    n = nonzero % 0x800
    y = n // 0x10
    x_base = (n % 0x10) * 8

    z_rep = np.repeat(z, 8)
    y_rep = np.repeat(y, 8)
    x = np.repeat(x_base, 8) + np.tile(np.arange(8), nonzero.size)

    mask = bits.ravel() == 1
    pts = np.column_stack((x[mask], y_rep[mask], z_rep[mask]))
    return pts * float(resolution) + np.asarray(origin, dtype=float)


def parse_buffer(buf: bytes) -> Optional[dict[str, Any]]:
    """Parse a data-channel buffer into {header, payload}.

    The real layout, read off the wire:

        <uint32 marker = 2><uint32 json_length><json><lz4 payload>
        \\x02\\x00\\x00\\x00 \\xcd\\x00\\x00\\x00  {"type":"msg",...}

    i.e. an 8-byte prefix, not the 4-byte one the vendor's own reader suggests.
    (`deal_array_buffer` splits the first four bytes into two uint16 and compares
    them to 2 and 0, then hands `buffer[4:]` on -- which is why the JSON length
    ends up at offset 4 of what it passes along, not offset 0.)

    Candidates are tried in order and each is validated by actually decoding the
    bytes as UTF-8 JSON, so a wrong offset fails the decode rather than producing
    a silently malformed header. That self-check matters: the first version of
    this function used the wrong offset and reported "no usable payload" for 240
    consecutive real frames.
    """
    if len(buf) < 8:
        return None

    candidates: list[tuple[int, int]] = []

    # (a) 8-byte prefix: marker + length, as observed on the wire.
    (marker,) = struct.unpack_from("<I", buf, 0)
    (json_len,) = struct.unpack_from("<I", buf, 4)
    if marker in (0, 2) and 0 < json_len <= len(buf) - 8:
        candidates.append((8, 8 + json_len))

    # (b) 4-byte length prefix.
    (json_len4,) = struct.unpack_from("<I", buf, 0)
    if 0 < json_len4 <= len(buf) - 4:
        candidates.append((4, 4 + json_len4))

    # (c) No prefix at all: JSON starts immediately.
    if buf.lstrip()[:1] == b"{":
        end = buf.find(b"}}")
        if end >= 0:
            candidates.append((0, end + 2))

    for start, end in candidates:
        if start >= end or end > len(buf):
            continue
        try:
            header = json.loads(buf[start:end].decode("utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(header, dict) and "topic" in header:
            return {"header": header, "payload": buf[end:],
                    "prefix_bytes": start,
                    "json_length": end - start}
    return None


def decompress(blob: bytes, src_size: Optional[int] = None) -> Optional[bytes]:
    """lz4-decompress, preferring the declared size from the header."""
    try:
        import lz4.block
    except Exception:  # noqa: BLE001
        return None
    for kwargs in ([{"uncompressed_size": int(src_size)}] if src_size else []) + [{}]:
        try:
            return lz4.block.decompress(blob, **kwargs)
        except Exception:  # noqa: BLE001
            continue
    return None


def _as_n3(points: Any) -> Any:
    """Coerce whatever shape arrived into a contiguous (N, 3) float array."""
    import numpy as np

    if points is None:
        return None
    arr = np.asarray(points, dtype=float)
    if arr.ndim == 1:
        if arr.size == 0 or arr.size % 3 != 0:
            return None
        arr = arr.reshape(-1, 3)
    elif arr.ndim == 2 and arr.shape[1] >= 3:
        arr = arr[:, :3]
    else:
        return None
    return np.ascontiguousarray(arr)


def _looks_like_metres(arr: Any) -> bool:
    """Reject mesh vertices: real lidar points sit within a few metres."""
    if arr is None or len(arr) == 0:
        return False
    import numpy as np
    a = np.asarray(arr)
    return bool(np.abs(a).max() < 100.0)


class LidarDecoder:
    """Decodes frames, recording what it saw so failures are diagnosable."""

    def __init__(self) -> None:
        self.frames = 0
        self.failures = 0
        self.last_error: Optional[str] = None
        self.source_counts: dict[str, int] = {}
        self.last_points: Optional[int] = None
        self.last_bounds: Optional[dict[str, list[float]]] = None

    # -- entry point ------------------------------------------------------

    def decode(self, message: dict[str, Any], received_at: float = 0.0) -> Optional[PointCloud]:
        data = (message or {}).get("data")
        if not isinstance(data, dict):
            self._fail(f"message has no 'data' dict (got {type(data).__name__})")
            return None

        header = data
        payload: Optional[bytes] = None
        inner = data.get("data")

        # PRIMARY PATH. Go2Lidar.start() switches the datachannel's decoder to
        # `native`, so the library has already produced a real point cloud and
        # stored it at data["data"]["points"]:
        #
        #     {"data": {"data": {"points": ndarray (N,3) in metres}}}
        #
        # This is the shape the published example relies on. The default
        # `libvoxel` decoder instead leaves a mujoco mesh here, which is why the
        # earlier attempts saw {"positions","uvs","indices",...} and could not
        # find any points.
        if isinstance(inner, dict):
            arr = _as_n3(inner.get("points"))
            if arr is not None:
                self._note_source("library_points")
                return self._ok(arr, header.get("origin") or [0.0, 0.0, 0.0],
                                float(header.get("resolution") or 0.05),
                                received_at, "library_points")

        # Fallbacks, used only when the primary shape is absent.
        try:
            from . import raw_hook
            buf = raw_hook.take(header.get("stamp"))
            self._hook_lookup = "stamp" if buf is not None else "miss"
            if buf is None:
                buf = raw_hook.latest()
                self._hook_lookup = "latest" if buf is not None else "none"
            if buf is not None:
                self._hook_bytes = len(buf)
                parsed = parse_buffer(buf)
                if parsed is not None:
                    header = parsed["header"].get("data") or header
                    payload = parsed["payload"]
                    self._note_source("raw_hook")
                else:
                    self._note_source("raw_hook_unparsed")
                    self._hook_parsed = False
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"raw hook: {type(exc).__name__}: {exc}"

        # Fallbacks, in case the hook is not installed or missed this frame.
        if payload is None and isinstance(inner, dict) and isinstance(
                inner.get("data"), (bytes, bytearray)):
            parsed = parse_buffer(bytes(inner["data"]))
            if parsed is not None:
                header = parsed["header"].get("data") or header
                payload = parsed["payload"]
                self._note_source("buffer_from_nested_bytes")

        if payload is None and isinstance(inner, (bytes, bytearray)):
            blob = bytes(inner)
            parsed = parse_buffer(blob)
            if parsed is not None:
                header = parsed["header"].get("data") or header
                payload = parsed["payload"]
                self._note_source("buffer_direct")
            else:
                payload = blob
                self._note_source("bare_blob")

        resolution = float(header.get("resolution") or 0.05)
        origin = list(header.get("origin") or [0.0, 0.0, 0.0])
        src_size = header.get("src_size")

        # -- already-decoded metre array?
        if payload is None and isinstance(inner, dict):
            for key in ("points", "positions"):
                cand = inner.get(key)
                arr = _as_n3(cand)
                if arr is not None and _looks_like_metres(arr):
                    self._note_source(f"predecoded_{key}")
                    return self._ok(arr, origin, resolution, received_at,
                                    f"predecoded_{key}")

        if payload is None:
            self._fail(f"no usable payload; keys={sorted(header.keys())[:8]}, "
                       f"inner={type(inner).__name__}")
            return None

        raw = decompress(payload, src_size)
        if raw is None:
            self._fail(f"lz4 failed on {len(payload)} bytes (src_size={src_size})")
            return None

        try:
            points = bits_to_points(raw, origin, resolution)
        except Exception as exc:  # noqa: BLE001
            self._fail(f"bitfield expansion: {type(exc).__name__}: {exc}")
            return None

        if points.size == 0:
            self._fail("bitfield expanded to zero points")
            return None

        return self._ok(points, origin, resolution, received_at, "bitfield")

    # -- helpers ----------------------------------------------------------

    def _note_source(self, name: str) -> None:
        self.source_counts[name] = self.source_counts.get(name, 0) + 1

    def _ok(self, points: Any, origin: Any, resolution: float,
            received_at: float, source: str) -> PointCloud:
        cloud = PointCloud(points=points, origin=list(origin),
                           resolution=resolution, received_at=received_at,
                           source=source)
        self.frames += 1
        self.last_error = None
        self.last_points = cloud.count
        self.last_bounds = cloud.bounds()
        return cloud

    def _fail(self, why: str) -> None:
        self.failures += 1
        self.last_error = why

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "frames": self.frames,
            "failures": self.failures,
            "last_error": self.last_error,
            "sources": dict(self.source_counts),
            "last_points": self.last_points,
            "last_bounds": self.last_bounds,
        }
        # Hook visibility: if decoding fails, these say whether the raw buffer was
        # ever obtained, which distinguishes "hook not firing" from "buffer
        # unparsable" without another connect cycle.
        if getattr(self, "_hook_lookup", None):
            out["hook_lookup"] = self._hook_lookup
            out["hook_bytes"] = getattr(self, "_hook_bytes", None)
            out["hook_parsed"] = getattr(self, "_hook_parsed", None)
        try:
            from . import raw_hook
            out["raw_hook"] = raw_hook.stats()
        except Exception:  # noqa: BLE001
            pass
        return out
