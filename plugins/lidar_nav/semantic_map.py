"""semantic_map.py -- stage 3: multi-frame semantic object map.

Boundary (D4 and the stage-3 brief): this module ONLY consumes the detections produced
by `perception.py` (`perception.Detection`).  It never sees a point cloud, never tilts,
never filters -- all geometry arrives already fitted and classified.  That keeps the two
stages independently testable and means a change in the point-cloud pipeline cannot
silently change map semantics.

What it does:

  * **Association** -- one detection per update is matched to an existing object with
    explicit gates (centre distance, size similarity, heading, class); the gates are
    documented in `MapConfig` with the measured reasons (see `METRICS.md` stage 3).
  * **Fusion** -- matched observations are averaged with a decaying EMA so an object
    seen many times converges; `seen_count`, `miss_count`, `first_seen`, `last_seen`
    track evidence.
  * **Confirmation / decay** -- a new entry is `tentative` until seen `confirm_hits`
    times; objects missing for `stale_miss_updates` updates / `stale_after_s` seconds
    become `stale`; after `forget_miss_updates` / `forget_after_s` they are removed.  A
    moved object therefore disappears from the map after a bounded number of updates.
  * **Queries** -- query_all / query_near / query_by_kind / query_at, plus a spatial
    hash so nearby lookups do not scan every entry.
  * **Persistence** -- in-memory objects plus an optional versioned JSON file (D4: no
    database).

This module is pure Python/numpy (numpy only for the spatial-hash bbox helper); no HTTP,
no project imports beyond `perception`'s dataclasses.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from perception import Detection, TARGET_CLASSES

MAP_SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

@dataclass
class MapConfig:
    """Association / lifecycle rules.  Every number has a measured or geometric reason.

    Centres: a detection centre shifts between observations because a different face
    is visible (stage-2 measured centre errors up to 0.57 m on a fragmented table), so
    the gate scales with object size: max(0.30 m, 0.5 * smaller observed length), capped
    at 0.80 m.  0.30 m is below the closest truth-object separation in the default room
    (chair-2 to table centre distance 0.90 m; footprints gap 0.065 m), so two different
    objects cannot both fall inside one gate unless their centres really are close.

    Heading: only checked when BOTH footprints are elongated (aspect >= 1.2); near-square
    objects have a +/-45 deg ambiguity (stage-2 measured 44 deg "errors" that are really
    ambiguity), so comparing their yaw would reject correct matches.

    Size: accept when each dimension either differs by <= `size_abs_slack_m` or its ratio
    stays inside [size_ratio_min, size_ratio_max].  The slack absorbs partial views
    (stage-2 W error median 0.12 m on the clean map); the ratio bound rejects splits.
    """

    # association
    center_gate_min_m: float = 0.30
    center_gate_max_m: float = 0.80
    center_gate_size_frac: float = 0.50
    size_ratio_min: float = 0.70
    size_ratio_max: float = 1.40
    size_abs_slack_m: float = 0.15
    height_abs_slack_m: float = 0.20
    yaw_gate_deg: float = 15.0
    yaw_elongated_aspect: float = 1.20
    require_same_class_or_other: bool = True
    min_confidence: float = 0.0

    # fusion
    # alpha = max(min, 0.5 / seen_count).  The floor is deliberately not tiny: in this
    # system observations get *better* over time (the accumulated map grows), so the
    # newest frame should carry real weight; a 0.15 floor let early partial views keep
    # biasing the fused box (measured: map W error 0.148 vs single-pass 0.124 m).
    ema_alpha_seen: float = 0.50
    ema_alpha_min: float = 0.35
    confirm_hits: int = 2             # consecutive matched updates before "confirmed"

    # lifecycle
    stale_miss_updates: int = 4
    forget_miss_updates: int = 10
    stale_after_s: float = 120.0
    forget_after_s: float = 300.0

    # post-fusion consolidation: fragments of one object seen as separate entries get
    # merged.  Gate: centre <= min(0.70 m, 0.60 * larger length), height within 25%,
    # at least one footprint dimension compatible, class compatible.  Adjacent distinct
    # objects in the default room are >=0.90 m apart at the centre (chair-2/table), so
    # 0.70 m cannot merge them.
    consolidate: bool = True
    merge_center_max_m: float = 0.70
    merge_center_size_frac: float = 0.60
    merge_height_rel: float = 0.25
    merge_dim_ratio_range: tuple[float, float] = (0.55, 1.80)
    # thin-slab stitching (partially observed tables); measured justification above
    merge_thin_width_m: float = 0.22
    merge_thin_yaw_deg: float = 20.0
    merge_thin_height_m: float = 0.15
    merge_thin_gate_frac: float = 1.60

    # spatial index / free-space query
    spatial_cell_m: float = 0.50
    free_area_margin_m: float = 1.00   # bbox of confirmed objects expanded by this
    occupied_pad_m: float = 0.05       # query_at: footprint inflation


# ---------------------------------------------------------------------------
# map object
# ---------------------------------------------------------------------------

@dataclass
class MapObject:
    id: str
    kind: str
    subkind: Optional[str]
    center: tuple[float, float, float]      # x, y, z-centre (map frame)
    size: tuple[float, float, float]        # L >= W, H
    yaw_rad: float
    confidence: float
    seen_count: int
    miss_count: int
    first_seen: float
    last_seen: float
    n_points: int
    status: str                             # tentative | confirmed | stale
    last_pose: Optional[tuple[float, float, float]] = None
    reasons: list[str] = field(default_factory=list)
    # class votes across observations (confidence-weighted).  A single frame's class can
    # be wrong for a partially observed object (stage-2 measured), so the map keeps the
    # votes and reports the majority class instead of trusting the first frame.
    kind_votes: dict[str, float] = field(default_factory=dict)

    @property
    def yaw_deg(self) -> float:
        return math.degrees(self.yaw_rad)

    @property
    def aspect(self) -> float:
        return max(self.size[0], self.size[1]) / max(1e-6, min(self.size[0],
                                                                self.size[1]))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["center"] = [round(float(v), 3) for v in self.center]
        d["size"] = [round(float(v), 3) for v in self.size]
        d["yaw_deg"] = round(self.yaw_deg, 2)
        d["confidence"] = round(self.confidence, 3)
        d["last_pose"] = (None if self.last_pose is None
                          else [round(float(v), 3) for v in self.last_pose])
        d["kind_votes"] = {k: round(float(v), 3)
                           for k, v in self.kind_votes.items()}
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "MapObject":
        yaw = d.get("yaw_rad")
        if yaw is None:
            yaw = math.radians(float(d.get("yaw_deg", 0.0)))
        return MapObject(
            id=str(d["id"]), kind=str(d.get("kind", "other")),
            subkind=d.get("subkind"),
            center=tuple(float(v) for v in d.get("center", (0.0, 0.0, 0.0))),
            size=tuple(float(v) for v in d.get("size", (0.0, 0.0, 0.0))),
            yaw_rad=float(yaw), confidence=float(d.get("confidence", 0.0)),
            seen_count=int(d.get("seen_count", 1)),
            miss_count=int(d.get("miss_count", 0)),
            first_seen=float(d.get("first_seen", 0.0)),
            last_seen=float(d.get("last_seen", 0.0)),
            n_points=int(d.get("n_points", 0)),
            status=str(d.get("status", "tentative")),
            last_pose=(None if d.get("last_pose") is None
                       else tuple(float(v) for v in d["last_pose"])),
            reasons=list(d.get("reasons", [])),
            kind_votes={str(k): float(v) for k, v in
                        (d.get("kind_votes") or {}).items()})


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _wrap90(rad: float) -> float:
    """Wrap an angle into (-45 deg, +45 deg] -- boxes are symmetric under 90 deg."""
    d = math.degrees(rad) % 90.0
    if d > 45.0:
        d -= 90.0
    return math.radians(d)


def _wrap180(rad: float) -> float:
    d = math.degrees(rad) % 360.0
    if d > 180.0:
        d -= 360.0
    return math.radians(d)


def _point_in_obb(px: float, py: float, obj: MapObject, pad: float = 0.0) -> bool:
    c, s = math.cos(-obj.yaw_rad), math.sin(-obj.yaw_rad)
    dx, dy = px - obj.center[0], py - obj.center[1]
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    return (abs(lx) <= obj.size[0] / 2.0 + pad and
            abs(ly) <= obj.size[1] / 2.0 + pad)


# ---------------------------------------------------------------------------
# the map
# ---------------------------------------------------------------------------

class SemanticMap:
    """Multi-frame semantic object map with association, fusion and lifecycle."""

    def __init__(self, config: Optional[MapConfig] = None,
                 frame: str = "odom") -> None:
        self.cfg = config or MapConfig()
        self.frame = frame
        self.objects: dict[str, MapObject] = {}
        self.walls: list[dict[str, float]] = []
        self.created_at = time.time()
        self.updated_at = self.created_at
        self._next_id = 1
        self._grid: dict[tuple[int, int], set[str]] = {}
        self._known_bbox: Optional[tuple[float, float, float, float]] = None

    # -- spatial hash ----------------------------------------------------
    def _cell_of(self, xy: tuple[float, float]) -> tuple[int, int]:
        c = self.cfg.spatial_cell_m
        return (int(math.floor(xy[0] / c)), int(math.floor(xy[1] / c)))

    def _grid_add(self, obj: MapObject) -> None:
        self._grid.setdefault(self._cell_of(obj.center[:2]), set()).add(obj.id)

    def _grid_remove(self, obj: MapObject) -> None:
        cell = self._cell_of(obj.center[:2])
        ids = self._grid.get(cell)
        if ids is not None:
            ids.discard(obj.id)
            if not ids:
                self._grid.pop(cell, None)

    def _candidate_ids(self, xy: tuple[float, float], radius: float) -> set[str]:
        c = self.cfg.spatial_cell_m
        r = int(math.ceil(radius / c))
        cx, cy = self._cell_of(xy)
        out: set[str] = set()
        for gx in range(cx - r, cx + r + 1):
            for gy in range(cy - r, cy + r + 1):
                out |= self._grid.get((gx, gy), set())
        return out

    # -- association -----------------------------------------------------
    def _center_gate(self, a_size: tuple[float, float, float],
                     b_size: tuple[float, float, float]) -> float:
        smaller = min(min(a_size[0], a_size[1]), min(b_size[0], b_size[1]))
        return min(self.cfg.center_gate_max_m,
                   max(self.cfg.center_gate_min_m,
                       self.cfg.center_gate_size_frac * smaller))

    def _size_ok(self, a: tuple[float, float, float],
                 b: tuple[float, float, float]) -> tuple[bool, float]:
        """(ok, penalty).  penalty grows with the worst per-dimension mismatch."""
        penalty = 0.0
        ok = True
        for i, (x, y) in enumerate(zip(a, b)):
            diff = abs(x - y)
            slack = (self.cfg.height_abs_slack_m if i == 2
                     else self.cfg.size_abs_slack_m)
            if diff <= slack:
                continue
            r = max(x, 1e-6) / max(y, 1e-6)
            if self.cfg.size_ratio_min <= r <= self.cfg.size_ratio_max:
                continue
            ok = False
            penalty += min(1.0, diff / max(0.2, max(x, y)))
        return ok, penalty

    def _match_score(self, obj: MapObject, det: Detection
                     ) -> Optional[float]:
        cxy = det.box.center
        d = math.hypot(obj.center[0] - cxy[0], obj.center[1] - cxy[1])
        gate = self._center_gate(obj.size, det.box.size)
        if d > gate:
            return None
        if self.cfg.require_same_class_or_other:
            if obj.kind != det.kind and "other" not in (obj.kind, det.kind):
                return None
        ok, size_pen = self._size_ok(obj.size, det.box.size)
        if not ok:
            return None
        yaw_pen = 0.0
        if (obj.aspect >= self.cfg.yaw_elongated_aspect and
                det.box.size[0] / max(1e-6, det.box.size[1])
                >= self.cfg.yaw_elongated_aspect):
            dyaw = abs(math.degrees(_wrap90(det.box.yaw_rad - obj.yaw_rad)))
            if dyaw > self.cfg.yaw_gate_deg:
                return None
            yaw_pen = dyaw / self.cfg.yaw_gate_deg
        return d / gate + 0.5 * size_pen + 0.25 * yaw_pen

    # -- fusion ----------------------------------------------------------
    @staticmethod
    def _ema(old: float, new: float, alpha: float) -> float:
        return (1.0 - alpha) * old + alpha * new

    def _fuse(self, obj: MapObject, det: Detection, now: float,
              pose: Optional[tuple[float, float, float]]) -> None:
        alpha = max(self.cfg.ema_alpha_min,
                    self.cfg.ema_alpha_seen / max(1.0, float(obj.seen_count)))
        cxy = det.box.center
        old_c = obj.center
        self._grid_remove(obj)
        obj.center = (self._ema(old_c[0], cxy[0], alpha),
                      self._ema(old_c[1], cxy[1], alpha),
                      self._ema(old_c[2], cxy[2], alpha))
        obj.size = tuple(self._ema(obj.size[i], det.box.size[i], alpha)
                         for i in range(3))  # type: ignore[assignment]
        # heading: boxes are symmetric under 90 deg, average on that circle
        obj.yaw_rad = _wrap90(obj.yaw_rad + alpha * _wrap90(det.box.yaw_rad
                                                           - obj.yaw_rad))
        obj.confidence = 0.7 * obj.confidence + 0.3 * det.confidence
        obj.seen_count += 1
        obj.miss_count = 0
        obj.last_seen = now
        obj.n_points = det.n_points
        obj.last_pose = pose
        obj.reasons = list(det.reasons)
        obj.kind_votes[det.kind] = obj.kind_votes.get(det.kind, 0.0) + det.confidence
        best_kind = max(obj.kind_votes.items(), key=lambda kv: (kv[1], kv[0]))[0]
        if best_kind != obj.kind:
            obj.kind = best_kind
            obj.subkind = det.subkind if best_kind == "other" else None
        elif det.subkind and obj.subkind is None:
            obj.subkind = det.subkind
        obj.status = ("confirmed" if obj.seen_count >= self.cfg.confirm_hits
                      else "tentative")
        self._grid_add(obj)

    def _new_object(self, det: Detection, now: float,
                    pose: Optional[tuple[float, float, float]]) -> MapObject:
        obj = MapObject(
            id=f"obj-{self._next_id:04d}", kind=det.kind, subkind=det.subkind,
            center=tuple(float(v) for v in det.box.center),  # type: ignore[arg-type]
            size=tuple(float(v) for v in det.box.size),      # type: ignore[arg-type]
            yaw_rad=_wrap90(det.box.yaw_rad), confidence=float(det.confidence),
            seen_count=1, miss_count=0, first_seen=now, last_seen=now,
            n_points=int(det.n_points),
            status="confirmed" if self.cfg.confirm_hits <= 1 else "tentative",
            last_pose=pose, reasons=list(det.reasons),
            kind_votes={det.kind: float(det.confidence)})
        self._next_id += 1
        self.objects[obj.id] = obj
        self._grid_add(obj)
        return obj

    def _merge_compatible(self, a: MapObject, b: MapObject) -> bool:
        if not (a.kind == b.kind or "other" in (a.kind, b.kind)):
            return False
        d = math.hypot(a.center[0] - b.center[0], a.center[1] - b.center[1])
        # Thin-slab stitching: a table whose top is barely sampled appears as two
        # opposite edge strips (stage-2 measured W=0.14/0.18 m, centres 1.13 m apart,
        # same heading/height).  These are one object; the normal centre gate is far
        # too small to join them, so allow a wider gate only for thin, aligned,
        # same-height slabs.
        thin = a.size[1] < self.cfg.merge_thin_width_m and b.size[1] < self.cfg.merge_thin_width_m
        if thin:
            dyaw = abs(math.degrees(_wrap90(a.yaw_rad - b.yaw_rad)))
            dh = abs(a.size[2] - b.size[2])
            gate_thin = self.cfg.merge_thin_gate_frac * max(a.size[0], b.size[0])
            if (dyaw <= self.cfg.merge_thin_yaw_deg and
                    dh <= self.cfg.merge_thin_height_m and d <= gate_thin):
                return True
        gate = min(self.cfg.merge_center_max_m,
                   self.cfg.merge_center_size_frac * max(a.size[0], b.size[0]))
        if d > gate:
            return False
        hmin, hmax = min(a.size[2], b.size[2]), max(a.size[2], b.size[2])
        if hmax - hmin > max(self.cfg.merge_height_rel * hmax, 0.15):
            return False
        lo, hi = self.cfg.merge_dim_ratio_range
        dim_ok = False
        for i in (0, 1):
            r = max(a.size[i], 1e-6) / max(b.size[i], 1e-6)
            if lo <= r <= hi:
                dim_ok = True
                break
        return dim_ok

    def consolidate(self) -> list[str]:
        """Merge duplicate entries that are really the same object.

        A partially observed object can be confirmed as two entries before enough of it
        is seen (measured: a table entered as two opposite-edge slabs).  Greedy merging
        keeps the entry with more sightings as the base and folds the other in,
        weighted by seen_count, then keeps the confidence-weighted majority class.
        """
        merged_away: list[str] = []
        objs = sorted(self.objects.values(),
                      key=lambda o: (-o.seen_count, o.id))
        for i in range(len(objs)):
            a = objs[i]
            if a.id not in self.objects:
                continue
            for j in range(i + 1, len(objs)):
                b = objs[j]
                if b.id not in self.objects or not self._merge_compatible(a, b):
                    continue
                self._grid_remove(a)
                self._grid_remove(b)
                wa = max(1.0, float(a.seen_count))
                wb = max(1.0, float(b.seen_count))
                w = wa + wb
                a.center = tuple((a.center[k] * wa + b.center[k] * wb) / w
                                 for k in range(3))  # type: ignore[assignment]
                a.size = tuple((a.size[k] * wa + b.size[k] * wb) / w
                               for k in range(3))  # type: ignore[assignment]
                a.yaw_rad = _wrap90(a.yaw_rad + (wb / w) *
                                    _wrap90(b.yaw_rad - a.yaw_rad))
                a.seen_count = int(a.seen_count + b.seen_count)
                a.first_seen = min(a.first_seen, b.first_seen)
                a.last_seen = max(a.last_seen, b.last_seen)
                a.n_points = max(a.n_points, b.n_points)
                a.confidence = max(a.confidence, b.confidence)
                for k, v in b.kind_votes.items():
                    a.kind_votes[k] = a.kind_votes.get(k, 0.0) + v
                a.kind = max(a.kind_votes.items(),
                             key=lambda kv: (kv[1], kv[0]))[0]
                if a.kind != "other":
                    a.subkind = None
                a.status = ("confirmed" if a.seen_count >= self.cfg.confirm_hits
                            else a.status)
                self._grid_add(a)
                del self.objects[b.id]
                merged_away.append(b.id)
        return merged_away


    def _refresh_known_bbox(self) -> None:
        pts = [o.center[:2] for o in self.objects.values()
               if o.status in ("confirmed", "tentative")]
        for w in self.walls:
            pts.append((w["a"][0], w["a"][1]))
            pts.append((w["b"][0], w["b"][1]))
        if not pts:
            self._known_bbox = None
            return
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        m = self.cfg.free_area_margin_m
        self._known_bbox = (min(xs) - m, max(xs) + m, min(ys) - m, max(ys) + m)

    def _lifecycle(self, now: float) -> tuple[list[str], list[str]]:
        """Update miss counters; return (became_stale, removed) ids."""
        stale_ids: list[str] = []
        removed: list[str] = []
        for oid in list(self.objects):
            o = self.objects[oid]
            age = now - o.last_seen
            if o.miss_count >= self.cfg.forget_miss_updates or age > self.cfg.forget_after_s:
                self._grid_remove(o)
                del self.objects[oid]
                removed.append(oid)
            elif (o.miss_count >= self.cfg.stale_miss_updates
                  or age > self.cfg.stale_after_s):
                if o.status != "stale":
                    o.status = "stale"
                    stale_ids.append(oid)
        return stale_ids, removed

    # -- public: update --------------------------------------------------
    def update(self, detections: list[Detection],
               pose: Optional[tuple[float, float, float]] = None,
               now: Optional[float] = None,
               wall_lines: Optional[list[Any]] = None) -> dict[str, Any]:
        """Fuse one perception frame into the map.

        `detections` is exactly `perception.perceive_world()`'s first return value; the
        optional `wall_lines` are its diagnostics' wall lines (used only to bound the
        known area for `query_at`).  `pose` is the odometry pose at observation time.
        `now` is injectable so tests can drive the lifecycle clock deterministically.
        """
        now = time.time() if now is None else float(now)
        if wall_lines:
            self.walls = [{"a": [float(l.a[0]), float(l.a[1])],
                           "b": [float(l.b[0]), float(l.b[1])],
                           "angle_deg": float(l.angle_deg),
                           "length_m": float(l.length_m)}
                          for l in wall_lines if l.length_m >= 0.8]

        dets = [d for d in detections if d.confidence >= self.cfg.min_confidence]
        pairs: list[tuple[float, int, str]] = []
        for di, det in enumerate(dets):
            gate = max(self.cfg.center_gate_min_m,
                       self.cfg.center_gate_max_m)
            for oid in self._candidate_ids(det.box.center[:2], gate):
                obj = self.objects.get(oid)
                if obj is None:
                    continue
                score = self._match_score(obj, det)
                if score is not None:
                    pairs.append((score, di, oid))
        pairs.sort(key=lambda p: (p[0], p[1], p[2]))
        used_det: set[int] = set()
        used_obj: set[str] = set()
        matches: list[tuple[int, str]] = []
        for score, di, oid in pairs:
            if di in used_det or oid in used_obj:
                continue
            used_det.add(di)
            used_obj.add(oid)
            matches.append((di, oid))

        updated: list[str] = []
        for di, oid in matches:
            self._fuse(self.objects[oid], dets[di], now, pose)
            updated.append(oid)

        new_ids: list[str] = []
        for di, det in enumerate(dets):
            if di in used_det:
                continue
            obj = self._new_object(det, now, pose)
            new_ids.append(obj.id)

        new_set = set(new_ids)
        for o in self.objects.values():
            if o.id not in updated and o.id not in new_set:
                o.miss_count += 1
        stale_ids, removed = self._lifecycle(now)
        if self.cfg.consolidate:
            removed = removed + self.consolidate()
        self.updated_at = now
        self._refresh_known_bbox()
        return {
            "now": now,
            "n_detections": len(dets),
            "n_matched": len(matches),
            "new_ids": new_ids,
            "updated_ids": updated,
            "became_stale": stale_ids,
            "removed_ids": removed,
            "entries_total": len(self.objects),
            "entries_confirmed": sum(1 for o in self.objects.values()
                                     if o.status == "confirmed"),
            "entries_tentative": sum(1 for o in self.objects.values()
                                     if o.status == "tentative"),
            "entries_stale": sum(1 for o in self.objects.values()
                                 if o.status == "stale"),
        }

    # -- public: queries -------------------------------------------------
    def _visible(self, include_tentative: bool, include_stale: bool
                 ) -> list[MapObject]:
        out = []
        for o in self.objects.values():
            if o.status == "stale" and not include_stale:
                continue
            if o.status == "tentative" and not include_tentative:
                continue
            out.append(o)
        return out

    def query_all(self, include_tentative: bool = True,
                  include_stale: bool = False) -> list[MapObject]:
        """Every tracked object (kind, centre, size, yaw, confidence, seen_count)."""
        return sorted(self._visible(include_tentative, include_stale),
                      key=lambda o: o.id)

    def query_near(self, x: float, y: float, radius: float,
                   kind: Optional[str] = None,
                   include_tentative: bool = True,
                   include_stale: bool = False) -> list[MapObject]:
        """Objects whose centre is within `radius` of (x, y), nearest first."""
        if radius < 0:
            return []
        ids = self._candidate_ids((x, y), radius)
        out = []
        for oid in ids:
            o = self.objects.get(oid)
            if o is None:
                continue
            if o.status == "stale" and not include_stale:
                continue
            if o.status == "tentative" and not include_tentative:
                continue
            if kind is not None and o.kind != kind:
                continue
            d = math.hypot(o.center[0] - x, o.center[1] - y)
            if d <= radius:
                out.append((d, o))
        out.sort(key=lambda p: (p[0], p[1].id))
        return [o for _, o in out]

    def query_by_kind(self, kind: str, include_tentative: bool = True,
                      include_stale: bool = False) -> list[MapObject]:
        """All objects of the task class `kind` (cube | chair | table | other)."""
        return sorted([o for o in self._visible(include_tentative, include_stale)
                       if o.kind == kind], key=lambda o: o.id)

    def query_at(self, x: float, y: float) -> dict[str, Any]:
        """What is at this point: occupied / free / unknown.

        `occupied`  = inside a tracked object's OBB (padded by `occupied_pad_m`).
        `free`      = inside the known area (walls bbox or object bbox + margin) but
                      not occupied.
        `unknown`   = no evidence: outside the mapped area.  Unknown is NOT free --
                      same convention as the stage-1 safety layer.
        """
        best = None
        for o in self.objects.values():
            if _point_in_obb(x, y, o, self.cfg.occupied_pad_m):
                d = math.hypot(o.center[0] - x, o.center[1] - y)
                if best is None or d < best[0]:
                    best = (d, o)
        if best is not None:
            o = best[1]
            return {"state": "occupied", "id": o.id, "kind": o.kind,
                    "subkind": o.subkind, "status": o.status,
                    "distance_to_center_m": round(best[0], 3)}
        bbox = self._known_bbox
        if bbox is not None and bbox[0] <= x <= bbox[1] and bbox[2] <= y <= bbox[3]:
            near = self.query_near(x, y, 5.0)
            nearest = None
            if near:
                o = near[0]
                nearest = {"id": o.id, "kind": o.kind,
                           "distance_m": round(math.hypot(o.center[0] - x,
                                                          o.center[1] - y), 3)}
            return {"state": "free", "nearest": nearest}
        return {"state": "unknown"}

    def nearest(self, x: float, y: float, kind: Optional[str] = None,
                max_distance: float = float("inf")) -> Optional[MapObject]:
        got = self.query_near(x, y, max_distance, kind=kind)
        return got[0] if got else None

    def summary(self) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        by_status: dict[str, int] = {}
        for o in self.objects.values():
            by_kind[o.kind] = by_kind.get(o.kind, 0) + 1
            by_status[o.status] = by_status.get(o.status, 0) + 1
        return {
            "frame": self.frame,
            "entries": len(self.objects),
            "by_kind": by_kind,
            "by_status": by_status,
            "known_bbox": ([round(v, 2) for v in self._known_bbox]
                           if self._known_bbox else None),
            "walls": len(self.walls),
            "updated_at": round(self.updated_at, 3),
        }

    # -- persistence -----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": MAP_SCHEMA_VERSION,
            "frame": self.frame,
            "units": "metres, radians (yaw also as yaw_deg for readability)",
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "config": asdict(self.cfg),
            "known_bbox": (list(self._known_bbox) if self._known_bbox else None),
            "walls": self.walls,
            "objects": [o.to_dict() for o in self.query_all(include_tentative=True,
                                                            include_stale=True)],
            "next_id": self._next_id,
        }

    def save(self, path: str | Path) -> Path:
        """Atomic JSON write (tmp + os.replace); versioned schema."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, p)
        return p

    @classmethod
    def load(cls, path: str | Path, config: Optional[MapConfig] = None
             ) -> "SemanticMap":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        schema = int(data.get("schema", 0))
        if schema > MAP_SCHEMA_VERSION:
            raise ValueError(
                f"semantic map schema {schema} is newer than supported "
                f"{MAP_SCHEMA_VERSION}; refusing to read unknown state")
        m = cls(config=config or MapConfig(),
                frame=str(data.get("frame", "odom")))
        m.created_at = float(data.get("created_at", time.time()))
        m.updated_at = float(data.get("updated_at", m.created_at))
        m.walls = list(data.get("walls", []))
        m._next_id = int(data.get("next_id", 1))
        for od in data.get("objects", []):
            o = MapObject.from_dict(od)
            m.objects[o.id] = o
            m._grid_add(o)
            # keep id counter ahead of loaded ids
            if o.id.startswith("obj-"):
                try:
                    m._next_id = max(m._next_id, int(o.id.split("-")[1]) + 1)
                except (IndexError, ValueError):
                    pass
        m._refresh_known_bbox()
        return m
