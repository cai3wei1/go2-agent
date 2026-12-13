"""
spatial.py -- remember where things are, so searching does not restart every glance.

The failure this fixes, observed in a real session: the robot was asked to find a
brown door. It turned, asked the vision model, heard "the door is on the left",
turned, asked again, heard "on the right", and looped. Each answer was correct
*for that frame* -- the model was reporting a bearing relative to the current
camera view -- but the robot had no way to relate one answer to the next, so the
door appeared to keep moving.

Two conversions make the answers comparable, and both need only data the robot
already has:

  1. **Bearing is body-relative; odometry is world-relative.** A sighting at
     bearing b while facing yaw y is at world bearing y + b. Two sightings of the
     same object from different headings then agree, and sightings of different
     objects do not.

  2. **Distance plus bearing gives a world position.** With the robot's odometry
     position, a sighting becomes a point in the same frame the lidar and the
     robot's own position live in, so estimates can be averaged instead of
     replaced.

Nothing here invents precision. A monocular bearing estimate is coarse, so
observations are merged by proximity with a generous tolerance and the spread is
reported: "the door is around 210 degrees, sightings at 195-225" is actionable,
whereas a single confident-looking number would not be honest.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional

log = logging.getLogger("go2.agent.spatial")


def wrap_deg(angle: float) -> float:
    """Normalise to (-180, 180]."""
    return (angle + 180.0) % 360.0 - 180.0


def angle_diff(a: float, b: float) -> float:
    """Signed shortest rotation from b to a, in degrees."""
    return wrap_deg(a - b)


@dataclass
class Observation:
    """One sighting of a named object, with the robot state that produced it."""

    label: str
    bearing_deg: float            # relative to the robot: 0 ahead, + left
    robot_x: float
    robot_y: float
    robot_yaw_deg: float
    distance_m: Optional[float] = None
    confidence: float = 0.5
    at: float = field(default_factory=time.monotonic)
    note: str = ""

    @property
    def world_bearing_deg(self) -> float:
        """Compass-like bearing in the odometry frame."""
        return wrap_deg(self.robot_yaw_deg + self.bearing_deg)

    @property
    def world_xy(self) -> Optional[tuple[float, float]]:
        """Estimated position in the odometry frame, when a distance was given.

        Odometry frame convention: +x is 0 degrees, bearing increases
        counter-clockwise, so the usual rotation applies.
        """
        if self.distance_m is None:
            return None
        a = math.radians(self.world_bearing_deg)
        return (self.robot_x + self.distance_m * math.cos(a),
                self.robot_y + self.distance_m * math.sin(a))

    def to_dict(self) -> dict[str, Any]:
        out = {
            "label": self.label,
            "bearing_deg": round(self.bearing_deg, 1),
            "world_bearing_deg": round(self.world_bearing_deg, 1),
            "robot": [round(self.robot_x, 2), round(self.robot_y, 2),
                      round(self.robot_yaw_deg, 1)],
            "confidence": round(self.confidence, 2),
        }
        if self.distance_m is not None:
            out["distance_m"] = round(self.distance_m, 2)
        if self.note:
            out["note"] = self.note
        return out


@dataclass
class Estimate:
    """A merged view of every sighting of one label."""

    label: str
    count: int
    world_bearing_deg: float
    bearing_spread_deg: float
    distance_m: Optional[float]
    observations: list[Observation]

    def to_dict(self) -> dict[str, Any]:
        out = {
            "label": self.label,
            "sightings": self.count,
            "world_bearing_deg": round(self.world_bearing_deg, 1),
            "bearing_spread_deg": round(self.bearing_spread_deg, 1),
        }
        if self.distance_m is not None:
            out["distance_m"] = round(self.distance_m, 2)
        # A wide spread means the sightings disagree, which is worth surfacing
        # rather than hiding behind an average.
        if self.bearing_spread_deg > 60:
            out["warning"] = ("不同时刻看到的方位差别很大，可能不是同一个物体，"
                              "或方位估计不准")
        return out

    def describe(self) -> str:
        cd = f"，约 {self.distance_m:.1f} 米" if self.distance_m is not None else ""
        return (f"{self.label}：世界方位 {self.world_bearing_deg:.0f}°"
                f"（范围 ±{self.bearing_spread_deg:.0f}°，{self.count} 次观测）{cd}")


class SpatialMemory:
    """Accumulates sightings and answers "which way is X".

    Kept deliberately small: a bounded list, proximity merging, and the spread of
    the merged bearings reported alongside the mean.
    """

    def __init__(self, max_observations: int = 200,
                 merge_deg: float = 35.0, ttl_s: float = 600.0) -> None:
        self.observations: list[Observation] = []
        self.max_observations = max_observations
        self.merge_deg = merge_deg
        self.ttl_s = ttl_s

    # -- recording --------------------------------------------------------

    def add(self, label: str, bearing_deg: float, pose: dict[str, Any],
            distance_m: Optional[float] = None, confidence: float = 0.5,
            note: str = "") -> Observation:
        """Record one sighting. `pose` needs x, y and yaw_deg."""
        obs = Observation(
            label=label.strip().lower(),
            bearing_deg=wrap_deg(bearing_deg),
            robot_x=float(pose.get("x") or 0.0),
            robot_y=float(pose.get("y") or 0.0),
            robot_yaw_deg=float(pose.get("yaw_deg") or 0.0),
            distance_m=distance_m,
            confidence=confidence,
            note=note,
        )
        self.observations.append(obs)
        self._trim()
        log.info("sighting: %s bearing %.0f deg -> world %.0f deg (%d total)",
                 obs.label, obs.bearing_deg, obs.world_bearing_deg,
                 len(self.observations))
        return obs

    def _trim(self) -> None:
        cutoff = time.monotonic() - self.ttl_s
        self.observations = [o for o in self.observations if o.at >= cutoff]
        if len(self.observations) > self.max_observations:
            self.observations = self.observations[-self.max_observations:]

    # -- querying ---------------------------------------------------------

    def labels(self) -> list[str]:
        self._trim()
        return sorted({o.label for o in self.observations})

    def estimate(self, label: str) -> Optional[Estimate]:
        """Merge every sighting of `label` into one bearing estimate."""
        self._trim()
        key = label.strip().lower()
        items = [o for o in self.observations if o.label == key]
        if not items:
            return None

        # Circular mean: bearings wrap, so averaging 350 and 10 must give 0.
        sx = sum(math.cos(math.radians(o.world_bearing_deg)) for o in items)
        sy = sum(math.sin(math.radians(o.world_bearing_deg)) for o in items)
        mean = math.degrees(math.atan2(sy, sx))

        # Spread as the largest deviation from the mean.
        spread = max(abs(angle_diff(o.world_bearing_deg, mean)) for o in items)

        dists = [o.distance_m for o in items if o.distance_m is not None]
        return Estimate(
            label=key,
            count=len(items),
            world_bearing_deg=wrap_deg(mean),
            bearing_spread_deg=spread,
            distance_m=(sum(dists) / len(dists)) if dists else None,
            observations=items,
        )

    def best(self) -> Optional[Estimate]:
        """The most-supported estimate, for "what have you seen"."""
        self._trim()
        labels = self.labels()
        if not labels:
            return None
        return max((self.estimate(l) for l in labels), key=lambda e: e.count)

    def turn_to(self, label: str, current_yaw_deg: float) -> Optional[dict[str, Any]]:
        """How far to turn to face `label`, given the current heading.

        Returns a signed number of degrees (positive = turn left) plus the
        evidence behind it, or None when nothing has been seen.
        """
        est = self.estimate(label)
        if est is None:
            return None
        delta = wrap_deg(est.world_bearing_deg - current_yaw_deg)
        return {
            "label": est.label,
            "turn_deg": round(delta, 1),
            "world_bearing_deg": round(est.world_bearing_deg, 1),
            "bearing_spread_deg": round(est.bearing_spread_deg, 1),
            "sightings": est.count,
            "distance_m": (round(est.distance_m, 2)
                           if est.distance_m is not None else None),
            "advice": ("方位估计不一致，转过去后建议再确认一次"
                       if est.bearing_spread_deg > 60 else ""),
        }

    def summary(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in
                (self.estimate(l) for l in self.labels()) if e is not None]

    # -- serialisation ----------------------------------------------------
    #
    # Wall-clock, not monotonic, on disk. See memory_serialisation.py: monotonic
    # time has no meaning across processes, so it cannot be compared after a
    # restart.

    SCHEMA = 1

    def to_dict(self) -> dict[str, Any]:
        """Everything needed to rebuild this memory in another process."""
        now_wall = time.time()
        now_mono = time.monotonic()
        # Each observation's age is what matters, expressed as seconds ago. Age
        # is clock-independent, so it survives the round trip without assuming
        # either clock is comparable between runs.
        return {
            "schema": self.SCHEMA,
            "saved_at_wall": now_wall,
            "saved_at_iso": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now_wall)),
            "settings": {
                "max_observations": self.max_observations,
                "merge_deg": self.merge_deg,
                "ttl_s": self.ttl_s,
            },
            "observations": [
                {
                    "label": o.label,
                    "bearing_deg": round(o.bearing_deg, 2),
                    "robot_x": round(o.robot_x, 4),
                    "robot_y": round(o.robot_y, 4),
                    "robot_yaw_deg": round(o.robot_yaw_deg, 2),
                    "distance_m": o.distance_m,
                    "confidence": round(o.confidence, 3),
                    "age_s": round(max(0.0, now_mono - o.at), 2),
                    "note": o.note,
                }
                for o in self.observations
            ],
        }

    def load_dict(self, data: dict[str, Any], *, ttl_scale: float = 1.0) -> int:
        """Replace this memory's contents from `to_dict` output.

        `age_s` is turned back into a monotonic timestamp in THIS process. Any
        observation older than `ttl_s` is dropped on load rather than being
        resurrected and then trimmed on the next query -- otherwise a file from a
        week ago would briefly report landmarks that no longer exist.

        Returns the number of observations kept.
        """
        if not isinstance(data, dict):
            return 0
        settings = data.get("settings") or {}
        self.merge_deg = float(settings.get("merge_deg", self.merge_deg))
        self.max_observations = int(settings.get("max_observations",
                                                 self.max_observations))
        # `ttl_scale` lets a caller extend the window (e.g. "this home map should
        # not expire overnight"). 1.0 keeps the in-process behaviour.
        self.ttl_s = float(settings.get("ttl_s", self.ttl_s)) * ttl_scale

        now_mono = time.monotonic()
        loaded: list[Observation] = []
        for row in (data.get("observations") or []):
            if not isinstance(row, dict):
                continue
            age = float(row.get("age_s") or 0.0)
            if age > self.ttl_s:
                continue
            dist = row.get("distance_m")
            loaded.append(Observation(
                label=str(row.get("label", "")).strip().lower(),
                bearing_deg=wrap_deg(float(row.get("bearing_deg") or 0.0)),
                robot_x=float(row.get("robot_x") or 0.0),
                robot_y=float(row.get("robot_y") or 0.0),
                robot_yaw_deg=float(row.get("robot_yaw_deg") or 0.0),
                distance_m=float(dist) if isinstance(dist, (int, float)) else None,
                confidence=float(row.get("confidence") or 0.5),
                # Re-anchored onto this process's monotonic clock.
                at=now_mono - age,
                note=str(row.get("note") or ""),
            ))
        self.observations = loaded
        return len(loaded)

    def clear(self) -> None:
        self.observations.clear()
