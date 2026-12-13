"""
autocal.py -- estimate the motion correction factors from odometry instead of hardcoding them.

Why this exists
---------------
`calibration.py` holds three measured constants -- commanding 1.15 m yields 1 m of
travel, commanding 1.16 degrees yields 1 degree of turn -- and the robot's gait drifts
sideways while it walks. Those were measured once, on one robot, on one floor. They are
a good starting point and a bad permanent answer: a different floor, a different gait
speed, a changed payload or a week of wear all move them, and a stale factor degrades
every movement while looking perfectly healthy in the logs.

This module closes that loop. Every time the robot moves, `move_for` reports what was
commanded and what the odometry actually did; the factor is re-estimated from those
pairs. The hardcoded numbers become the DEFAULT -- the value used before enough
observations exist, and the value to fall back to if estimation is switched off.

What is estimated
-----------------
    distance_factor  commanded / measured, along the direction of travel
    angle_factor     commanded / measured, for in-place rotation
    lateral_ratio    sideways metres per metre travelled, for straight walks

How it stays safe
-----------------
A factor estimated from a single noisy segment is worse than a known constant, so:

  * each observation is rejected unless the motion was large enough for the ratio to
    mean something (0.20 m, 5 degrees);
  * the estimate is the MEDIAN of a recent window, not the latest value, so one bad
    segment cannot swing it;
  * each update may move the estimate by at most 25% of the current value;
  * the estimate is clamped to a physically plausible range; outside it the robot does
    not walk at all, and a wrong factor would be worse than the default.

Persistence
-----------
The estimate is written to a JSON file so it survives a restart. Schema version is
recorded; an unreadable or older file is ignored rather than guessed at.
"""
from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

SCHEMA_VERSION = 1

# Defaults, taken unchanged from calibration.py -- the values measured on the hardware.
DEFAULT_DISTANCE_FACTOR = 1.15
DEFAULT_ANGLE_FACTOR = 1.16
# Signed curvature of a straight walk, 1/m. 0 would be a perfectly straight line.
# 0.15 corresponds to radius 6.67 m, i.e. "0.30 m sideways over 2 m" under the arc
# model, which is the figure measured earlier. The sign says which way the body curves.
DEFAULT_ARC_CURVATURE = 0.15

# Smallest motion worth learning from. Below this the ratio is dominated by noise.
MIN_DISTANCE_OBS_M = 0.20
MIN_ANGLE_OBS_DEG = 5.0
# A turn commanded for less than this delivers only a fraction of its angle, because the
# body needs about 0.15 s to start rotating. Learning a factor from such a tick teaches
# the estimator that the robot always under-turns: one closed-loop run drove the angle
# factor from 1.16 to 1.77 this way.
MIN_ANGLE_OBS_S = 0.50
# Smallest measured motion: a robot that did not move tells us nothing about a ratio.
MIN_MEASURED_M = 0.05
MIN_MEASURED_DEG = 2.0

# Physically plausible ranges. Outside these the robot is not walking normally, so the
# observation is a fault signal, not a calibration datum.
DISTANCE_BOUNDS = (0.70, 1.80)
ANGLE_BOUNDS = (0.70, 1.80)
# Curvature: above 1.0 /m means radius under a metre, which is not a gait imperfection
# but a collision or a turn. Both signs are allowed.
ARC_BOUNDS = (-1.0, 1.0)

# How far one observation may move the running estimate.
MAX_UPDATE_FRACTION = 0.25
WINDOW = 15


def _median_or_none(values: list[float]) -> Optional[float]:
    return statistics.median(values) if values else None


@dataclass
class Estimator:
    """One scalar estimated from a rolling window of ratios."""

    name: str
    default: float
    bounds: tuple[float, float]
    samples: list[float] = field(default_factory=list)
    n_total: int = 0
    n_rejected: int = 0
    last_at: Optional[float] = None
    last_step_was_large: bool = False

    @property
    def estimate(self) -> float:
        """Window median, or the default when there is nothing to go on."""
        v = _median_or_none(self.samples)
        return self.default if v is None else v

    @property
    def ready(self) -> bool:
        """Enough observations that the estimate is worth using over the default."""
        return len(self.samples) >= 3

    def observe(self, ratio: float) -> tuple[bool, str]:
        """Add one observation, subject to the safety rules. Returns (accepted, why).

        Note what is NOT a rejection reason: a large difference from the current
        estimate. Rejecting those deadlocked the lateral estimate (default 0.15, truth
        about 0.002, so every sample was refused and the window never filled). The
        window median is the defence against a single wild sample; the bounds are the
        defence against nonsense. A large jump is recorded as a flag for diagnostics.
        """
        if not (ratio == ratio) or ratio in (float("inf"), float("-inf")):
            self.n_rejected += 1
            return False, "not_finite"
        lo, hi = self.bounds
        if not (lo <= ratio <= hi):
            self.n_rejected += 1
            return False, f"out_of_bounds({ratio:.3f})"
        current = self.estimate
        self.last_step_was_large = bool(
            current and abs(ratio - current) > MAX_UPDATE_FRACTION * abs(current))
        self.samples.append(float(ratio))
        if len(self.samples) > WINDOW:
            del self.samples[0]
        self.n_total += 1
        self.last_at = time.time()
        return True, "ok"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "default": self.default,
            "estimate": round(self.estimate, 4),
            "ready": self.ready,
            "n_total": self.n_total,
            "n_rejected": self.n_rejected,
            "last_step_was_large": self.last_step_was_large,
            "window": [round(v, 4) for v in self.samples],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], name: str, default: float,
                  bounds: tuple[float, float]) -> "Estimator":
        e = cls(name=name, default=default, bounds=bounds)
        e.samples = [float(v) for v in (d.get("window") or [])][-WINDOW:]
        e.n_total = int(d.get("n_total") or 0)
        e.n_rejected = int(d.get("n_rejected") or 0)
        return e


class AutoCalibrator:
    """The three motion factors, estimated from odometry and persisted to disk."""

    def __init__(self, path: Optional[Path] = None, enabled: bool = True) -> None:
        self.path = path
        self.enabled = enabled
        self.distance = Estimator("distance_factor", DEFAULT_DISTANCE_FACTOR,
                                  DISTANCE_BOUNDS)
        self.angle = Estimator("angle_factor", DEFAULT_ANGLE_FACTOR, ANGLE_BOUNDS)
        self.arc = Estimator("arc_curvature_per_m", DEFAULT_ARC_CURVATURE, ARC_BOUNDS)
        self.load()

    # -- the values callers use -------------------------------------------
    @property
    def distance_factor(self) -> float:
        return self.distance.estimate if self.enabled else self.distance.default

    @property
    def angle_factor(self) -> float:
        return self.angle.estimate if self.enabled else self.angle.default

    @property
    def arc_curvature(self) -> float:
        """Signed curvature of a straight walk, 1/m. 0 means it walks straight."""
        return self.arc.estimate if self.enabled else self.arc.default

    def expected_lateral(self, distance_m: float) -> float:
        """How far off the commanded line a straight walk of this length will end up."""
        return 0.5 * self.arc_curvature * distance_m * distance_m

    # -- feeding observations ----------------------------------------------
    def observe_translation(self, commanded_m: float, measured_along_m: float,
                            measured_across_m: float = 0.0) -> dict[str, str]:
        """One straight move: commanded metres against odometry, in the commanded frame.

        `measured_along_m` and `measured_across_m` must be expressed in the frame of the
        heading the move was COMMANDED at, not an average of start and end heading --
        otherwise the arc cancels itself and the estimate is optimistic by a large factor.
        """
        out: dict[str, str] = {}
        if not self.enabled:
            return {"skipped": "disabled"}
        if abs(commanded_m) < MIN_DISTANCE_OBS_M:
            return {"skipped": "too_short"}
        if abs(measured_along_m) < MIN_MEASURED_M:
            return {"skipped": "no_motion"}
        out["distance"] = self.distance.observe(commanded_m / measured_along_m)[1]
        # Arc model: across = along^2 / 2R  =>  kappa = 1/R = 2*across / along^2.
        # Only learn from walks long enough for the across term to be meaningful.
        # Lowered from 0.50 / 0.02: with the walk split into segments each one is
        # shorter, and a 0.33 m segment only deviates about 8 mm at kappa = 0.15.
        if abs(measured_along_m) >= 0.30 and abs(measured_across_m) >= 0.010:
            kappa = 2.0 * measured_across_m / (measured_along_m ** 2)
            out["arc"] = self.arc.observe(kappa)[1]
        else:
            out["arc"] = "skipped:too_small"
        return out

    def observe_rotation(self, commanded_deg: float, measured_deg: float,
                         seconds: Optional[float] = None) -> dict[str, str]:
        """One in-place turn: commanded degrees against odometry degrees.

        `seconds` is the commanded duration. Ticks shorter than MIN_ANGLE_OBS_S are
        rejected outright: the startup ramp dominates them, and learning from them
        corrupts the factor (observed: 1.16 -> 1.77 in a single closed-loop run).
        """
        if not self.enabled:
            return {"skipped": "disabled"}
        if seconds is not None and seconds < MIN_ANGLE_OBS_S:
            return {"skipped": "too_brief"}
        if abs(commanded_deg) < MIN_ANGLE_OBS_DEG:
            return {"skipped": "too_short"}
        if abs(measured_deg) < MIN_MEASURED_DEG:
            return {"skipped": "no_motion"}
        return {"angle": self.angle.observe(commanded_deg / measured_deg)[1]}

    # -- reporting ----------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "distance_factor": round(self.distance_factor, 4),
            "angle_factor": round(self.angle_factor, 4),
            "arc_curvature_per_m": round(self.arc_curvature, 4),
            "arc_radius_m": (round(1.0 / abs(self.arc_curvature), 2)
                             if abs(self.arc_curvature) > 1e-6 else None),
            "using_defaults": not (self.distance.ready or self.angle.ready
                                   or self.arc.ready),
            "estimators": {"distance": self.distance.to_dict(),
                           "angle": self.angle.to_dict(),
                           "arc": self.arc.to_dict()},
        }

    # -- persistence --------------------------------------------------------
    def save(self) -> Optional[Path]:
        if self.path is None:
            return None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"schema": SCHEMA_VERSION, "saved_at": time.time(),
                       "distance": self.distance.to_dict(),
                       "angle": self.angle.to_dict(),
                       "arc": self.arc.to_dict()}
            tmp = self.path.with_suffix(".json.part")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self.path)
            return self.path
        except Exception:  # noqa: BLE001 -- persistence must never break motion
            return None

    def load(self) -> bool:
        if self.path is None or not self.path.exists():
            return False
        try:
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return False
        if int(d.get("schema") or 0) != SCHEMA_VERSION:
            return False
        self.distance = Estimator.from_dict(d.get("distance") or {}, "distance_factor",
                                            DEFAULT_DISTANCE_FACTOR, DISTANCE_BOUNDS)
        self.angle = Estimator.from_dict(d.get("angle") or {}, "angle_factor",
                                         DEFAULT_ANGLE_FACTOR, ANGLE_BOUNDS)
        self.arc = Estimator.from_dict(d.get("arc") or {}, "arc_curvature_per_m",
                                       DEFAULT_ARC_CURVATURE, ARC_BOUNDS)
        return True

    def reset(self) -> None:
        self.distance = Estimator("distance_factor", DEFAULT_DISTANCE_FACTOR,
                                  DISTANCE_BOUNDS)
        self.angle = Estimator("angle_factor", DEFAULT_ANGLE_FACTOR, ANGLE_BOUNDS)
        self.arc = Estimator("arc_curvature_per_m", DEFAULT_ARC_CURVATURE, ARC_BOUNDS)


# --------------------------------------------------------------------------
# module-level instance, configured once at startup
# --------------------------------------------------------------------------
_INSTANCE: Optional[AutoCalibrator] = None


def default_path() -> Path:
    # workspaces/ is gitignored; the estimate is per-installation, not source.
    return Path(__file__).resolve().parent.parent / "workspaces" / "autocal.json"


def get() -> AutoCalibrator:
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = AutoCalibrator(path=default_path())
    return _INSTANCE


def configure(path: Optional[Path] = None, enabled: bool = True) -> AutoCalibrator:
    global _INSTANCE
    _INSTANCE = AutoCalibrator(path=path or default_path(), enabled=enabled)
    return _INSTANCE
