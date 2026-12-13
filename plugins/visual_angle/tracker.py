"""tracker.py -- temporal fusion of per-frame wall-angle estimates (D22).

Why fusion cannot average psi directly
--------------------------------------
The robot is turning, so psi changes every frame even when the wall does not move.
The rotation-invariant quantity is the **absolute wall-normal direction**

    phi = fold180(yaw - psi)          (mod 180, D17 sign convention)

because ``psi = atan2(n x h, n . h)`` is the angle from the wall normal ``n`` to the
heading ``h``: ``psi = bearing(h) - bearing(n) = yaw - phi``.  Turning the robot by
Delta changes yaw and psi by the same Delta, leaving phi unchanged.  Fusion runs on
phi; the fused output is converted back with ``psi = fold180(yaw - phi)``.

The model is circular modulo 180 deg: two wall normals differing by 180 deg are the
same wall (D17 folding), so single-family observations are fused without ever
resolving the facing branch.  D24 is preserved: the fused result reports
``psi_ambiguous=True`` / ``facing=None`` when only single-family observations support
the state, and such a result must not be used for turning decisions.

Fusion: a scalar circular Kalman-style update with outlier rejection
--------------------------------------------------------------------
* state: (phi, sigma) on the circle mod 180; precision Lambda = 1/sigma^2;
* observation: z = fold180(yaw - psi), weight w = confidence, obs sigma clamped to
  [min_obs_sigma, max_obs_sigma];
* residual r = fold180(z - phi); gate = clip(gate_sigma * sigma, gate_min, gate_max);
* |r| > gate  ->  rejected: sigma is inflated (disagreement raises uncertainty),
  and after ``max_rejects`` consecutive rejections the state is re-acquired from the
  current observation (the robot walked to another wall / turned to a different
  family).  A rejected frame never drags the estimate;
* |r| <= gate -> circular weighted mean, precision adds, sigma shrinks;
* unavailable frames (too few lines, pitch out of range, ...) leave the state, its
  covariance and the D24 support flags untouched.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Optional

import numpy as np

import estimator as E
import geometry as g


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TrackerConfig:
    #: handed to the estimator when ``update(image, ...)`` is used
    mode: str = "auto"
    f_px: Optional[float] = None
    estimator_config: Any = field(default_factory=lambda: E.DEFAULT_CONFIG)
    wall_directions: Optional[tuple] = None   # D18 prior (robot-frame normals)

    # ---- gating / outlier rejection ----
    outlier_reject: bool = True        # ablation switch (off = accept everything)
    gate_sigma: float = 3.0
    gate_min_deg: float = 8.0
    gate_max_deg: float = 45.0         # a flip is ~90 deg off -> always rejected
    max_rejects: int = 5               # consecutive rejects -> re-acquire
    reject_inflate_deg: float = 2.0    # sigma inflation per rejected observation

    # ---- observation weighting ----
    min_obs_sigma_deg: float = 0.5     # the analytic sigma is a lower bound only
    max_obs_sigma_deg: float = 10.0
    min_confidence: float = 0.3
    #: observation sigma floor from the (heuristic) confidence:
    #: sigma_obs = max(analytic_sigma, base*(1-conf) + min_obs_sigma)
    base_conf_sigma_deg: float = 2.5

    # ---- state covariance bounds ----
    init_sigma_deg: float = 3.0
    min_state_sigma_deg: float = 0.3
    max_state_sigma_deg: float = 30.0

    # ---- D24 support window (two-family vs single-family) ----
    support_decay: float = 0.7
    two_family_threshold: float = 0.5  # two-family weight needed to resolve D24

    # ---- ablation switches (see bench_tracker.py C) ----
    yaw_compensation: bool = True      # off = fuse psi directly (deliberately wrong)
    reacquire: bool = True

    def replace(self, **kw) -> "TrackerConfig":
        return replace(self, **kw)


# --------------------------------------------------------------------------
# result
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class FusedEstimate:
    """Fused wall angle after one tracker update (D24 three-field output preserved)."""
    available: bool
    reason: str
    #: fused angle, folded into (-90, 90]; None when there is no state
    psi_deg: Optional[float]
    #: D24: True when the fused result is only fixed modulo 180 (single family)
    psi_ambiguous: bool
    #: D24: "wall" when two-family support resolved the branch, else None
    facing: Optional[str]
    usable_for_turning: bool
    #: fused absolute wall-normal direction (mod 180), the rotation-invariant state
    absolute_dir_deg: Optional[float]
    #: 1-sigma of the absolute direction (== 1-sigma of psi), degrees
    sigma_deg: Optional[float]
    confidence: float
    #: NIS-like diagnostics of this update
    observation: dict
    n_observations: int          # updates that reached the tracker (any kind)
    n_accepted: int
    n_rejected: int
    n_unavailable: int           # unavailable frames seen (state untouched)
    consecutive_rejects: int
    reacquired: bool             # this update re-acquired the state
    frame_index: int             # 1-based count of update() calls
    support_two_family: float
    support_single_family: float
    latency_ms: float = 0.0
    debug: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# tracker
# --------------------------------------------------------------------------
class WallAngleTracker:
    """Temporal fusion of ``estimate_wall_angle`` results (D22).

    Usage (real robot)::

        tr = WallAngleTracker(TrackerConfig(mode="A", f_px=291.535))
        out = tr.update(frame_bgr, yaw_deg=odom_yaw, imu_rpy=rpy,
                        posture="standing", timestamp=t)
        if out.usable_for_turning:
            steer(out.psi_deg)

    Usage (benchmark, estimate already computed)::

        out = tr.update_with_result(result, yaw_deg, timestamp=t)
    """

    def __init__(self, config: Optional[TrackerConfig] = None):
        self.cfg = config or TrackerConfig()
        self.reset()

    # ---------------------------------------------------------------- state
    def reset(self) -> None:
        self._phi: Optional[float] = None       # absolute wall normal, mod 180
        self._sigma: Optional[float] = None
        self._frame_index = 0
        self._n_accepted = 0
        self._n_rejected = 0
        self._n_unavailable = 0
        self._consecutive_rejects = 0
        self._two_weight = 0.0
        self._single_weight = 0.0
        self._last_yaw: Optional[float] = None

    @property
    def has_state(self) -> bool:
        return self._phi is not None and self._sigma is not None

    @property
    def state_dir_deg(self) -> Optional[float]:
        return self._phi

    @property
    def state_sigma_deg(self) -> Optional[float]:
        return self._sigma

    # ---------------------------------------------------------------- update
    def update(self, image, yaw_deg: float, imu_rpy: Optional[tuple] = None,
               posture: str = "standing", timestamp: Optional[float] = None,
               **est_kwargs) -> FusedEstimate:
        """Estimate one frame and fuse it.  ``image`` is anything the estimator takes."""
        t0 = time.perf_counter()
        result = E.estimate_wall_angle(
            image, mode=self.cfg.mode, f_px=self.cfg.f_px,
            imu_rpy_rad=imu_rpy, posture=posture,
            config=self.cfg.estimator_config,
            wall_directions=self.cfg.wall_directions, **est_kwargs)
        tracker_ms = self._fuse(result, float(yaw_deg), timestamp)
        out = self._snapshot(result, **tracker_ms)
        return out

    def update_with_result(self, result, yaw_deg: float,
                           timestamp: Optional[float] = None) -> FusedEstimate:
        """Fuse an already computed estimator result (no image decoding / VP work)."""
        info = self._fuse(result, float(yaw_deg), timestamp)
        return self._snapshot(result, **info)

    # ---------------------------------------------------------------- fusion
    def _obs_sigma(self, conf: float, analytic_sigma: Optional[float]) -> float:
        c = max(self.cfg.min_confidence, min(1.0, float(conf)))
        floor = self.cfg.base_conf_sigma_deg * (1.0 - c) + self.cfg.min_obs_sigma_deg
        sigma = max(float(analytic_sigma) if analytic_sigma else 0.0, floor)
        return min(self.cfg.max_obs_sigma_deg,
                   max(self.cfg.min_obs_sigma_deg, sigma))

    def _fuse(self, result, yaw_deg: float, timestamp: Optional[float]) -> dict:
        t0 = time.perf_counter()
        self._frame_index += 1
        self._last_yaw = yaw_deg
        obs: dict = {"yaw_deg": round(yaw_deg, 4), "timestamp": timestamp}
        reacquired = False
        latency_ms = 0.0

        available = bool(getattr(result, "available", False))
        psi = getattr(result, "psi_deg", None)
        if (not available) or psi is None:
            # An unavailable frame must not touch state, covariance or D24 support.
            self._n_unavailable += 1
            obs.update({"accepted": False, "reason": getattr(result, "reason", "unavailable")})
            latency_ms = 1000.0 * (time.perf_counter() - t0)
            return {"observation": obs, "reacquired": False, "latency_ms": latency_ms,
                    "state_changed": False}

        ambiguous = bool(getattr(result, "psi_ambiguous", True))
        conf = float(getattr(result, "confidence", 0.5))
        obs_sigma = self._obs_sigma(conf, getattr(result, "sigma_psi_deg", None))
        z = self._obs_absolute(float(psi), yaw_deg)
        obs.update({"psi_deg": round(float(psi), 4),
                    "absolute_dir_deg": round(z, 4),
                    "psi_ambiguous": ambiguous,
                    "confidence": round(conf, 4),
                    "obs_sigma_deg": round(obs_sigma, 4),
                    "accepted": None, "rejected": None,
                    "residual_deg": None, "gate_deg": None})

        if not self.has_state:
            self._init_state(z, obs_sigma, ambiguous)
            obs.update({"accepted": True, "rejected": False, "initialized": True})
            latency_ms = 1000.0 * (time.perf_counter() - t0)
            return {"observation": obs, "reacquired": False,
                    "latency_ms": latency_ms, "state_changed": True}

        r = g.fold180_deg(z - self._phi)
        obs["residual_deg"] = round(r, 4)
        sigma = self._sigma if self._sigma is not None else self.cfg.max_state_sigma_deg
        gate = min(self.cfg.gate_max_deg,
                   max(self.cfg.gate_min_deg, self.cfg.gate_sigma * sigma))
        obs["gate_deg"] = round(gate, 4)

        if self.cfg.outlier_reject and abs(r) > gate:
            self._n_rejected += 1
            self._consecutive_rejects += 1
            self._sigma = min(self.cfg.max_state_sigma_deg,
                              math.sqrt(sigma * sigma
                                        + self.cfg.reject_inflate_deg ** 2))
            obs.update({"accepted": False, "rejected": True,
                        "reject_reason": "residual_out_of_gate"})
            if self.cfg.reacquire and self._consecutive_rejects >= self.cfg.max_rejects:
                self._init_state(z, obs_sigma, ambiguous)
                self._consecutive_rejects = 0
                reacquired = True
                obs["reacquired"] = True
            latency_ms = 1000.0 * (time.perf_counter() - t0)
            return {"observation": obs, "reacquired": reacquired,
                    "latency_ms": latency_ms, "state_changed": True}

        # ---- accepted: circular weighted mean with precision addition ----
        lam = 1.0 / (sigma * sigma)
        lam_obs = 1.0 / (obs_sigma * obs_sigma)
        lam_new = lam + lam_obs
        shift = r * (lam_obs / lam_new)
        self._phi = g.fold180_deg(self._phi + shift)
        self._sigma = min(self.cfg.max_state_sigma_deg,
                          max(self.cfg.min_state_sigma_deg, math.sqrt(1.0 / lam_new)))
        self._n_accepted += 1
        self._consecutive_rejects = 0
        self._decay_support()
        if ambiguous:
            self._single_weight += conf
        else:
            self._two_weight += conf
        obs.update({"accepted": True, "rejected": False})
        latency_ms = 1000.0 * (time.perf_counter() - t0)
        return {"observation": obs, "reacquired": False,
                "latency_ms": latency_ms, "state_changed": True}

    def _obs_absolute(self, psi_deg: float, yaw_deg: float) -> float:
        if not self.cfg.yaw_compensation:
            # ablation C: deliberately ignore the robot rotation
            return g.fold180_deg(psi_deg)
        return g.fold180_deg(yaw_deg - psi_deg)

    def _out_psi(self, yaw_deg: float) -> Optional[float]:
        if not self.has_state:
            return None
        if not self.cfg.yaw_compensation:
            return g.fold180_deg(self._phi)
        return g.fold180_deg(yaw_deg - self._phi)

    def _init_state(self, z: float, obs_sigma: float, ambiguous: bool) -> None:
        self._phi = g.fold180_deg(z)
        self._sigma = min(self.cfg.max_state_sigma_deg,
                          max(self.cfg.min_state_sigma_deg,
                              min(self.cfg.init_sigma_deg, obs_sigma)))
        self._n_accepted += 1
        self._two_weight = 0.0 if ambiguous else 1.0
        self._single_weight = 1.0 if ambiguous else 0.0

    def _decay_support(self) -> None:
        d = self.cfg.support_decay
        self._two_weight *= d
        self._single_weight *= d

    # ---------------------------------------------------------------- output
    def _snapshot(self, result, observation: dict, reacquired: bool,
                  latency_ms: float, state_changed: bool = False) -> FusedEstimate:
        # D24: the fused direction is resolved only while two-family observations
        # dominate the recent support.  All-single-family support stays ambiguous.
        ambiguous = self._two_weight < max(self.cfg.two_family_threshold,
                                          self._single_weight)
        facing = None if ambiguous else "wall"
        usable = (not ambiguous) and facing is not None
        available = self.has_state
        psi = self._out_psi(self._last_yaw if self._last_yaw is not None else 0.0)
        sigma = self._sigma
        conf = 1.0 / (1.0 + (sigma / 2.0) ** 2) if sigma is not None else 0.0
        if not available:
            reason = "no_state"
        elif not getattr(result, "available", False):
            reason = "hold"          # unavailable frame: keep the previous estimate
        else:
            reason = g.OK
        obs_available = getattr(result, "available", False)
        return FusedEstimate(
            available=available,
            reason=("none" if obs_available else reason) if not available else reason,
            psi_deg=(round(psi, 6) if psi is not None else None),
            psi_ambiguous=bool(ambiguous if available else True),
            facing=(facing if available else None),
            usable_for_turning=bool(usable if available else False),
            absolute_dir_deg=(round(self._phi, 6) if self._phi is not None else None),
            sigma_deg=(round(sigma, 6) if sigma is not None else None),
            confidence=round(float(conf), 6),
            observation=observation,
            n_observations=self._frame_index,
            n_accepted=self._n_accepted,
            n_rejected=self._n_rejected,
            n_unavailable=self._n_unavailable,
            consecutive_rejects=self._consecutive_rejects,
            reacquired=bool(reacquired),
            frame_index=self._frame_index,
            support_two_family=round(self._two_weight, 6),
            support_single_family=round(self._single_weight, 6),
            latency_ms=round(latency_ms, 6),
            debug={"config": self.cfg, "state_changed": state_changed},
        )

    # ---------------------------------------------------------------- debug
    def state(self) -> dict:
        return {"absolute_dir_deg": self._phi, "sigma_deg": self._sigma,
                "n_accepted": self._n_accepted, "n_rejected": self._n_rejected,
                "n_unavailable": self._n_unavailable,
                "two_family_support": self._two_weight,
                "single_family_support": self._single_weight,
                "frame_index": self._frame_index}


__all__ = ["TrackerConfig", "FusedEstimate", "WallAngleTracker"]
