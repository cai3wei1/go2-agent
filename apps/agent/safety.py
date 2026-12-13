"""
safety.py -- deterministic guards that sit between the model and the robot.

The design rule: **the model may request, only this module may approve.** A
language model that is asked to police its own safety will talk itself out of
the limit eventually -- a prompt is a suggestion, this is code. So every motion
call is checked here first, and a refusal is returned to the model as an
ordinary failed tool result, which it can then explain to the user.

What is checked, in the order it matters:

1. **Link is usable.** Commands sent to a dead session vanish silently.
2. **Telemetry is fresh.** Acting on a stale state is how a robot walks into
   something it "should have" known about.
3. **Units are sane and bounded.** Distance, speed and angle are clamped; a
   request for 50 metres becomes 3 metres *and says so*, rather than being
   silently obeyed or silently dropped.
4. **Battery.** Optional, and off by default on this robot because battery is
   not actually reported over the telemetry channel -- enabling it would block
   every motion for no reason. Switch it on once the field is populated.
5. **Dangerous actions need a human.** Flips and jumps do not run on the
   model's word alone.

Not done here: obstacle avoidance. The robot's `range_obstacle` telemetry is
permanently `[0,0,0,0]` on this firmware (measured over 238 samples while moving
around the robot), so it cannot be used. That is recorded here so nobody
re-derives it, and so the gap is explicit rather than assumed to be covered.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from .config import SafetyConfig

log = logging.getLogger("go2.agent.safety")


@dataclass
class Verdict:
    """The guard's answer: run it, run it adjusted, or refuse."""

    allowed: bool
    action: str = ""
    params: dict[str, Any] = None          # type: ignore[assignment]
    reason: str = ""                       # why refused
    adjustments: list[str] = None          # type: ignore[assignment]
    needs_confirmation: bool = False

    def __post_init__(self) -> None:
        if self.params is None:
            self.params = {}
        if self.adjustments is None:
            self.adjustments = []

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "action": self.action,
            "params": self.params,
            "reason": self.reason,
            "adjustments": self.adjustments,
            "needs_confirmation": self.needs_confirmation,
        }

    def as_text(self) -> str:
        if not self.allowed:
            return f"REFUSED: {self.reason}"
        if self.adjustments:
            return ("ALLOWED with adjustments: " + "; ".join(self.adjustments)
                    + f". Final parameters: {self.params}")
        return "ALLOWED"


# Arguments that mean "how far", per action.
_DISTANCE_ARGS = ("distance", "side", "forward", "backward")
# Arguments that mean "how fast".
_SPEED_ARGS = ("speed", "rate")
# Arguments that mean "how much rotation".
_ANGLE_ARGS = ("degrees",)


class SafetyGuard:
    def __init__(self, config: SafetyConfig) -> None:
        self.cfg = config
        self.refusals: list[dict[str, Any]] = []

    # -- individual checks -------------------------------------------------

    def _check_link(self, status: dict[str, Any]) -> Optional[str]:
        link = (status.get("link") or {})
        state = link.get("state")
        if state != "connected":
            return (f"机器狗链路状态是 {state!r}，不是 connected。"
                    f"先确认驱动服务和狗都正常。")
        return None

    def _check_telemetry_age(self, status: dict[str, Any]) -> Optional[str]:
        link = (status.get("link") or {})
        gap = link.get("seconds_since_state")
        if gap is None:
            return None
        if gap > self.cfg.max_telemetry_age_s:
            return (f"遥测已停更 {gap:.1f} 秒（上限 "
                    f"{self.cfg.max_telemetry_age_s:.1f} 秒），状态不可信，拒绝运动。")
        return None

    def _check_battery(self, status: dict[str, Any]) -> Optional[str]:
        if self.cfg.min_battery_percent is None:
            return None
        battery = ((status.get("telemetry") or {}).get("battery"))
        if battery is None:
            # Unknown is treated as "cannot verify", not as "empty": this
            # firmware does not report it, so refusing would block everything.
            log.info("battery not reported; skipping battery check")
            return None
        try:
            if float(battery) < float(self.cfg.min_battery_percent):
                return (f"电量 {battery}% 低于阈值 "
                        f"{self.cfg.min_battery_percent}%，拒绝运动。")
        except (TypeError, ValueError):
            return None
        return None

    def _clamp_numeric(self, params: dict[str, Any]) -> list[str]:
        """Clamp distance / speed / angle to the configured envelope."""
        adjustments: list[str] = []

        def apply(keys: tuple[str, ...], low: float, high: float, label: str,
                  unit: str) -> None:
            for key in keys:
                if key not in params:
                    continue
                value = params[key]
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    continue
                clamped = max(low, min(high, float(value)))
                if clamped != float(value):
                    adjustments.append(
                        f"{key}: {value} -> {clamped} {unit} (安全上限 {label})")
                    params[key] = clamped

        apply(_DISTANCE_ARGS, 0.0, self.cfg.max_distance_m,
              f"{self.cfg.max_distance_m} 米", "米")
        apply(_SPEED_ARGS, 0.05, self.cfg.max_speed_ms,
              f"{self.cfg.max_speed_ms} 米/秒", "")
        apply(_ANGLE_ARGS, -self.cfg.max_turn_deg, self.cfg.max_turn_deg,
              f"±{self.cfg.max_turn_deg} 度", "度")
        # spin takes turns, not degrees
        if "turns" in params and isinstance(params["turns"], (int, float)):
            limit = self.cfg.max_turn_deg / 360.0
            clamped = max(-limit, min(limit, float(params["turns"])))
            if clamped != float(params["turns"]):
                adjustments.append(f"turns: {params['turns']} -> {clamped} 圈")
                params["turns"] = clamped
        return adjustments

    # -- the one entry point ----------------------------------------------

    def check(self, action: str, params: Optional[dict[str, Any]],
              status: dict[str, Any], action_spec: Optional[dict[str, Any]] = None,
              confirmed: bool = False) -> Verdict:
        """Decide whether `action` may run, and with what parameters."""
        params = dict(params or {})
        spec = action_spec or {}
        dangerous = bool(spec.get("dangerous"))

        # 1. Link
        reason = self._check_link(status)
        if reason:
            return self._refuse(action, params, reason)

        # 2. Freshness
        reason = self._check_telemetry_age(status)
        if reason:
            return self._refuse(action, params, reason)

        # 3. Battery
        reason = self._check_battery(status)
        if reason:
            return self._refuse(action, params, reason)

        # 4. Parameter envelope
        adjustments = self._clamp_numeric(params)

        # 5. Dangerous gate
        needs_confirmation = dangerous and self.cfg.require_confirmation_for_dangerous
        if needs_confirmation and not confirmed:
            return Verdict(
                allowed=False,
                action=action,
                params=params,
                reason=(f"{action} 属于危险动作（翻跟头/跳跃类），"
                        f"需要用户明确确认后才能执行。"),
                adjustments=adjustments,
                needs_confirmation=True,
            )

        return Verdict(allowed=True, action=action, params=params,
                       adjustments=adjustments)

    def _refuse(self, action: str, params: dict[str, Any], reason: str) -> Verdict:
        record = {"action": action, "params": params, "reason": reason}
        self.refusals.append(record)
        log.warning("safety refused %s: %s", action, reason)
        return Verdict(allowed=False, action=action, params=params, reason=reason)

    def refusal_count(self) -> int:
        return len(self.refusals)
