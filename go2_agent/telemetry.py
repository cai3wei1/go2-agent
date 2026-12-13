"""
telemetry.py -- name the robot's telemetry fields correctly, once.

Two naming problems surfaced on real hardware and both mislead whoever reads the
raw dict next:

**`error_code` is not an error code.** The sport-state message puts a *status*
value in that field. Values seen on this robot:

    100   normal stand, motors engaged
    1001  damping -- lying down, ignores velocity commands
    1013  adjusting body height (1013 is also the `BodyHeight` api_id, which is
          the giveaway: these are progress codes from the command that is
          running, not faults)

There is a genuine fault domain too, but it travels in a different message
(`app_error_messages` in the vendor constants maps things like
`app_error_code_300_1` -> "Overcurrent"). So the UI should show this value as
"robot state", and only surface a warning when it maps to something bad.

**Several documented fields never arrive at all.** `battery` and `power_v` are
not part of the sport-state payload on this firmware. Reporting them as `None`
is indistinguishable from "no data yet", which is why `field()` below returns an
explicit `available: False` plus a reason instead of a bare null.

Everything here is derived from what the robot actually sent, captured live --
not from a schema document, because the client library does not ship one (it only
carries the JSON through).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

# Values observed in the sport-state `error_code` field on this firmware.
#
# Despite the field's name these are not error codes, and (with one exception)
# they are not states either: they are **sport command ids**. Every value below
# except 100 appears in SPORT_CMD / SPORT_CMD_MCF:
#
#     1001 Damp | 1002 BalanceStand | 1004 ContinuousGait | 1006 RecoveryStand
#     1007 Euler | 1013 BodyHeight | 1015 SpeedLevel | 1016 Hello
#
# 100 is not a command id and corresponds to plain standing with motors enabled.
# So the field reads like "the last sport command this robot handled", which is
# why `sit` (Euler, 1007) shows up here the moment it succeeds and reverts to 100
# after RiseSit. Not exhaustive: unknown values are reported as-is, never guessed.
STATUS_LABELS: dict[int, tuple[str, str]] = {
    100: ("normal_stand", "正常站立，电机使能"),
    1001: ("damping", "阻尼状态（趴下），此时忽略速度指令"),
    1002: ("balance_stand", "平衡站立"),
    1004: ("continuous_gait", "连续步态（行走中）"),
    1006: ("recovery_stand", "倒地恢复中"),
    1013: ("body_height", "正在调整机体高度"),
    1015: ("speed_level", "正在调整速度档位"),
    1016: ("hello", "正在执行打招呼动作"),
    # Observed right after a successful `sit`: SPORT_CMD["Euler"].
    1007: ("euler", "正在执行姿态/欧拉角指令（sit 动作会走到这里）"),
}

# Fields this firmware does not publish over the sport-state channel. Listed
# explicitly so the absence is a documented fact rather than a silent null.
# Fields genuinely absent from the topics this code reads.
#
# `battery` and `power_v` used to be listed here with the note "not reported in
# the sport-state message". That note was true but the conclusion was wrong: both
# are published, in `rt/lf/lowstate`. They now arrive through the `lowstate`
# argument of `snapshot()` and must NOT appear as unavailable.
NOT_PUBLISHED: dict[str, str] = {
    "range_obstacle": ("字段存在但恒为 [0,0,0,0]（实测 238 次采样无变化），"
                       "不能用作避障依据"),
    "foot_force": "字段存在但恒为 [0,0,0,0]，本固件不上报足端受力",
}


@dataclass
class Field:
    """A telemetry value plus whether it can be trusted to be present."""

    name: str
    value: Any
    available: bool
    note: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "value": self.value,
            "available": self.available,
        }
        if self.note:
            out["note"] = self.note
        return out


def field(raw: dict[str, Any], name: str) -> Field:
    """Extract one field, saying why it is missing when it is."""
    if name in raw and raw[name] is not None:
        return Field(name=name, value=raw[name], available=True)
    note = NOT_PUBLISHED.get(name)
    if note:
        return Field(name=name, value=None, available=False, note=note)
    # Present but None, and not on the known-missing list: genuinely no data yet.
    return Field(name=name, value=None, available=False,
                 note="尚未收到该字段的数据")


def status_info(raw: dict[str, Any]) -> dict[str, Any]:
    """Interpret the `error_code` field for what it actually is: a state code."""
    code = raw.get("error_code")
    if not isinstance(code, int):
        return {"code": code, "known": False, "name": None, "label": None,
                "is_fault": None}
    known = code in STATUS_LABELS
    name, label = STATUS_LABELS.get(code, (None, None))
    # Heuristic: the observed small set are all states, and the vendor's fault
    # codes live in a separate message. Anything unrecognised is reported as
    # unknown rather than assumed to be a fault.
    return {
        "code": code,
        "known": known,
        "name": name,
        "label": label or "未知状态值（本固件未记录该取值）",
        "is_fault": False if known else None,
    }


def snapshot(raw: dict[str, Any],
             lowstate: dict[str, Any] | None = None) -> dict[str, Any]:
    """A full, honest picture of the robot's telemetry for a UI or an agent.

    Split into three parts so a consumer cannot accidentally treat a
    never-received field as a real zero:

      * `values`     -- the fields that are actually present, flattened
      * `unavailable`-- fields known not to be published, with the reason
      * `status`     -- the interpreted state code

    `raw` is the sport-state message; `lowstate` is the derived view of
    `rt/lf/lowstate` from `Go2Controller.lowstate`. They are separate arguments
    on purpose: different topics, different rates, and folding them together
    would invite treating a high-rate value as if it were part of the state
    message. Battery lives only in the second.
    """
    raw = raw or {}
    wanted = ("body_height", "position", "velocity", "yaw_speed", "temperature",
              "mode", "gait_type", "battery", "power_v", "range_obstacle",
              "foot_force")

    values: dict[str, Any] = {}
    unavailable: dict[str, str] = {}
    for name in wanted:
        f = field(raw, name)
        if f.available:
            values[name] = f.value
        else:
            unavailable[name] = f.note or "无数据"

    # rpy and temperature live under imu_state in the raw message, not at the
    # top level. Flattening them under their plain names keeps the public shape
    # stable, and `imu_temperature` is kept as an alias so both spellings work.
    imu = raw.get("imu_state") or {}
    if isinstance(imu, dict):
        if imu.get("rpy") is not None:
            values["rpy"] = imu["rpy"]
        if imu.get("temperature") is not None:
            values["temperature"] = imu["temperature"]
            values["imu_temperature"] = imu["temperature"]
            unavailable.pop("temperature", None)
    elif raw.get("rpy") is not None:
        values["rpy"] = raw["rpy"]

    # Kept for backward compatibility: the value is a status code, and the
    # interpreted form is under "status" below.
    if raw.get("error_code") is not None:
        values["error_code"] = raw["error_code"]

    # ---- battery and motors, from rt/lf/lowstate --------------------------
    if lowstate and lowstate.get("available"):
        if lowstate.get("battery") is not None:
            values["battery"] = lowstate["battery"]
        if lowstate.get("power_v") is not None:
            values["power_v"] = lowstate["power_v"]
        if lowstate.get("battery_cycle") is not None:
            values["battery_cycle"] = lowstate["battery_cycle"]
        if lowstate.get("motor_temperature_max") is not None:
            values["motor_temperature_max"] = lowstate["motor_temperature_max"]
        if lowstate.get("motor_temperature"):
            values["motor_temperature"] = lowstate["motor_temperature"]
        # Age travels with the values: lowstate is periodic, and a reading from a
        # minute ago is not a current reading.
        values["lowstate_age_s"] = lowstate.get("age_s")
    else:
        reason = ("尚未收到 rt/lf/lowstate 消息"
                  if lowstate is not None else "未订阅低层状态话题")
        for name in ("battery", "power_v"):
            unavailable.setdefault(name, reason)

    # A field with a value is not unavailable, whatever order things were added
    # in. Without this the late-arriving battery was reported as both present
    # (values) and missing (unavailable) at the same time.
    for name in list(unavailable):
        if values.get(name) is not None:
            unavailable.pop(name, None)

    return {
        "values": values,
        "unavailable": unavailable,
        "status": status_info(raw),
    }


def describe_for_human(raw: dict[str, Any]) -> str:
    """One or two sentences, for putting in front of a language model."""
    snap = snapshot(raw)
    v = snap["values"]
    st = snap["status"]
    bits = []
    if v.get("body_height") is not None:
        height = v["body_height"]
        bits.append(f"机体高度 {height:.3f} 米"
                    + ("（站立）" if isinstance(height, (int, float)) and height > 0.15
                       else "（趴着）"))
    bits.append(f"状态码 {st['code']}（{st['label']}）")
    if v.get("temperature") is not None:
        bits.append(f"IMU 温度 {v['temperature']}")
    if v.get("velocity"):
        bits.append(f"速度 {v['velocity']}")
    if v.get("battery") is not None:
        age = v.get("lowstate_age_s")
        bits.append(f"电量 {v['battery']}%"
                    + (f"（{age:.0f} 秒前）" if isinstance(age, (int, float)) else ""))
    if v.get("motor_temperature_max") is not None:
        bits.append(f"电机最高温 {v['motor_temperature_max']:.0f}°C")

    if snap["unavailable"]:
        bits.append("未上报：" + "、".join(sorted(snap["unavailable"])))
    return "；".join(bits) + "。"
