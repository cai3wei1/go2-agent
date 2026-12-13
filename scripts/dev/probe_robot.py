#!/usr/bin/env python3
"""
probe_robot.py -- read-only reconnaissance of a Go2 over WebRTC.

Answers, with evidence instead of guesses:

  1. Which motion mode is the dog actually in ("normal" / "mcf" / "ai")?
  2. What does the motion switcher reply, and does a switch request stick?
  3. What keys does the sport-state stream carry, and what are the base
     numbers (position, body height, yaw bias) before we command anything?
  4. Does a yaw command produce yaw? (--test-yaw)

By default this sends NO motion command.

    python -m go2_agent.probe_robot
    python -m go2_agent.probe_robot --test-yaw --turn-rate 1.0 --turn-time 3
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import statistics
import sys
import time
from typing import Any, Optional

from .go2_core import AP_ROBOT_IP, Go2Controller, Go2Target, configure_logging
from .logging_setup import messages

log = configure_logging(name="go2.probe")
say = messages(log)

RAD2DEG = 57.29577951308232


def _mean(vals: list[float]) -> Optional[float]:
    return round(statistics.fmean(vals), 4) if vals else None


def _peak(vals: list[float]) -> Optional[float]:
    return round(max((abs(v) for v in vals), default=0.0), 4) if vals else None


def _num_col(samples: list[dict], key: str) -> list[float]:
    return [float(s[key]) for s in samples
            if isinstance(s.get(key), (int, float)) and not isinstance(s.get(key), bool)]


def _vec_col(samples: list[dict], key: str, idx: int) -> list[float]:
    out = []
    for s in samples:
        v = s.get(key)
        if isinstance(v, (list, tuple)) and len(v) > idx and isinstance(v[idx], (int, float)):
            out.append(float(v[idx]))
    return out


def _rpy_col(samples: list[dict], idx: int) -> list[float]:
    out = []
    for s in samples:
        rpy = (s.get("imu_state") or {}).get("rpy")
        if isinstance(rpy, (list, tuple)) and len(rpy) > idx and isinstance(rpy[idx], (int, float)):
            out.append(float(rpy[idx]))
    return out


def summarise(samples: list[dict], label: str) -> dict:
    """Compact numeric summary of a batch of sport-state samples.

    Every extractor guards on emptiness: an earlier version raised TypeError on
    the empty-velocity case, which cost a whole probe run, so nothing here
    assumes data exists.
    """
    vx, vy, wz = (_vec_col(samples, "velocity", i) for i in range(3))
    xs, ys, zs = (_vec_col(samples, "position", i) for i in range(3))
    _r, _p, yaw = (_rpy_col(samples, i) for i in range(3))

    def delta(vals: list[float]) -> Optional[float]:
        return round(vals[-1] - vals[0], 4) if len(vals) >= 2 else None

    yaw_delta = delta(yaw)
    return {
        "label": label,
        "n": len(samples),
        "vx_mean": _mean(vx), "vx_peak": _peak(vx),
        "vy_mean": _mean(vy), "vy_peak": _peak(vy),
        "wz_mean": _mean(wz), "wz_peak": _peak(wz),
        "yaw_speed_mean": _mean(_num_col(samples, "yaw_speed")),
        "yaw_speed_peak": _peak(_num_col(samples, "yaw_speed")),
        "imu_yaw_delta_deg": round(yaw_delta * RAD2DEG, 2) if yaw_delta is not None else None,
        "pos_delta": [delta(xs), delta(ys), delta(zs)],
        "body_height": _mean(_num_col(samples, "body_height")),
    }


async def collect(ctl: Go2Controller, seconds: float, hz: float = 20.0) -> list[dict]:
    out: list[dict] = []
    end = time.time() + seconds
    while time.time() < end:
        state = ctl.telemetry
        if state:
            out.append(state)
        await asyncio.sleep(1.0 / hz)
    return out


async def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only Go2 reconnaissance")
    ap.add_argument("--mode", choices=["ap", "sta"], default="ap")
    ap.add_argument("--ip", default=AP_ROBOT_IP)
    ap.add_argument("--try-switch", action="store_true",
                    help="attempt to switch motion mode to 'normal'")
    ap.add_argument("--test-yaw", action="store_true",
                    help="send one bounded in-place yaw command and measure it")
    ap.add_argument("--turn-rate", type=float, default=1.0)
    ap.add_argument("--turn-time", type=float, default=3.0)
    ap.add_argument("--skip-stand", action="store_true",
                    help="with --test-yaw, do not stand the dog up first")
    ap.add_argument("--json", default="/tmp/go2_probe.json",
                    help="where to dump raw findings")
    args = ap.parse_args()

    findings: dict[str, Any] = {"args": vars(args)}
    ctl = Go2Controller(Go2Target(mode=args.mode,
                                  ip=args.ip if args.mode == "sta" else AP_ROBOT_IP))

    say.rule("connect")
    await ctl.connect()
    log.info("connected")

    # 1) state fields
    say.rule("1. sport-state fields")
    await asyncio.sleep(1.0)
    base = ctl.telemetry
    findings["state_keys"] = sorted(base.keys())
    say.bullet(f"keys ({len(base)}): {sorted(base.keys())}")
    for key in ("mode", "gait_type", "progress", "error_code", "body_height",
                "position", "velocity", "yaw_speed", "battery"):
        say.bullet(f"{key:14s} = {base.get(key, '<absent>')}")

    # 2) motion mode
    say.rule("2. motion switcher")
    current, raw = await ctl.get_motion_mode()
    findings["motion_switcher_raw"] = raw
    say.bullet(f"raw reply : {json.dumps(raw, ensure_ascii=False)[:300]}")
    say.bullet(f"parsed    : {current!r}")

    if args.try_switch and current not in (None, "normal"):
        say.rule(f"2b. switch {current} -> normal and confirm")
        ok = await ctl.set_motion_mode("normal", wait=6.0)
        findings["switch_confirmed"] = ok
        say.bullet(f"switch confirmed: {ok}  (mode now {ctl._motion_mode!r})")

    standing = isinstance(base.get("body_height"), (int, float)) and base["body_height"] > 0.15

    # 3) idle baseline
    say.rule("3. idle baseline (2s)")
    idle = await collect(ctl, 2.0)
    findings["idle"] = summarise(idle, "idle")
    say.bullet(json.dumps(findings["idle"], ensure_ascii=False))

    # 4) yaw test -- only meaningful if the dog is actually standing up
    if args.test_yaw:
        if not standing and not args.skip_stand:
            say.rule("4. standing the dog up first")
            say.bullet(f"body_height was {base.get('body_height')} m "
                       f"(error_code {base.get('error_code')}) -- a damped dog "
                       f"ignores velocity commands")
            await ctl.stand_up()
            await asyncio.sleep(4.0)
            now = ctl.telemetry.get("body_height")
            say.bullet(f"body_height now {now} m")

        say.rule(f"4. yaw test: z={args.turn_rate} rad/s for {args.turn_time}s")
        before = ctl.telemetry.get("position")
        await ctl.turn_left(rate=args.turn_rate, seconds=args.turn_time)
        during = await collect(ctl, 2.0)
        findings["yaw"] = summarise(during, "yaw")
        say.bullet(json.dumps(findings["yaw"], ensure_ascii=False))
        say.bullet(f"position before: {before}")
        say.bullet(f"position after : {ctl.telemetry.get('position')}")
        say.bullet(f"commanded {args.turn_rate} rad/s -> measured |yaw_speed| peak "
                   f"{findings['yaw']['yaw_speed_peak']} rad/s, "
                   f"imu yaw delta {findings['yaw']['imu_yaw_delta_deg']} deg")
        if (findings["yaw"]["yaw_speed_peak"] or 0) < 0.1:
            log.warning("the yaw command had NO effect")
        else:
            log.info("yaw works")

    say.rule("disconnect")
    await ctl.disconnect()

    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(findings, fh, ensure_ascii=False, indent=2, default=str)
    log.info("findings written to %s", args.json)
    return 0


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        sys.exit(asyncio.run(main()))
