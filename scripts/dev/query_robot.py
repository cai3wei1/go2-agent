#!/usr/bin/env python3
"""
query_robot.py -- one-shot read-only status query for a Go2.

Connects, reads the motion mode and one sport-state frame, and exits without
sending any motion command. Use it to answer "is it reachable, is it standing,
and what motion mode is it in" before deciding anything else.

    python -m go2_agent.query_robot
    python -m go2_agent.query_robot --json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .go2_core import AP_ROBOT_IP, Go2Controller, Go2Target, configure_logging
from .logging_setup import messages

log = configure_logging(name="go2.query")
say = messages(log)

# error_code -> meaning, from unitree_webrtc_connect.constants.app_error_messages
# plus the sport-mode status codes the dog reports while just standing around.
KNOWN_ERROR_CODES = {
    0: "ok / no error",
    100: "normal stand (upright, motors engaged)",
    1001: "damping -- lying down / motors relaxed",
    1002: "balance stand",
    1004: "continuous gait / walking",
    2000: "joint lock",
    2001: "joint unlock",
}


async def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only Go2 status query")
    ap.add_argument("--mode", choices=["ap", "sta"], default="ap")
    ap.add_argument("--ip", default=AP_ROBOT_IP)
    ap.add_argument("--json", action="store_true", help="dump the raw state dict")
    args = ap.parse_args()

    ctl = Go2Controller(Go2Target(mode=args.mode,
                                  ip=args.ip if args.mode == "sta" else AP_ROBOT_IP))
    try:
        await ctl.connect(timeout=20.0)
        motion_mode, raw = await ctl.get_motion_mode()
        await asyncio.sleep(0.5)
        state = ctl.telemetry

        code = state.get("error_code")
        height = state.get("body_height")
        standing = isinstance(height, (int, float)) and height > 0.15

        say.line("")
        say.bullet(f"motion_mode : {motion_mode!r}")
        say.bullet(f"error_code  : {code}  ({KNOWN_ERROR_CODES.get(code, 'unmapped')})")
        say.bullet(f"body_height : {height} m   -> "
                   f"{'standing' if standing else 'NOT standing (lying down?)'}")
        say.bullet(f"mode        : {state.get('mode')}")
        say.bullet(f"gait_type   : {state.get('gait_type')}")
        say.bullet(f"position    : {state.get('position')}")
        say.bullet(f"velocity    : {state.get('velocity')}")
        say.bullet(f"yaw_speed   : {state.get('yaw_speed')}")
        say.bullet(f"rpy         : {(state.get('imu_state') or {}).get('rpy')}")

        if args.json:
            say.line("")
            say.line(json.dumps(state, ensure_ascii=False, indent=2, default=str))
        return 0
    except Exception as exc:  # noqa: BLE001
        log.error("query failed: %s: %s", type(exc).__name__, exc)
        return 1
    finally:
        await ctl.disconnect()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
