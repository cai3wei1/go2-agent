#!/usr/bin/env python3
"""
safe_stop.py -- emergency "make it stop" over WebRTC.

Connects, cancels any motion, optionally lies the dog down and releases the
motors. Independent of any sequence script, so it is safe to run at any time.

    python -m go2_agent.safe_stop              # StopMove + Damp (soft, motors off)
    python -m go2_agent.safe_stop --stand-down # StopMove + StandDown (lie down)
    python -m go2_agent.safe_stop --stop-only  # just StopMove, keep standing
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from .go2_core import AP_ROBOT_IP, Go2Controller, Go2Target, configure_logging

log = configure_logging(name="go2.safe")


async def main() -> int:
    ap = argparse.ArgumentParser(description="Stop the Go2 and make it safe")
    ap.add_argument("--mode", choices=["ap", "sta"], default="ap")
    ap.add_argument("--ip", default=AP_ROBOT_IP)
    ap.add_argument("--stop-only", action="store_true",
                    help="only send StopMove, leave the dog standing")
    ap.add_argument("--stand-down", action="store_true",
                    help="send StandDown after stopping")
    args = ap.parse_args()

    target = Go2Target(mode=args.mode, ip=args.ip if args.mode == "sta" else AP_ROBOT_IP)
    ctl = Go2Controller(target)
    try:
        await ctl.connect(timeout=15.0)
        log.info("sending StopMove")
        await ctl.stop_move()
        await asyncio.sleep(1.0)

        if args.stand_down:
            log.info("sending StandDown")
            await ctl.stand_down()
            await asyncio.sleep(3.0)
        elif not args.stop_only:
            log.info("sending Damp (motors released)")
            await ctl.damp()
            await asyncio.sleep(1.0)
        log.info("done -- the dog is stopped")
        return 0
    except Exception as exc:  # noqa: BLE001
        log.error("could not reach the dog: %s: %s", type(exc).__name__, exc)
        return 1
    finally:
        await ctl.disconnect()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
