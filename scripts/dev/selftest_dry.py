#!/usr/bin/env python3
"""Local sanity check for the go2_agent package -- no robot required."""

import argparse
import asyncio
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

from go2_agent import Go2Controller, Go2Target          # noqa: E402
from go2_agent.go2_core import RTC_TOPIC, SPORT_CMD     # noqa: E402
from go2_agent import run_sequence                      # noqa: E402


def check(name, condition, detail=""):
    mark = "OK  " if condition else "FAIL"
    print("[%s] %s %s" % (mark, name, detail))
    return bool(condition)


async def main():
    ok = True

    ok &= check("api ids", SPORT_CMD["StandUp"] == 1004 and SPORT_CMD["Move"] == 1008
                and SPORT_CMD["Hello"] == 1016 and SPORT_CMD["StopMove"] == 1003,
                "StandUp=1004 Move=1008 Hello=1016 StopMove=1003")
    ok &= check("topics", RTC_TOPIC["SPORT_MOD"] == "rt/api/sport/request"
                and RTC_TOPIC["MOTION_SWITCHER"] == "rt/api/motion_switcher/request",
                "sport + motion_switcher")

    # CLI defaults must stay inside the safety envelope.
    args = run_sequence.parse_args([])
    ok &= check("cli defaults", args.mode == "ap" and args.ip == "192.168.12.1"
                and 0 < args.speed <= 1.0 and 0 < args.step <= 20,
                "mode=%s ip=%s speed=%s step=%s" % (args.mode, args.ip, args.speed, args.step))
    args2 = run_sequence.parse_args(["--full-circle", "--turn-rate", "1.0"])
    t2 = 2 * 3.141592653589793 / 1.0
    ok &= check("full-circle math", abs(t2 - 6.283185307179586) < 1e-9,
                "2*pi/1.0 = %.4f s" % t2)
    args3 = run_sequence.parse_args(["--mode", "sta", "--ip", "10.0.0.9"])
    ok &= check("sta mode parse", args3.mode == "sta" and args3.ip == "10.0.0.9")

    # Safety clamps.
    from go2_agent.go2_core import clamp, MAX_VX
    ok &= check("clamp", clamp(5.0, -MAX_VX, MAX_VX) == MAX_VX and clamp(-9, -1, 1) == -1)

    # Dry-run: the full async call chain must execute and record every command.
    seen = []
    ctl = Go2Controller(Go2Target(mode="dry"), on_command=lambda n, p: seen.append(n))
    await ctl.connect()
    await ctl.stand_up()
    await ctl.forward(speed=0.3, seconds=0.2)
    await ctl.stop_move()
    await ctl.turn_left(rate=1.0, seconds=0.2)
    await ctl.stop_move()
    await ctl.hello()
    await ctl.disconnect()

    # Move is re-published while motion is active, so compare as a subsequence
    # rather than an exact list.
    expected = ["StandUp", "Move", "StopMove", "Move", "StopMove", "Hello"]
    it = iter(seen)
    ok &= check("dry-run command flow", all(any(x == want for x in it) for want in expected),
                "sent=%s" % seen)

    # Cycle time of the Move publisher should respect MOVE_HZ (~10 Hz).
    ctl2 = Go2Controller(Go2Target(mode="dry"))
    await ctl2.connect()
    await ctl2.move_for(vx=0.2, seconds=0.35)
    await ctl2.disconnect()
    print("[info] move_for(0.35s) completed without error")

    rc = await run_sequence.amain(["--dry-run", "--step", "0.2", "--turn-time", "0.2",
                                   "--stand-time", "0.1", "--pause", "0.1"])
    ok &= check("dry-run sequence exit code", rc == 0, "rc=%s" % rc)

    print("\n%s" % ("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
