#!/usr/bin/env python3
"""
try_walk.py -- find the command that actually makes the dog walk.

The sequence stands, turns and waves fine, but `Move` with {"x","y","z"} at
10 Hz produces no forward motion on this robot while it is in 'mcf' motion
mode. Rather than guess, this runs a set of bounded, measured experiments in
ONE WebRTC session and reports which variant actually moved the dog:

  A. Move {"x","y","z"}  @10 Hz          -- the format that "should" work
  B. Move {"x","y","z"}  @25 Hz          -- maybe 10 Hz is too sparse
  C. StaticWalk(1061) -> Move            -- prime a walking gait first (MCF ids)
  D. TrotRun(1062)    -> Move            -- ask explicitly for a trot
  E. Move {"velocity","yaw_speed"}       -- the older parameter spelling
  F. Move with several x values at once  -- maybe a small x is ignored

Every experiment sends the velocity command for `--seconds` while sampling the
sport-state stream, then stops. Results are compared against an idle baseline
so "no motion" is a number, not a feeling. The dog stays roughly in place: all
experiments are short and end with StopMove.

    python -m go2_agent.try_walk                 # stand + run all experiments
    python -m go2_agent.try_walk --only A,B      # pick experiments
    python -m go2_agent.try_walk --speed 0.4
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from typing import Any, Optional

from .go2_core import (
    AP_ROBOT_IP,
    SPORT_CMD,
    SPORT_CMD_MCF,
    Go2Controller,
    Go2Target,
    configure_logging,
)
from .logging_setup import messages

log = configure_logging(name="go2.trywalk")
say = messages(log)


# --------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------

def _vec(state: dict, key: str, idx: int) -> Optional[float]:
    v = state.get(key)
    if isinstance(v, (list, tuple)) and len(v) > idx and isinstance(v[idx], (int, float)):
        return float(v[idx])
    return None


class Sampler:
    """Samples sport-state while an experiment runs."""

    def __init__(self, ctl: Go2Controller, hz: float = 20.0) -> None:
        self.ctl = ctl
        self.hz = hz
        self.samples: list[dict] = []
        self._task: Optional[asyncio.Task] = None

    async def _loop(self) -> None:
        while True:
            s = self.ctl.telemetry
            if s:
                self.samples.append(s)
            await asyncio.sleep(1.0 / self.hz)

    def start(self) -> None:
        self.samples = []
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> list[dict]:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        return self.samples

    def summary(self) -> dict:
        vx = [v for v in (_vec(s, "velocity", 0) for s in self.samples) if v is not None]
        vy = [v for v in (_vec(s, "velocity", 1) for s in self.samples) if v is not None]
        wz = [v for v in (_vec(s, "velocity", 2) for s in self.samples) if v is not None]
        xs = [v for v in (_vec(s, "position", 0) for s in self.samples) if v is not None]
        ys = [v for v in (_vec(s, "position", 1) for s in self.samples) if v is not None]
        ys_speed = [float(s["yaw_speed"]) for s in self.samples
                    if isinstance(s.get("yaw_speed"), (int, float))]
        errs = sorted({s.get("error_code") for s in self.samples
                       if isinstance(s.get("error_code"), int)})

        def mean(v: list[float]) -> float:
            return round(statistics.fmean(v), 4) if v else 0.0

        def peak(v: list[float]) -> float:
            return round(max((abs(x) for x in v), default=0.0), 4) if v else 0.0

        return {
            "n": len(self.samples),
            "vx_mean": mean(vx), "vx_peak": peak(vx),
            "vy_mean": mean(vy), "vy_peak": peak(vy),
            "wz_mean": mean(wz), "wz_peak": peak(wz),
            "yaw_rate_peak": peak(ys_speed),
            "dx": round(xs[-1] - xs[0], 3) if len(xs) >= 2 else None,
            "dy": round(ys[-1] - ys[0], 3) if len(ys) >= 2 else None,
            "error_codes": errs,
        }


# --------------------------------------------------------------------------
# experiments
# --------------------------------------------------------------------------

async def send_move(ctl: Go2Controller, params: dict, seconds: float, hz: float) -> None:
    """Publish one velocity command repeatedly for `seconds`, then stop."""
    period = 1.0 / hz
    end = time.time() + seconds
    while time.time() < end:
        await ctl._request(SPORT_CMD_MCF["Move"], parameter=params, name="Move", timeout=1.0)
        await asyncio.sleep(period)
    await ctl.stop_move()


async def experiment(ctl: Go2Controller, name: str, body, seconds: float) -> dict:
    say.step(f"experiment {name}")
    sampler = Sampler(ctl)
    sampler.start()
    try:
        await body()
    except Exception as exc:  # noqa: BLE001
        log.error("experiment %s raised: %s: %s", name, type(exc).__name__, exc)
    await asyncio.sleep(0.5)
    await sampler.stop()

    res = sampler.summary()
    moved = (res["vx_peak"] > 0.05) or (res["vx_mean"] > 0.03) or (
        res["dx"] is not None and abs(res["dx"]) > 0.05)
    res["verdict"] = "MOVED" if moved else "no motion"
    say.bullet(f"vx mean={res['vx_mean']:+.3f} peak={res['vx_peak']:.3f}  "
               f"wz peak={res['wz_peak']:.3f}  dx={res['dx']} dy={res['dy']}  "
               f"errs={res['error_codes']}  -> {res['verdict']}")
    return {"name": name, **res}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

async def main() -> int:
    ap = argparse.ArgumentParser(description="Find the command that makes the Go2 walk")
    ap.add_argument("--mode", choices=["ap", "sta"], default="ap")
    ap.add_argument("--ip", default=AP_ROBOT_IP)
    ap.add_argument("--speed", type=float, default=0.4, help="forward speed to try, m/s")
    ap.add_argument("--seconds", type=float, default=2.5, help="duration per experiment")
    ap.add_argument("--only", default=None, help="comma-separated experiment letters")
    ap.add_argument("--skip-stand", action="store_true")
    ap.add_argument("--json", default="/tmp/go2_try_walk.json")
    args = ap.parse_args()

    wanted = {c.strip().upper() for c in args.only.split(",")} if args.only else None

    def want(letter: str) -> bool:
        return wanted is None or letter in wanted

    ctl = Go2Controller(Go2Target(mode=args.mode,
                                  ip=args.ip if args.mode == "sta" else AP_ROBOT_IP))
    results: list[dict] = []
    v = args.speed
    secs = args.seconds

    try:
        await ctl.connect(timeout=20.0)
        mode, _ = await ctl.get_motion_mode()
        say.banner("Go2 walk experiment")
        say.bullet(f"motion mode : {mode!r}")
        say.bullet(f"speed       : {v} m/s     duration: {secs}s per experiment")

        if not args.skip_stand:
            say.step("standing up first")
            await ctl.stand_up()
            await asyncio.sleep(4.0)
            height = ctl.telemetry.get("body_height")
            say.bullet(f"body_height = {height}")
            if isinstance(height, (int, float)) and height < 0.15:
                log.warning("the dog does not look standing; results will be meaningless")

        # Baseline: what does "doing nothing" measure as?
        say.step("baseline (idle, no command)")
        sampler = Sampler(ctl)
        sampler.start()
        await asyncio.sleep(2.0)
        await sampler.stop()
        base = sampler.summary()
        say.bullet(f"idle noise floor: vx peak={base['vx_peak']:.4f} "
                   f"yaw_rate peak={base['yaw_rate_peak']:.4f}")

        if want("A"):
            results.append(await experiment(
                ctl, "A: Move {x,y,z} @10Hz",
                lambda: send_move(ctl, {"x": v, "y": 0.0, "z": 0.0}, secs, 10.0), secs))
            await asyncio.sleep(1.0)

        if want("B"):
            results.append(await experiment(
                ctl, "B: Move {x,y,z} @25Hz",
                lambda: send_move(ctl, {"x": v, "y": 0.0, "z": 0.0}, secs, 25.0), secs))
            await asyncio.sleep(1.0)

        if want("C"):
            async def body_c():
                await ctl._request(SPORT_CMD_MCF["StaticWalk"], name="StaticWalk")
                await asyncio.sleep(0.6)
                await send_move(ctl, {"x": v, "y": 0.0, "z": 0.0}, secs, 10.0)
            results.append(await experiment(ctl, f"C: StaticWalk({SPORT_CMD_MCF['StaticWalk']}) then Move",
                                            body_c, secs))
            await asyncio.sleep(1.0)

        if want("D"):
            async def body_d():
                await ctl._request(SPORT_CMD_MCF["TrotRun"], name="TrotRun")
                await asyncio.sleep(0.6)
                await send_move(ctl, {"x": v, "y": 0.0, "z": 0.0}, secs, 10.0)
            results.append(await experiment(ctl, f"D: TrotRun({SPORT_CMD_MCF['TrotRun']}) then Move",
                                            body_d, secs))
            await asyncio.sleep(1.0)

        if want("E"):
            results.append(await experiment(
                ctl, "E: Move {velocity,yaw_speed}",
                lambda: send_move(ctl, {"velocity": v, "yaw_speed": 0.0}, secs, 10.0), secs))
            await asyncio.sleep(1.0)

        if want("F"):
            async def body_f():
                for speed in (0.2, 0.4, 0.6, 0.8):
                    await send_move(ctl, {"x": speed, "y": 0.0, "z": 0.0}, 0.8, 20.0)
            results.append(await experiment(ctl, "F: Move x ramp 0.2..0.8", body_f, secs + 1.5))
            await asyncio.sleep(1.0)

        say.banner("Results")
        for r in results:
            say.bullet(f"{r['name']:34s} vx_mean={r['vx_mean']:+.3f} "
                       f"vx_peak={r['vx_peak']:.3f}  dy={r['dy']}  {r['verdict']}")
        winners = [r["name"] for r in results if r["verdict"] == "MOVED"]
        if winners:
            say.line("")
            say.bullet(f"walking commands found: {winners}")
        else:
            say.line("")
            log.warning("none of the Move variants produced forward motion")

        await ctl.stop_move()
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"mode": mode, "baseline": base, "results": results},
                      fh, ensure_ascii=False, indent=2, default=str)
        log.info("results written to %s", args.json)
        return 0
    finally:
        await ctl.stop_move(quiet=True)
        await ctl.disconnect()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
