#!/usr/bin/env python3
"""
run_sequence.py -- drive the Go2 through a fixed motion sequence over WebRTC.

Sequence (the one requested for the first bring-up run):

    stand up  ->  walk forward  ->  stop
              ->  turn in place ->  stop
              ->  say hello

Everything is bounded, speed-limited and always ends with StopMove(), so the
dog cannot keep walking if something throws halfway through.

Usage (from inside WSL, repo root, myenv active):

    python -m go2_agent.run_sequence                  # AP mode, defaults
    python -m go2_agent.run_sequence --full-circle    # spin one full turn
    python -m go2_agent.run_sequence --dry-run        # no robot needed
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import math
import time
from typing import Any, Optional

from .go2_core import AP_ROBOT_IP, SIGNALING_PORT, Go2Controller, Go2Target, configure_logging
from .logging_setup import messages

log = configure_logging(name="go2.sequence")
say = messages(log)


# --------------------------------------------------------------------------
# preflight
# --------------------------------------------------------------------------

async def preflight(ip: str) -> bool:
    """Cheap reachability check before we build a peer connection.

    A failed ping is only a warning: some networks filter ICMP while still
    allowing the WebRTC signalling port.
    """
    proc = await asyncio.create_subprocess_exec(
        "ping", "-c", "1", "-W", "2", ip,
        stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
    )
    if await proc.wait() == 0:
        say.bullet(f"[ok]   ping {ip}")
    else:
        say.bullet(f"[warn] ping {ip} failed (ICMP may be filtered)")

    try:
        _, writer = await asyncio.wait_for(
            asyncio.open_connection(ip, SIGNALING_PORT), timeout=3.0
        )
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()
        say.bullet(f"[ok]   tcp {ip}:{SIGNALING_PORT} open (WebRTC signalling)")
        return True
    except Exception as exc:  # noqa: BLE001
        say.bullet(f"[FAIL] tcp {ip}:{SIGNALING_PORT} unreachable: {exc}")
        return False


# --------------------------------------------------------------------------
# telemetry recorder
# --------------------------------------------------------------------------

def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _vec(value: Any, idx: int) -> Optional[float]:
    if isinstance(value, (list, tuple)) and len(value) > idx:
        return _num(value[idx])
    return None


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _peak(vals: list[float]) -> float:
    return max((abs(v) for v in vals), default=0.0)


class Recorder:
    """Watches robot state while the sequence runs and reports what moved.

    Phases let the report say "the turn produced no yaw" instead of just
    dumping numbers -- that distinction is the whole point when a motion
    silently does nothing.
    """

    def __init__(self, ctl: Go2Controller) -> None:
        self.ctl = ctl
        self.samples: list[dict] = []
        self.phase = "setup"
        self.errors: list[int] = []
        self._task: Optional[asyncio.Task] = None

    async def _loop(self) -> None:
        while True:
            state = self.ctl.telemetry
            if state:
                err = state.get("error_code")
                if isinstance(err, int) and err not in self.errors:
                    self.errors.append(err)
                rpy = (state.get("imu_state") or {}).get("rpy")
                self.samples.append({
                    "t": time.time(),
                    "phase": self.phase,
                    "pos": state.get("position"),
                    "vel": state.get("velocity"),
                    "yaw_speed": _num(state.get("yaw_speed")),
                    "yaw_deg": (_num(rpy[2]) * 57.2958) if isinstance(rpy, (list, tuple)) and len(rpy) > 2 else None,
                    "height": _num(state.get("body_height")),
                    "mode": state.get("mode"),
                    "error_code": err,
                })
            await asyncio.sleep(0.05)

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    def begin(self, phase: str) -> None:
        self.phase = phase

    # -- analysis ---------------------------------------------------------

    def _phase(self, name: str) -> list[dict]:
        return [s for s in self.samples if s["phase"] == name]

    def _report_phase(self, name: str, expect: str) -> None:
        rows = self._phase(name)
        if not rows:
            say.bullet(f"{name:10s}: no samples")
            return

        ys = [r["yaw_speed"] for r in rows if r["yaw_speed"] is not None]
        vx = [v for v in (_vec(r["vel"], 0) for r in rows) if v is not None]
        vy = [v for v in (_vec(r["vel"], 1) for r in rows) if v is not None]

        p0, p1 = rows[0]["pos"], rows[-1]["pos"]
        dx = (_vec(p1, 0) - _vec(p0, 0)
              if _vec(p1, 0) is not None and _vec(p0, 0) is not None else None)
        dy = (_vec(p1, 1) - _vec(p0, 1)
              if _vec(p1, 1) is not None and _vec(p0, 1) is not None else None)

        span = rows[-1]["t"] - rows[0]["t"]
        say.bullet(f"{name:10s}: n={len(rows):4d}  over {span:4.1f}s  "
                   f"vx mean={_mean(vx):+.3f} peak={_peak(vx):.3f}  "
                   f"vy mean={_mean(vy):+.3f} peak={_peak(vy):.3f}  "
                   f"yaw_rate mean={_mean(ys):+.3f} peak={_peak(ys):.3f}")

        # Integrate the measured yaw rate as an independent check on the IMU.
        integrated_deg = None
        if len(ys) > 1 and span > 0:
            integrated_deg = math.degrees(_mean(ys) * span)
            say.bullet(f"{'':10s}  integrated yaw {integrated_deg:+.1f} deg")

        imu_deg = None
        yaws = [r["yaw_deg"] for r in rows if r["yaw_deg"] is not None]
        if len(yaws) >= 2:
            imu_deg = yaws[-1] - yaws[0]
            say.bullet(f"{'':10s}  imu yaw delta  {imu_deg:+.1f} deg")

        if dx is not None and dy is not None:
            say.bullet(f"{'':10s}  displacement   dx={dx:+.2f} m  dy={dy:+.2f} m")

        yaw_evidence = max(abs(_peak(ys)), abs(integrated_deg or 0.0),
                           abs(imu_deg or 0.0))
        verdict = {
            "forward": (_peak(vx) > 0.05 or (dx is not None and abs(dx) > 0.05)),
            "turn": (yaw_evidence > 0.10),
            "stop": (_peak(vx) < 0.15 and _peak(ys) < 0.30),
        }.get(expect)
        if verdict is False:
            say.bullet(f"{'':10s}  !! expected {expect}, but the robot did not "
                       f"respond as commanded")

    def report(self) -> None:
        if not self.samples:
            say.bullet("no telemetry received at all -- the state subscription "
                       "returned nothing")
            return

        first, last = self.samples[0], self.samples[-1]
        span = max(0.1, last["t"] - first["t"])
        say.bullet(f"telemetry samples : {len(self.samples)} "
                   f"({len(self.samples) / span:.1f} Hz)")

        if first["pos"] and last["pos"]:
            say.bullet(f"start position    : x={_vec(first['pos'], 0):+.2f}  "
                       f"y={_vec(first['pos'], 1):+.2f}")
            say.bullet(f"end position      : x={_vec(last['pos'], 0):+.2f}  "
                       f"y={_vec(last['pos'], 1):+.2f}")
            say.bullet(f"net displacement  : "
                       f"dx={_vec(last['pos'], 0) - _vec(first['pos'], 0):+.2f} m  "
                       f"dy={_vec(last['pos'], 1) - _vec(first['pos'], 1):+.2f} m")
        if last["height"]:
            say.bullet(f"body height       : {last['height']:.3f} m")
        say.bullet(f"robot mode codes  : "
                   f"{sorted({s['mode'] for s in self.samples if s['mode'] is not None})}")
        say.bullet(f"error codes seen  : {self.errors or 'none'}")

        say.line("")
        say.bullet("per-phase motion:")
        for name, expect in (("stand", "none"), ("forward", "forward"),
                             ("pause", "stop"), ("turn", "turn"),
                             ("pause2", "stop"), ("hello", "none")):
            self._report_phase(name, expect)


# --------------------------------------------------------------------------
# the sequence
# --------------------------------------------------------------------------

async def run_sequence(ctl: Go2Controller, args: argparse.Namespace) -> int:
    rec = Recorder(ctl)

    # Resolve the requested rotation into a concrete duration here rather than
    # in the CLI parser, so it holds however run_sequence is entered.
    if args.full_circle and args.turn_rate > 0:
        args.turn_time = 2 * math.pi / args.turn_rate
    turn_deg = args.turn_rate * args.turn_time * 180.0 / math.pi

    say.banner("Go2 WebRTC bridge -- motion sequence")
    say.bullet(f"mode      : {args.mode}"
               + (f"  ip={args.ip}" if args.mode == "sta" else f"  ip={AP_ROBOT_IP} (AP)"))
    say.bullet(f"forward   : {args.speed} m/s for {args.step}s")
    say.bullet(f"turn      : {args.turn_rate} rad/s for {args.turn_time:.2f}s  (~{turn_deg:.0f} deg)")
    say.bullet(f"pause     : {args.pause}s between steps")

    if not args.no_preflight and args.mode != "dry":
        say.step("Preflight network check")
        probe_ip = args.ip if args.mode == "sta" else AP_ROBOT_IP
        if not await preflight(probe_ip):
            say.line("")
            log.error("Signalling port is closed -- the dog is not reachable.")
            log.error("Check: is the PC joined to the Go2 hotspot (SSID 47243)?")
            return 2

    say.step("Connecting (WebRTC handshake + data-channel validation)")
    await ctl.connect()
    log.info("connection is up")

    mode = await ctl.ensure_normal_mode()
    say.bullet(f"motion mode at start: {mode}")

    # A motion mode like 'mcf' has its own api_id space, and a dog that was
    # damped (error_code 1001) is lying down and will ignore velocity commands
    # until it is standing. Stand up unconditionally unless told not to.
    rec.start()

    try:
        if not args.skip_stand:
            say.step("1/6  stand up")
            rec.begin("stand")
            await ctl.stand_up()
            await asyncio.sleep(args.stand_time)
            height = _num(ctl.telemetry.get("body_height"))
            if height is not None:
                say.bullet(f"body height after standing: {height:.3f} m")
                if height < 0.15:
                    log.warning("the dog still looks low (%.3f m) -- it may have "
                                "refused StandUp in this motion mode", height)

        say.step(f"2/6  walk forward at {args.speed} m/s")
        rec.begin("forward")
        await ctl.forward(speed=args.speed, seconds=args.step)

        say.step("3/6  stop")
        rec.begin("pause")
        await ctl.stop_move()
        await asyncio.sleep(args.pause)

        say.step(f"4/6  turn in place at {args.turn_rate} rad/s")
        rec.begin("turn")
        await ctl.turn_left(rate=args.turn_rate, seconds=args.turn_time)

        say.step("5/6  stop")
        rec.begin("pause2")
        await ctl.stop_move()
        await asyncio.sleep(args.pause)

        say.step("6/6  say hello")
        rec.begin("hello")
        await ctl.hello()
        await asyncio.sleep(2.5)

    except asyncio.CancelledError:
        log.warning("interrupted -- stopping the dog")
        await ctl.stop_move(quiet=True)
        raise
    except Exception as exc:  # noqa: BLE001
        log.error("sequence failed: %s: %s", type(exc).__name__, exc)
        await ctl.stop_move(quiet=True)
        raise
    finally:
        await rec.stop()

    say.banner("Sequence complete -- telemetry summary")
    rec.report()

    if args.end_action == "stand_down":
        say.step("ending: stand down")
        await ctl.stand_down()
        await asyncio.sleep(2.0)
    elif args.end_action == "damp":
        say.step("ending: damp (soft stop, motors release)")
        await ctl.damp()
    else:
        say.line("")
        say.bullet("ending: leaving the dog standing in place")

    return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run_sequence",
        description="Drive a Unitree Go2 over WebRTC: stand -> forward -> stop "
                    "-> turn -> stop -> hello.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", choices=["ap", "sta", "dry"], default="ap",
                   help="ap = dog's own hotspot (192.168.12.1), sta = shared router")
    p.add_argument("--ip", default=AP_ROBOT_IP, help="robot IP, used when --mode sta")
    p.add_argument("--serial", default=None, help="robot serial, alternative to --ip")
    p.add_argument("--aes-key", default=None,
                   help="per-device AES-128 key, only for new-firmware LAN handshakes")

    p.add_argument("--speed", type=float, default=0.3, help="forward speed, m/s")
    p.add_argument("--step", type=float, default=1.5, help="forward duration, s")
    p.add_argument("--turn-rate", type=float, default=1.0, help="yaw rate, rad/s")
    p.add_argument("--turn-time", type=float, default=2.5, help="yaw duration, s")
    p.add_argument("--pause", type=float, default=1.0, help="settle time between steps, s")
    p.add_argument("--stand-time", type=float, default=3.0,
                   help="wait after StandUp before walking, s")
    p.add_argument("--full-circle", action="store_true",
                   help="turn a full 2*pi instead of --turn-time")

    p.add_argument("--skip-stand", action="store_true",
                   help="do not send StandUp (dog is already standing)")
    p.add_argument("--end-action", choices=["stand", "stand_down", "damp"],
                   default="stand", help="what to do after the sequence")
    p.add_argument("--no-preflight", action="store_true", help="skip the ping/TCP check")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="debug logging, including the library's own output")
    p.add_argument("--dry-run", action="store_true",
                   help="print the plan and exit without touching the robot")
    return p.parse_args(argv)


async def amain(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    if args.verbose:
        rebuild_logging(verbose=True)

    if args.dry_run:
        args.mode = "dry"

    if args.mode == "dry":
        return await run_sequence(Go2Controller(Go2Target(mode="dry")), args)

    target = Go2Target(
        mode=args.mode,
        ip=args.ip if args.mode == "sta" else AP_ROBOT_IP,
        serial=args.serial,
        aes_key=args.aes_key,
    )
    ctl = Go2Controller(target)

    try:
        return await run_sequence(ctl, args)
    finally:
        say.step("closing WebRTC session")
        await ctl.disconnect()


def rebuild_logging(verbose: bool):
    """Switch the shared logging setup into verbose mode at runtime."""
    from . import logging_setup
    logging_setup.configure_logging(verbose=verbose)
    logging.getLogger().setLevel(logging.DEBUG if verbose else logging.INFO)


def main() -> int:
    try:
        return asyncio.run(amain())
    except KeyboardInterrupt:
        log.warning("interrupted by user")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
