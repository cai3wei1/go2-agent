#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
walk_frame_test.py -- is the odometry position frame aligned with the robot's body?

The symptom: `walk_forward` reports a large sideways `dy` and almost no forward
`dx`, while the *velocity* vector in the same frames shows vx > 0 (forward).
Two observations contradict each other, which means at least one of the two
frames is not the body frame.

The test separates the two explanations cleanly:

  Leg A: face the current heading, walk forward, record (dx, dy).
  Leg B: turn 90 degrees, walk forward again, record (dx, dy).

  * If the displacement direction is the SAME in both legs, the odometry
    position is reported in a fixed world frame and the yaw rotation is applied
    correctly -- the "sideways" reading is then a frame mismatch, not a gait
    fault.
  * If the displacement direction ROTATES with the body, then `position` really
    is body-relative and a large dy means the robot genuinely walks sideways,
    which is a hardware/gait problem.

It also records velocity alongside, so the two frames can be compared directly.

    ./myenv/bin/python walk_frame_test.py --distance 0.6
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from go2_agent.go2_core import Go2Controller, Go2Target, configure_logging  # noqa: E402

log = configure_logging(name="go2.walktest")
OUT = Path("/tmp/walk_frame_result.json")


def vec(state: dict[str, Any], key: str) -> Optional[list[float]]:
    v = state.get(key)
    if isinstance(v, (list, tuple)) and len(v) >= 2:
        return [float(x) for x in v[:3]] if len(v) >= 3 else [float(x) for x in v]
    return None


def yaw_deg(state: dict[str, Any]) -> Optional[float]:
    imu = state.get("imu_state") or {}
    rpy = imu.get("rpy")
    if isinstance(rpy, (list, tuple)) and len(rpy) >= 3:
        return math.degrees(float(rpy[2]))
    return None


class Sampler:
    """Collects samples while an action runs, so averages are not one-off reads."""

    def __init__(self, ctl: Go2Controller, hz: float = 20.0) -> None:
        self.ctl = ctl
        self.hz = hz
        self.samples: list[dict[str, Any]] = []
        self._task: Optional[asyncio.Task] = None

    async def _loop(self) -> None:
        while True:
            s = self.ctl.telemetry
            if s:
                self.samples.append({
                    "pos": vec(s, "position"),
                    "vel": vec(s, "velocity"),
                    "yaw": yaw_deg(s),
                })
            await asyncio.sleep(1.0 / self.hz)

    async def __aenter__(self) -> "Sampler":
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {"n": 0}
        first, last = self.samples[0], self.samples[-1]
        dx = dy = None
        if first["pos"] and last["pos"]:
            dx = round(last["pos"][0] - first["pos"][0], 3)
            dy = round(last["pos"][1] - first["pos"][1], 3)
        yaws = [s["yaw"] for s in self.samples if s["yaw"] is not None]
        vx = [s["vel"][0] for s in self.samples if s["vel"]]
        vy = [s["vel"][1] for s in self.samples if s["vel"]]
        out = {
            "n": len(self.samples),
            "dx": dx,
            "dy": dy,
            "yaw_start": round(yaws[0], 1) if yaws else None,
            "yaw_end": round(yaws[-1], 1) if yaws else None,
            "vx_mean": round(sum(vx) / len(vx), 4) if vx else None,
            "vy_mean": round(sum(vy) / len(vy), 4) if vy else None,
        }
        if dx is not None and dy is not None:
            out["moved"] = round(math.hypot(dx, dy), 3)
            out["pos_angle_deg"] = round(math.degrees(math.atan2(dy, dx)), 1)
        if out["vx_mean"] is not None and out["vy_mean"] is not None:
            out["vel_angle_deg"] = round(
                math.degrees(math.atan2(out["vy_mean"], out["vx_mean"])), 1)
        return out


async def leg(ctl: Go2Controller, label: str, distance: float,
              speed: float) -> dict[str, Any]:
    print(f"\n--- {label} ---", flush=True)
    async with Sampler(ctl) as sampler:
        t0 = time.monotonic()
        await ctl.forward(speed=speed, seconds=distance / max(0.05, speed))
        await ctl.stop_move()
    await asyncio.sleep(0.6)
    s = sampler.summary()
    print(f"  dx={s.get('dx')}  dy={s.get('dy')}  moved={s.get('moved')}", flush=True)
    print(f"  position-frame direction : {s.get('pos_angle_deg')} deg", flush=True)
    print(f"  velocity-frame direction : {s.get('vel_angle_deg')} deg", flush=True)
    print(f"  yaw {s.get('yaw_start')} -> {s.get('yaw_end')} deg", flush=True)
    return s


async def turn(ctl: Go2Controller, degrees: float, rate: float = 1.0) -> None:
    seconds = abs(math.radians(degrees)) / rate
    if degrees >= 0:
        await ctl.turn_left(rate=rate, seconds=seconds)
    else:
        await ctl.turn_right(rate=rate, seconds=seconds)
    await ctl.stop_move()
    await asyncio.sleep(1.0)


async def main() -> int:
    ap = argparse.ArgumentParser(description="判断里程计坐标系是否与机体一致")
    ap.add_argument("--distance", type=float, default=0.6)
    ap.add_argument("--speed", type=float, default=0.3)
    ap.add_argument("--turn", type=float, default=90.0, help="两腿之间转多少度")
    args = ap.parse_args()

    ctl = Go2Controller(Go2Target(mode="ap"))
    results: dict[str, Any] = {"args": vars(args)}

    print("=" * 70, flush=True)
    print("  判断：里程计 position 是机体坐标系还是固定世界坐标系", flush=True)
    print("  前提：狗周围留出 1.5 米空间，它会动两次、转一次", flush=True)
    print("=" * 70, flush=True)

    try:
        print("  连接中（最多 40 秒）...", flush=True)
        await asyncio.wait_for(ctl.connect(timeout=30.0, attempts=1), timeout=45.0)
        print("  已连接", flush=True)
    except asyncio.TimeoutError:
        print("连接超时：40 秒内未完成握手。", flush=True)
        print("原因通常是狗还占着上一个会话（刚断开需要约 30-60 秒释放），", flush=True)
        print("或信令被限流（429）。等一会儿重跑即可。", flush=True)
        with contextlib.suppress(Exception):
            await ctl.disconnect()
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"连接失败: {type(exc).__name__}: {exc}", flush=True)
        with contextlib.suppress(Exception):
            await ctl.disconnect()
        return 2

    print(f"  link={ctl.link_state} channel_open={ctl.channel_open} "
          f"telemetry_keys={len(ctl.telemetry)}", flush=True)

    try:
        h = ctl.telemetry.get("body_height")
        print(f"\n初始 body_height={h}", flush=True)
        if not isinstance(h, (int, float)) or h < 0.15:
            print("狗没站着，先站起 ...", flush=True)
            await ctl.stand_up()
            await asyncio.sleep(4.0)

        results["yaw0"] = yaw_deg(ctl.telemetry)
        print(f"初始朝向 yaw = {results['yaw0']}", flush=True)

        results["leg_a"] = await leg(ctl, "A 腿：当前朝向直走", args.distance, args.speed)

        print(f"\n--- 转身 {args.turn} 度 ---", flush=True)
        await turn(ctl, args.turn)
        results["yaw_after_turn"] = yaw_deg(ctl.telemetry)
        print(f"  转后朝向 yaw = {results['yaw_after_turn']}", flush=True)

        results["leg_b"] = await leg(ctl, "B 腿：转身后直走", args.distance, args.speed)

    finally:
        with contextlib.suppress(Exception):
            await ctl.stop_move(quiet=True)
        with contextlib.suppress(Exception):
            await ctl.disconnect()

    # ---- verdict ----
    a, b = results.get("leg_a", {}), results.get("leg_b", {})
    print("\n" + "=" * 70, flush=True)
    print("  判定", flush=True)
    print("=" * 70, flush=True)
    verdict = "insufficient data"
    if a.get("pos_angle_deg") is not None and b.get("pos_angle_deg") is not None:
        pa, pb = a["pos_angle_deg"], b["pos_angle_deg"]
        delta = (pb - pa + 180) % 360 - 180
        va, vb = a.get("vel_angle_deg"), b.get("vel_angle_deg")
        vdelta = None
        if va is not None and vb is not None:
            vdelta = (vb - va + 180) % 360 - 180

        print(f"  位置位移方向: A={pa}°  B={pb}°  变化={delta:+.1f}°", flush=True)
        if vdelta is not None:
            print(f"  速度方向    : A={va}°  B={vb}°  变化={vdelta:+.1f}°", flush=True)
        print(flush=True)

        if abs(delta) < 30:
            verdict = ("position 是固定世界坐标系（转身后位移方向没变）—— "
                       "侧移读数是坐标系错位，不是狗真的横着走")
            print("  => position 是【固定世界坐标系】。", flush=True)
            print("     位移方向几乎不变，说明它不随机体旋转。", flush=True)
            print("     所谓'侧移'是坐标系错位造成的读数，不是步态故障。", flush=True)
        elif abs(abs(delta) - abs(args.turn)) < 40:
            verdict = ("position 随机体旋转（是机体系）—— 那 dy 大就是真的横着走了")
            print("  => position 是【机体坐标系】。", flush=True)
            print("     位移方向跟着转身一起转了，说明 dy 大是真实的横向滑移。", flush=True)
            print("     这属于步态/打滑问题，需要另想办法。", flush=True)
        else:
            print(f"  => 方向变化 {delta:+.1f}° 与转身 {args.turn}° 都对不上，", flush=True)
            print("     可能是打滑或里程计漂移。", flush=True)
        results["pos_angle_delta"] = round(delta, 1)
        results["vel_angle_delta"] = round(vdelta, 1) if vdelta is not None else None

    results["verdict"] = verdict
    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完整数据写入 {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        sys.exit(asyncio.run(main()))
