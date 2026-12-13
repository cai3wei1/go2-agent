#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
watch_ranges.py  （在 WSL 里运行）

观察遥测里的 range_obstacle（四向障碍距离）是否真的会随障碍物变化。

为什么不自己连狗：机器人只允许一条 WebRTC 会话，而 `robot_driver` 服务
已经占着它了。再连一次会被狗拒绝，还会把现有会话搅坏。所以这里通过驱动
服务的 /status 接口采样 —— 这是个只读接口，不碰会话。

只看不动：不发送任何运动指令。

    ./myenv/bin/python watch_ranges.py --seconds 60
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any

# 需要重点观察的字段。range_obstacle 是主角，其余作为参照。
WATCH = ("range_obstacle", "foot_force", "body_height", "error_code", "gait_type")


def fetch_status(url: str, timeout: float = 5.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fmt(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(
            f"{v:>6}" if isinstance(v, (int, float)) and not isinstance(v, bool)
            else str(v) for v in value) + "]"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def main() -> int:
    ap = argparse.ArgumentParser(description="观察 range_obstacle 是否随障碍变化")
    ap.add_argument("--url", default="http://127.0.0.1:8800/status")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--hz", type=float, default=4.0)
    args = ap.parse_args()

    # 先确认驱动在线
    try:
        first = fetch_status(args.url)
    except Exception as exc:  # noqa: BLE001
        print(f"无法访问驱动服务 {args.url}: {exc}", flush=True)
        print("请先确认 robot_driver 在跑： pgrep -af apps/driver/robot_driver.py",
              flush=True)
        return 2

    link = (first.get("link") or {}).get("state")
    print("=" * 74, flush=True)
    print(f"  观察遥测字段   链路状态: {link}", flush=True)
    print("  请在狗周围活动：正前方 / 左侧 / 右侧 / 后方，或放个物体", flush=True)
    print("=" * 74, flush=True)

    if link != "connected":
        print(f"⚠ 链路状态是 {link}，先让驱动连上狗再测。", flush=True)
        return 3

    print(f"\n  {'t':>5}  " + "  ".join(f"{k:>26}" for k in WATCH), flush=True)
    print("-" * 74, flush=True)

    seen: dict[str, set] = {k: set() for k in WATCH}
    samples = 0
    errors = 0
    t0 = time.monotonic()
    last_print = -1.0
    interval = 1.0 / max(0.5, args.hz)

    try:
        while time.monotonic() - t0 < args.seconds:
            try:
                st = fetch_status(args.url)
            except Exception:  # noqa: BLE001
                errors += 1
                await_sleep(interval)
                continue

            tele = st.get("telemetry") or {}
            samples += 1
            for k in WATCH:
                v = tele.get(k)
                if isinstance(v, (list, tuple)):
                    v = tuple(v)
                seen[k].add(v)

            now = time.monotonic() - t0
            if now - last_print >= 0.5:
                last_print = now
                row = "  ".join(f"{fmt(tele.get(k)):>26}" for k in WATCH)
                print(f"  {now:5.1f}  {row}", flush=True)
            await_sleep(interval)
    except KeyboardInterrupt:
        print("\n用户中断。", flush=True)

    elapsed = time.monotonic() - t0
    print()
    print("=" * 74, flush=True)
    print(f"  采样 {samples} 次（失败 {errors}），历时 {elapsed:.0f}s", flush=True)
    print("=" * 74, flush=True)
    for k in WATCH:
        vals = seen[k]
        print(f"\n{k}: 出现过 {len(vals)} 种不同取值", flush=True)
        for v in sorted(vals, key=str)[:12]:
            print(f"    {fmt(v)}", flush=True)
        if len(vals) == 1:
            print("    ⚠ 全程只有一个取值 —— 该字段很可能不随障碍变化", flush=True)

    ro = seen.get("range_obstacle", set())
    print()
    if len(ro) > 1:
        print("结论：range_obstacle 会变化 → 可作为避障判断依据。", flush=True)
        print("      下一步：确定 4 个数值分别对应哪个方向。", flush=True)
    elif ro == {(0, 0, 0, 0)}:
        print("结论：range_obstacle 恒为 [0,0,0,0] → 本固件不提供该数据。", flush=True)
        print("      不能用作避障依据，需要换数据源（激光雷达 / 视觉）。", flush=True)
    else:
        print(f"结论：range_obstacle 只有 {ro} 一种取值，需人工判断含义。",
              flush=True)
    return 0


def await_sleep(seconds: float) -> None:
    time.sleep(seconds)


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        sys.exit(main())
