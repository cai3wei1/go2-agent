#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_actions.py -- 一次连接，按顺序验证指定的一组动作。

目的：人看着判断对错，所以每个动作之间会停顿，并明确打印"现在该看到什么"。
一次只连一次会话，避免反复连接触发狗的信令限流（HTTP 429）。

    python verify_actions.py turn_left turn_right walk_backward
    python verify_actions.py walk_forward --set distance=0.5 --set speed=0.3
    python verify_actions.py --list          # 看可用动作

每个动作执行完会打印实测数据（位移 / 耗时 / 机体高度 / error_code）；
但"动作对不对"要靠你看，实测数据只是佐证。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import time
from typing import Any, Optional

from go2_agent.actions import ACTIONS, ActionResult, list_actions, run_action
from go2_agent.go2_core import AP_ROBOT_IP, Go2Controller, Go2Target, configure_logging
from go2_agent.logging_setup import ask, console_print, messages, set_shutdown_hook

log = configure_logging(name="go2.verify")
say = messages(log)

# 每个动作跑之前，告诉用户"接下来该看到什么"
EXPECTED = {
    "turn_left": "原地逆时针（向左）转，身体位置基本不动",
    "turn_right": "原地顺时针（向右）转，身体位置基本不动",
    "turn": "原地转向；degrees 为正=左转，负=右转",
    "spin": "原地连续转圈（turns=1.0 是整圈 360°）",
    "walk_forward": "朝着狗头朝的方向直着往前走",
    "walk_backward": "朝着屁股方向倒退，身体不要转向",
    "strafe": "保持朝向不变，横向平移（左侧或右侧）",
    "stand_up": "从趴下站起来，四条腿撑起身体",
    "stand_down": "趴下，肚子贴近地面，电机仍使能",
    "balance_stand": "站姿调整得更稳，身体略微下沉",
    "damp": "电机卸力，狗会趴倒在地上（软）",
    "recovery_stand": "从异常姿态自己爬起来站好",
    "hello": "抬起一只前腿做挥手动作",
    "stretch": "前后伸展身体，像伸懒腰",
    "content": "撒娇/卖萌动作",
    "heart": "用前腿比心",
    "wiggle_hips": "扭动屁股",
    "dance": "跳一段舞",
    "moonwalk": "太空步（往后滑着走）",
    "handstand": "前腿离地、靠后腿支撑的倒立姿态",
    "stop": "立刻停住，保持站姿",
}


def _coerce(raw: str) -> Any:
    text = raw.strip()
    low = text.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    if text[:1] in "[{":
        with contextlib.suppress(json.JSONDecodeError):
            return json.loads(text)
    return text


def parse_sets(pairs: Optional[list[str]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--set 需要 K=V 形式，收到 {pair!r}")
        k, v = pair.split("=", 1)
        out[k.strip()] = _coerce(v)
    return out


async def confirm_dangerous(spec: Any, params: dict) -> bool:
    console_print("")
    console_print("  " + "!" * 58)
    console_print(f"  ！危险动作 {spec.name}：{spec.description}")
    console_print(f"  ！参数：{params}")
    console_print("  ！确认周围 2 米内无人无物。")
    console_print("  " + "!" * 58)
    answer = ask("  输入 yes 执行，其它取消：").strip().lower()
    return answer in ("yes", "y", "是")


def show(res: ActionResult) -> None:
    console_print("")
    console_print("  " + "-" * 58)
    console_print(f"  ✅ {res.action} 完成" if res.ok else f"  ❌ {res.action} 失败")
    if res.message:
        console_print(f"     {res.message}")
    if res.error:
        console_print(f"     错误：{res.error}")
    if res.measured:
        for key in ("distance_moved", "dx", "dy", "duration_s",
                    "body_height", "error_code", "requested_distance",
                    "requested_degrees", "side"):
            if res.measured.get(key) is not None:
                console_print(f"     {key:20s} = {res.measured[key]}")
    console_print("  " + "-" * 58)


async def main() -> int:
    ap = argparse.ArgumentParser(
        description="一次连接，按顺序验证一组动作",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="例子：\n"
               "  python verify_actions.py turn_left turn_right walk_backward\n"
               "  python verify_actions.py walk_forward --set distance=0.5\n",
    )
    ap.add_argument("actions", nargs="*", help="要依次验证的动作名")
    ap.add_argument("--set", action="append", metavar="K=V",
                    help="给所有动作传的参数（重复可用）")
    ap.add_argument("--pause", type=float, default=1.5,
                    help="动作之间的停顿秒数，给你观察和缓冲")
    ap.add_argument("--enter", action="store_true",
                    help="每个动作之间按回车才继续（看得更仔细）")
    ap.add_argument("--list", action="store_true", help="列出可用动作后退出")
    ap.add_argument("--yes", action="store_true", help="危险动作不再确认")
    ap.add_argument("--dry-run", action="store_true", help="不连机器人")
    ap.add_argument("--mode", choices=["ap", "sta"], default="ap")
    ap.add_argument("--ip", default=AP_ROBOT_IP)
    args = ap.parse_args()

    if args.list or not args.actions:
        console_print("")
        console_print("可用动作：")
        for name in list_actions():
            flag = "  [危险]" if ACTIONS[name].dangerous else ""
            console_print(f"  {name}{flag}")
        console_print("")
        return 0 if args.list else 2

    unknown = [a for a in args.actions if a not in ACTIONS]
    if unknown:
        console_print(f"未知动作：{unknown}")
        console_print(f"可用：{', '.join(list_actions())}")
        return 2

    mode = "dry" if args.dry_run else args.mode
    go2 = Go2Controller(Go2Target(mode=mode,
                                  ip=args.ip if mode == "sta" else AP_ROBOT_IP))
    common = parse_sets(args.set)

    # Release the robot's single WebRTC slot even if this process is killed.
    # A stale session makes every following handshake fail for ~1 minute and
    # looks like a broken robot, so cleaning up is not optional.
    def _release() -> None:
        if go2.conn is None:
            return
        try:
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(go2.disconnect())
            finally:
                loop.close()
        except Exception:  # noqa: BLE001
            pass

    set_shutdown_hook(_release)

    results: list[ActionResult] = []
    try:
        if mode != "dry":
            console_print("")
            console_print("  连接机器狗 ...")
            await go2.connect(timeout=25.0)
            mode_name, _ = await go2.get_motion_mode()
            console_print(f"  已连接（运动模式 {mode_name!r}，"
                          f"body_height={go2.telemetry.get('body_height')}）")

        console_print("")
        console_print("=" * 62)
        console_print(f"  将依次验证 {len(args.actions)} 个动作：")
        for i, name in enumerate(args.actions, 1):
            console_print(f"    {i}. {name}  —  {ACTIONS[name].description}")
        console_print(f"  统一参数：{common or '（各自默认值）'}")
        console_print("=" * 62)

        for i, name in enumerate(args.actions, 1):
            spec = ACTIONS[name]
            params = dict(common)

            console_print("")
            console_print("=" * 62)
            console_print(f"  [{i}/{len(args.actions)}] {name}")
            console_print(f"  应当看到：{EXPECTED.get(name, spec.description)}")
            console_print(f"  参数：{params or '默认值'}")
            console_print("=" * 62)

            if args.enter and i > 1:
                ask("  准备好后按回车执行 ...")

            # 链路体检：掉了先重连，避免静默不动作
            if mode != "dry" and not go2.is_alive:
                console_print("  ！链路已断开，正在重连 ...")
                if not await go2.reconnect(attempts=3, delay=8.0):
                    console_print("  ！重连失败，跳过剩余动作")
                    break

            async def confirm(s: Any, p: dict) -> bool:
                return True if args.yes else await confirm_dangerous(s, p)

            try:
                res = await run_action(go2, name, params, confirm=confirm)
            except Exception as exc:  # noqa: BLE001
                res = ActionResult(action=name, ok=False,
                                   error=f"{type(exc).__name__}: {exc}")
            show(res)
            results.append(res)

            if i < len(args.actions):
                pause = args.pause
                if mode != "dry" and pause > 0:
                    console_print(f"  （等待 {pause:.1f}s 后继续）")
                    await asyncio.sleep(pause)
                if not args.enter and mode != "dry":
                    # 给用户观察时间，同时充当信令冷却
                    await asyncio.sleep(0.1)

    finally:
        console_print("")
        console_print("  收尾：确保机器狗已停止 ...")
        if go2.channel_open:
            with contextlib.suppress(Exception):
                await go2.stop_move(quiet=True)
        if mode != "dry":
            with contextlib.suppress(Exception):
                await go2.disconnect()

    if results:
        console_print("")
        console_print("=" * 62)
        console_print("  汇总（成功与否以你的观察为准，这里只是遥测）")
        console_print("=" * 62)
        for res in results:
            m = res.measured or {}
            bits = []
            for k in ("distance_moved", "dx", "dy", "duration_s", "body_height"):
                if m.get(k) is not None:
                    bits.append(f"{k}={m[k]}")
            mark = "ok  " if res.ok else "FAIL"
            console_print(f"  [{mark}] {res.action:16s} {', '.join(bits)}")
        ok = sum(1 for r in results if r.ok)
        console_print(f"  {ok}/{len(results)} 个动作返回成功")
        console_print("")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        console_print("")
        console_print("  用户中断。")
        sys.exit(130)
