#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
act.py -- Go2 单动作调试器（精简输出）。

用法示例：
    # 看有哪些动作
    ./myenv/bin/python act.py --list

    # dry-run，只打印将要发什么指令
    ./myenv/bin/python act.py --dry-run walk_forward stand_up hello

    # 真机跑几个动作，指定参数
    ./myenv/bin/python act.py --distance 0.5 --speed 0.3 walk_forward turn_left spin stop

    # 单动作带独立参数（JSON）
    ./myenv/bin/python act.py --params '{"degrees": 90, "rate": 1.0}' turn_left

    # 跑一整组
    ./myenv/bin/python act.py --group locomotion

    # 危险动作（必须显式开启，且默认要交互确认）
    ./myenv/bin/python act.py --with-dangerous backflip
    ./myenv/bin/python act.py --with-dangerous --yes backflip

输出格式（每行一条动作）：
    [OK  ] walk_forward  0.6m/0.3m/s  ok=1  0.84s  dx=0.58 dy=0.01 h=0.31
    [FAIL] backflip      wait=5.0     ok=0  0.01s  error=refused: need confirm
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import time
from typing import Any

from go2_agent.actions import ACTIONS, list_actions, run_action
from go2_agent.go2_core import AP_ROBOT_IP, Go2Controller, Go2Target, configure_logging
from go2_agent.logging_setup import messages

log = configure_logging(name="go2.act")
say = messages(log)

# 危险动作清单：只有这些需要 --with-dangerous 才允许执行
DANGEROUS = {"left_flip", "right_flip", "backflip", "front_jump", "front_pounce"}

# 分组 -> 动作名列表（按你原来脚本里的分组整理）
GROUPS: dict[str, list[str]] = {
    "posture": [
        "damp", "stand_up", "balance_stand", "ensure_standing",
        "stand_down", "recovery_stand",
    ],
    "locomotion": [
        "walk_forward", "walk_backward", "strafe", "turn_left", "turn_right",
        "turn", "spin", "move_velocity", "stop",
    ],
    "tricks": [
        "hello", "stretch", "content", "heart", "wiggle_hips",
        "moonwalk", "dance", "handstand",
    ],
    "compound": ["face_direction", "walk_square", "patrol", "demo_show"],
    "dangerous": sorted(DANGEROUS),
}

# 每个动作的默认参数（没在命令行给就用这里）
DEFAULTS: dict[str, dict[str, Any]] = {
    "damp": {"wait": 2.0},
    "stand_up": {"wait": 3.0, "settle": 1.0},
    "balance_stand": {"wait": 2.0},
    "ensure_standing": {"wait": 3.0},
    "stand_down": {"wait": 3.0},
    "recovery_stand": {"wait": 5.0},
    "walk_forward": {"distance": 0.6, "speed": 0.3},
    "walk_backward": {"distance": 0.6, "speed": 0.3},
    "strafe": {"distance": 0.6, "direction": "left", "speed": 0.25},
    "turn_left": {"degrees": 90.0, "rate": 1.0},
    "turn_right": {"degrees": 90.0, "rate": 1.0},
    "turn": {"degrees": -45.0, "rate": 1.0},
    "spin": {"turns": 1.0, "rate": 1.0},
    "move_velocity": {"vx": 0.2, "vy": 0.0, "vyaw": 0.0, "seconds": 1.5},
    "stop": {},
    "hello": {"wait": 2.5},
    "stretch": {"wait": 3.0},
    "content": {"wait": 3.0},
    "heart": {"wait": 3.0},
    "wiggle_hips": {"wait": 3.0},
    "moonwalk": {"wait": 4.0},
    "dance": {"which": 1, "wait": 6.0},
    "handstand": {"enable": True, "wait": 3.0},
    "face_direction": {"degrees": 90.0},
    "walk_square": {"side": 0.4, "speed": 0.25, "turns": "left"},
    "patrol": {"legs": [{"forward": 0.4}, {"turn": 90},
                        {"forward": 0.4}, {"turn": -90},
                        {"action": "hello", "params": {}}],
               "speed": 0.25},
    "demo_show": {"forward": 0.4, "spin_turns": 1.0, "speed": 0.3},
    "left_flip": {"wait": 5.0},
    "right_flip": {"wait": 5.0},
    "backflip": {"wait": 5.0},
    "front_jump": {"wait": 5.0},
    "front_pounce": {"wait": 5.0},
}

# 命令行里给 --distance / --speed 时，会覆盖这些动作的参数
DISTANCE_KEYS = {
    "walk_forward": "distance",
    "walk_backward": "distance",
    "strafe": "distance",
}


def brief_params(action: str, params: dict) -> str:
    """把参数压成一行短字符串，便于对齐打印。"""
    if not params:
        return "-"
    parts = []
    for k, v in params.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:g}")
        elif isinstance(v, (list, dict)):
            parts.append(f"{k}=<{type(v).__name__}>")
        else:
            parts.append(f"{k}={v}")
    return " ".join(parts)


def brief_measured(m: dict | None) -> str:
    """从实测遥测里挑几个关键字段打印，避免刷屏。"""
    if not m:
        return ""
    keep = ("dx", "dy", "dz", "dyaw", "yaw", "height",
            "body_height", "duration", "elapsed", "error_code")
    out = []
    for k in keep:
        if k in m:
            v = m[k]
            if isinstance(v, float):
                out.append(f"{k}={v:.2f}")
            else:
                out.append(f"{k}={v}")
    return "  ".join(out)


async def run_one(
    go2: Go2Controller,
    action: str,
    params: dict,
    *,
    confirm,
    pause: float,
) -> bool:
    """执行一个动作，打印一行结果。返回是否成功。"""
    label = f"[{action:<14}]"
    t0 = time.monotonic()
    try:
        res = await run_action(go2, action, dict(params), confirm=confirm)
    except Exception as e:
        elapsed = time.monotonic() - t0
        print(f"[FAIL] {action:<14} {brief_params(action, params):<28} "
              f"ok=0  {elapsed:.2f}s  error=exception: {e}")
        return False
    elapsed = time.monotonic() - t0

    status = "OK  " if res.ok else "FAIL"
    tail = ""
    if not res.ok and res.error:
        tail = f"  error={res.error}"
    else:
        meas = brief_measured(res.measured)
        if meas:
            tail = f"  {meas}"
    print(f"[{status}] {action:<14} {brief_params(action, params):<28} "
          f"ok={int(res.ok)}  {elapsed:.2f}s{tail}")

    if pause > 0:
        await asyncio.sleep(pause)
    return res.ok


async def main() -> int:
    ap = argparse.ArgumentParser(
        description="Go2 单动作调试器（精简输出）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例：\n"
               "  act.py --list\n"
               "  act.py --dry-run stand_up hello\n"
               "  act.py --distance 0.5 walk_forward turn_left\n"
               "  act.py --params '{\"degrees\": 90}' turn_left\n"
               "  act.py --group locomotion\n"
               "  act.py --with-dangerous --yes backflip\n",
    )
    ap.add_argument("actions", nargs="*", help="要执行的动作名（可多个）")
    ap.add_argument("--group", help="按分组执行：posture,locomotion,tricks,compound,dangerous")
    ap.add_argument("--list", action="store_true", help="列出所有动作后退出")
    ap.add_argument("--params", default=None,
                    help="给这批动作使用的 JSON 参数（会覆盖 --distance/--speed）")
    ap.add_argument("--distance", type=float, default=None, help="覆盖直线距离 (m)")
    ap.add_argument("--speed", type=float, default=None, help="覆盖直线速度 (m/s)")
    ap.add_argument("--pause", type=float, default=0.5, help="动作之间的间隔 (s)")
    ap.add_argument("--mode", choices=["ap", "sta", "dry"], default="ap")
    ap.add_argument("--ip", default=AP_ROBOT_IP)
    ap.add_argument("--dry-run", action="store_true", help="不连机器人，只打印")
    ap.add_argument("--with-dangerous", action="store_true",
                    help="允许执行危险动作（否则危险动作被拒）")
    ap.add_argument("--yes", action="store_true",
                    help="危险动作不再交互确认（需配合 --with-dangerous）")
    args = ap.parse_args()

    # -- --list ----------------------------------------------------------
    if args.list:
        all_names = sorted(ACTIONS.keys())
        print(f"共 {len(all_names)} 个动作：")
        for name in all_names:
            tag = " *危险*" if name in DANGEROUS else ""
            print(f"  {name:<14}{tag}")
        print("\n分组：")
        for g, names in GROUPS.items():
            print(f"  {g:<11} {', '.join(names)}")
        return 0

    # -- 组装动作列表 ----------------------------------------------------
    actions: list[str] = []
    if args.group:
        if args.group not in GROUPS:
            print(f"未知分组：{args.group}（可选：{', '.join(GROUPS)}）", file=sys.stderr)
            return 2
        actions.extend(GROUPS[args.group])
    actions.extend(args.actions)

    if not actions:
        print("没有指定动作。用 --list 查看所有动作，或看 --help。", file=sys.stderr)
        return 2

    # 去重但保持顺序
    seen = set()
    actions = [a for a in actions if not (a in seen or seen.add(a))]

    # 未知动作直接报错
    unknown = [a for a in actions if a not in ACTIONS]
    if unknown:
        print(f"未知动作：{unknown}", file=sys.stderr)
        print(f"可用动作：{', '.join(sorted(ACTIONS.keys()))}", file=sys.stderr)
        return 2

    # 危险动作：没开 --with-dangerous 就拒绝
    blocked = [a for a in actions if a in DANGEROUS and not args.with_dangerous]
    if blocked:
        print(f"拒绝执行危险动作 {blocked}（需要 --with-dangerous）", file=sys.stderr)
        return 3

    # -- 计算每个动作的参数 ---------------------------------------------
    cli_overrides: dict[str, Any] = {}
    if args.params:
        try:
            cli_overrides = json.loads(args.params)
        except json.JSONDecodeError as e:
            print(f"--params 不是合法 JSON：{e}", file=sys.stderr)
            return 2

    def build_params(action: str) -> dict:
        p = dict(DEFAULTS.get(action, {}))
        # 应用 --distance / --speed
        if args.distance is not None and action in DISTANCE_KEYS:
            p[DISTANCE_KEYS[action]] = args.distance
        if args.speed is not None and action in ("walk_forward", "walk_backward", "strafe"):
            p["speed"] = args.speed
        # 应用 --params（优先级最高）
        p.update(cli_overrides)
        return p

    mode = "dry" if args.dry_run else args.mode

    # -- 确认回调 --------------------------------------------------------
    async def confirm(spec: Any, params: dict) -> bool:
        if args.yes:
            log.warning("自动确认危险动作 %s", spec.name)
            return True
        print(f"危险动作 {spec.name}：{spec.description}  参数={params}")
        print("请确认周围 2 米内无人无物。")
        try:
            ans = await asyncio.to_thread(input, "输入 yes 执行，其它取消: ")
        except (EOFError, KeyboardInterrupt):
            return False
        return ans.strip().lower() in ("yes", "y")

    # -- 执行 ------------------------------------------------------------
    go2 = Go2Controller(Go2Target(mode=mode,
                                  ip=args.ip if mode == "sta" else AP_ROBOT_IP))
    ok_count = 0
    fail_count = 0
    try:
        if mode != "dry":
            print(f"连接机器狗... (mode={mode})")
            await go2.connect(timeout=25.0)

        for action in actions:
            params = build_params(action)
            # dry-run 模式：只打印，不真跑
            if mode == "dry":
                print(f"[DRY ] {action:<14} {brief_params(action, params)}")
                continue
            ok = await run_one(go2, action, params,
                               confirm=confirm, pause=args.pause)
            ok_count += int(ok)
            fail_count += int(not ok)

    finally:
        with contextlib.suppress(Exception):
            await go2.stop_move(quiet=True)
        if mode != "dry":
            with contextlib.suppress(Exception):
                await go2.disconnect()

    if mode != "dry":
        print(f"\n合计 {len(actions)} 个动作：OK {ok_count}，FAIL {fail_count}")
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        print("\n用户中断")
        sys.exit(130)