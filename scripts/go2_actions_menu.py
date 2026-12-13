#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
go2_actions_menu.py -- 交互式菜单，自己挑着跑，逐个检查机器狗动作。

和 example_all_actions.py 的区别：那个是"自动跑完全部并判定通过/未通过"，
偏自测；这个是**给人用的**——编号菜单、自己选、每步看实测数据、随时能停。

运行（WSL 内，已连上 Go2 热点 47243）：

    cd <项目根目录>
    ./myenv/bin/python go2_actions_menu.py

第一次跑建议先不加任何参数、按菜单 0 看动作清单，再按 1 挑一个安全动作试。

命令行参数（可选）：

    --dry-run     不连机器人，只演示交互流程（强烈建议第一次这么跑）
    --list        打印动作清单后退出
    --run NAME    非交互：直接运行一个动作后退出，参数用 --arg 传
    --arg K=V     配合 --run，传动作参数
    --yes         危险动作不再交互确认

安全约定：

  * 危险动作（侧翻/后空翻/前跳/前扑）在选择后**会先打印警告并要求输入 yes**。
  * 每个动作执行完都会 StopMove；按 Ctrl-C 中断也会先停狗。
  * 菜单里 [危险] 标记的动作，除非你确认否则不会执行。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

from go2_agent.actions import ACTIONS, ActionResult, list_actions, run_action
from go2_agent.go2_core import (
    AP_ROBOT_IP,
    Go2Controller,
    Go2Target,
    RobotLinkLost,
    configure_logging,
)
from go2_agent.logging_setup import ask, console_print, messages

log = configure_logging(name="go2.menu")
say = messages(log)

# 动作分组：只是为了菜单好读，不影响功能
GROUPS: list[tuple[str, list[str]]] = [
    ("姿态 posture", ["stand_up", "stand_down", "damp", "balance_stand",
                      "recovery_stand", "ensure_standing"]),
    ("移动 locomotion", ["walk_forward", "walk_backward", "strafe", "turn",
                         "turn_left", "turn_right", "spin", "stop",
                         "move_velocity"]),
    ("花活 tricks", ["hello", "stretch", "content", "heart", "wiggle_hips",
                     "moonwalk", "dance", "handstand"]),
    ("危险动作 dangerous", ["left_flip", "backflip",
                            "front_jump", "front_pounce"]),
    ("组合 compound", ["face_direction", "walk_square", "patrol", "demo_show"]),
]


# ==========================================================================
# 参数输入
# ==========================================================================

def _looks_numeric(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def ask_params(spec: Any) -> Optional[dict[str, Any]]:
    """交互式收集一个动作的参数。

    直接回车 = 用默认值。返回 None 表示用户放弃这次调用。
    """
    schema = spec.signature()
    if not schema:
        return {}

    console_print("")
    console_print(f"  动作 {spec.name}：{spec.description}")
    console_print("  " + "-" * 56)
    params: dict[str, Any] = {}
    for pname, info in schema.items():
        desc = info.get("description") or ""
        default = info.get("default", None)
        has_default = "default" in info
        bounds = ""
        if "minimum" in info:
            bounds = f"  范围 [{info['minimum']} .. {info['maximum']}]"
        console_print(f"    {pname}: {desc}")
        hint = f"（默认 {default}）" if has_default else "（必填）"
        raw = ask(f"      {pname} {hint}{bounds}: ").strip()

        if not raw:
            if has_default:
                params[pname] = default
                continue
            console_print("      ！该项必填，已取消本次调用")
            return None

        # 按类型转换
        ptype = info.get("type")
        try:
            if ptype == "boolean":
                params[pname] = raw.lower() in ("true", "1", "yes", "y", "是", "开")
            elif ptype == "number" and _looks_numeric(raw):
                params[pname] = float(raw) if ("." in raw or "e" in raw.lower()) else int(raw)
            elif ptype == "number":
                console_print(f"      ！需要数字，收到 {raw!r}，已取消")
                return None
            elif raw[:1] in "[{":
                params[pname] = json.loads(raw)          # legs 这类列表/字典
            else:
                params[pname] = raw
        except (ValueError, json.JSONDecodeError) as exc:
            console_print(f"      ！参数解析失败（{exc}），已取消")
            return None

    console_print(f"  → 将执行：{spec.name} {params}")
    return params


# ==========================================================================
# 结果展示
# ==========================================================================

def show_result(res: ActionResult) -> None:
    console_print("")
    console_print("  " + "=" * 58)
    console_print(f"  {res.action}  →  {'成功' if res.ok else '失败'}")
    if res.message:
        console_print(f"  {res.message}")
    if res.error:
        console_print(f"  错误：{res.error}")
    if res.measured:
        console_print("  实测数据：")
        for key, value in res.measured.items():
            console_print(f"      {key:22s} = {value}")
    console_print("  " + "=" * 58)


# ==========================================================================
# 菜单
# ==========================================================================

@dataclass
class Session:
    go2: Go2Controller
    dry: bool
    auto_yes: bool
    auto_reconnect: bool = True
    history: list[ActionResult] = field(default_factory=list)
    reconnects: int = 0
    skipped: list[str] = field(default_factory=list)


async def ensure_link(session: Session, why: str = "") -> bool:
    """Make sure the session is usable, reconnecting if it is not.

    Called before every action. Without this, a dropped link shows up as a dog
    that quietly ignores commands -- the library never raises when the data
    channel is closed.
    """
    go2 = session.go2
    if go2.is_alive:
        return True

    gap = go2.seconds_since_state
    console_print("")
    log.warning("链路已断开%s（数据通道=%s，距上次遥测=%s 秒）",
                f"（{why}）" if why else "",
                "open" if go2.channel_open else "closed",
                f"{gap:.1f}" if gap is not None else "从未收到")
    if not session.auto_reconnect:
        console_print("  已关闭自动重连（--no-reconnect），请手动处理。")
        return False

    console_print("  正在尝试自动重连 ...")
    ok = await go2.reconnect(attempts=3, delay=2.0)
    if ok:
        session.reconnects += 1
        console_print(f"  重连成功（第 {session.reconnects} 次）。")
        mode, _ = await go2.get_motion_mode()
        console_print(f"  当前运动模式 = {mode!r}，body_height = "
                      f"{go2.telemetry.get('body_height')}")
        return True

    console_print("  重连失败。狗可能已断电、离开热点，或热点被断开。")
    console_print("  建议：确认仍连着 SSID 47243，再重新运行本程序。")
    return False


def print_menu() -> None:
    console_print("")
    console_print("=" * 62)
    console_print("  Go2 动作菜单")
    console_print("=" * 62)
    console_print("   0) 查看全部动作清单（带参数说明）")
    index = 1
    flat: list[tuple[int, str]] = []
    for gname, names in GROUPS:
        console_print(f"   --- {gname} ---")
        for n in names:
            spec = ACTIONS.get(n)
            if spec is None:
                continue
            flag = " [危险]" if spec.dangerous else ""
            console_print(f"   {index:2d}) {n}{flag}  {spec.description}")
            flat.append((index, n))
            index += 1
    console_print("   --- 批量 ---")
    console_print(f"   {index:2d}) 依序跑完所有【安全】动作")
    safe_all = index
    index += 1
    console_print(f"   {index:2d}) 依序跑完某一个分组")
    group_all = index
    index += 1
    console_print(f"   {index:2d}) 查看本次会话已执行记录")
    show_hist = index
    index += 1
    console_print(f"   {index:2d}) 停止机器狗（StopMove）")
    do_stop = index
    console_print("    9) 退出")
    console_print("=" * 62)
    print_menu.flat = flat            # type: ignore[attr-defined]
    print_menu.safe_all = safe_all    # type: ignore[attr-defined]
    print_menu.group_all = group_all  # type: ignore[attr-defined]
    print_menu.show_hist = show_hist  # type: ignore[attr-defined]
    print_menu.do_stop = do_stop      # type: ignore[attr-defined]


def print_catalogue() -> None:
    console_print("")
    console_print("=" * 62)
    console_print(f"  全部动作（{len(ACTIONS)} 个）")
    console_print("=" * 62)
    for name in list_actions():
        spec = ACTIONS[name]
        flag = "  [危险]" if spec.dangerous else ""
        console_print(f"  {name}{flag}")
        console_print(f"      {spec.description}")
        for pname, info in spec.signature().items():
            default = info.get("default", None)
            limits = ""
            if "minimum" in info:
                limits = f"  范围[{info['minimum']}..{info['maximum']}]"
            console_print(f"        - {pname}: {info.get('description', '')}"
                          f"  默认={default}{limits}")
    console_print("")


async def confirm_dangerous(spec: Any, params: dict) -> bool:
    console_print("")
    console_print("  " + "!" * 58)
    console_print(f"  ！危险动作：{spec.name}")
    console_print(f"  ！{spec.description}")
    console_print(f"  ！参数：{params}")
    console_print("  ！请确认周围 2 米内无人、无易碎物品、地面平整。")
    console_print("  " + "!" * 58)
    answer = ask("  确认执行请输入 yes，其它任意输入取消：").strip().lower()
    return answer in ("yes", "y", "是")


async def execute(session: Session, name: str, params: dict[str, Any]) -> Optional[ActionResult]:
    """跑一个动作并展示结果。危险动作走确认流程。

    容错顺序：动作前体检链路 → 断了先重连 → 再跑 → 失败且是链路问题则重连重试一次。
    绝不静默失败：任何一步出错都会在屏幕上说明。
    """
    spec = ACTIONS[name]

    async def confirm(s: Any, p: dict) -> bool:
        if session.auto_yes:
            console_print("  （--yes：自动确认危险动作）")
            return True
        return await confirm_dangerous(s, p)

    async def attempt() -> ActionResult:
        console_print("")
        console_print(f"  >>> 执行 {name} ...")
        return await run_action(session.go2, name, params, confirm=confirm)

    # 1) 动作前体检
    if not await ensure_link(session, why=f"执行 {name} 之前"):
        res = ActionResult(action=name, ok=False,
                           error="链路不可用，已跳过该动作（未发送任何指令）")
        show_result(res)
        session.history.append(res)
        session.skipped.append(name)
        return res

    try:
        res = await attempt()
    except asyncio.CancelledError:
        console_print("  已中断，正在停止机器狗 ...")
        with contextlib.suppress(Exception):
            await session.go2.stop_move(quiet=True)
        raise
    except RobotLinkLost as exc:
        # 链路在动作执行过程中掉了：重连后重试一次
        log.warning("执行 %s 时链路断开：%s", name, exc)
        if session.auto_reconnect and await ensure_link(session, why=f"{name} 执行中断"):
            console_print(f"  重连成功，重试一次 {name} ...")
            try:
                res = await attempt()
            except (RobotLinkLost, Exception) as exc2:  # noqa: BLE001
                res = ActionResult(action=name, ok=False,
                                   error=f"重试仍失败：{type(exc2).__name__}: {exc2}")
        else:
            res = ActionResult(action=name, ok=False,
                               error=f"链路断开且重连失败：{exc}")

    show_result(res)

    # 2) 结果异常但链路还好：给一次重试机会（很多失败是瞬时姿态问题）
    if not res.ok and session.go2.is_alive and "链路" not in (res.error or ""):
        console_print("  该动作未成功。是否重试一次？")
        if ask("  输入 yes 重试，其它任意输入跳过：").strip().lower() in ("yes", "y", "是"):
            try:
                res = await attempt()
            except Exception as exc:  # noqa: BLE001
                res = ActionResult(action=name, ok=False,
                                   error=f"重试失败：{type(exc).__name__}: {exc}")
            show_result(res)

    session.history.append(res)
    return res


async def run_group_by_menu(session: Session) -> None:
    console_print("")
    for i, (gname, names) in enumerate(GROUPS, start=1):
        console_print(f"   {i}) {gname}  ({len(names)} 个动作)")
    choice = ask("  选择分组编号：").strip()
    if not choice.isdigit() or not (1 <= int(choice) <= len(GROUPS)):
        console_print("  无效分组")
        return
    gname, names = GROUPS[int(choice) - 1]
    console_print(f"  即将依序执行【{gname}】的 {len(names)} 个动作（默认参数）")
    if ask("  确认？(yes/回车=确认，其它取消)：").strip().lower() not in ("yes", "y", "是", ""):
        console_print("  已取消")
        return
    for name in names:
        spec = ACTIONS.get(name)
        if spec is None:
            continue
        if spec.dangerous and not session.auto_yes:
            console_print(f"  跳过危险动作 {name}（未开启 --yes）")
            continue
        params = {p: info["default"] for p, info in spec.signature().items()
                  if "default" in info}
        await execute(session, name, params)
        await asyncio.sleep(0.8)


async def run_all_safe(session: Session) -> None:
    console_print("")
    console_print("  即将依序执行所有【非危险】动作（使用各自默认参数）。")
    console_print("  预计持续数分钟，狗会移动约 2 米、转若干圈。")
    if ask("  确认请输入 yes：").strip().lower() not in ("yes", "y", "是"):
        console_print("  已取消")
        return
    for name in list_actions():
        spec = ACTIONS[name]
        if spec.dangerous:
            continue
        params = {p: info["default"] for p, info in spec.signature().items()
                  if "default" in info}
        await execute(session, name, params)
        await asyncio.sleep(0.8)


def show_history(session: Session) -> None:
    console_print("")
    if not session.history:
        console_print("  本次会话还没有执行记录")
        return
    console_print(f"  本次会话共执行 {len(session.history)} 个动作：")
    console_print(f"  {'动作':<18}{'结果':<8}{'主要实测'}")
    console_print("  " + "-" * 58)
    for res in session.history:
        measured = res.measured or {}
        bits = []
        for key in ("distance_moved", "dx", "dy", "duration_s", "body_height"):
            if measured.get(key) is not None:
                bits.append(f"{key}={measured[key]}")
        console_print(f"  {res.action:<18}{'成功' if res.ok else '失败':<8}{', '.join(bits)}")
    ok = sum(1 for r in session.history if r.ok)
    console_print(f"  合计：成功 {ok}，失败 {len(session.history) - ok}")


async def interactive(session: Session) -> int:
    # 循环里只体检链路（很便宜），不自动重连：避免在用户思考时突然占用会话。
    # 真正的重连发生在动作执行前，见 execute() / ensure_link()。
    while True:
        if not session.dry and not session.go2.is_alive:
            gap = session.go2.seconds_since_state
            console_print("")
            log.warning("注意：链路已断开（数据通道=%s，距上次遥测=%s 秒）。"
                        "选任意动作时会自动尝试重连。",
                        "open" if session.go2.channel_open else "closed",
                        f"{gap:.1f}" if gap is not None else "从未收到")

        print_menu()
        choice = ask("  请输入编号（9=退出）：").strip()

        # stdin 关闭（Ctrl-D、被重定向、或由脚本驱动）时必须退出，
        # 否则 ask() 永远返回空串，这里会变成死循环。
        if choice == "" and not sys.stdin.isatty():
            console_print("  标准输入已关闭，退出。")
            return 0

        if choice in ("9", "q", "quit", "exit", ""):
            console_print("  退出。")
            return 0

        if choice == "0":
            print_catalogue()
            continue

        if not choice.isdigit():
            console_print("  请输入数字编号")
            continue

        num = int(choice)

        if num == print_menu.safe_all:      # type: ignore[attr-defined]
            await run_all_safe(session)
            continue
        if num == print_menu.group_all:     # type: ignore[attr-defined]
            await run_group_by_menu(session)
            continue
        if num == print_menu.show_hist:     # type: ignore[attr-defined]
            show_history(session)
            continue
        if num == print_menu.do_stop:       # type: ignore[attr-defined]
            console_print("  发送 StopMove ...")
            await session.go2.stop_move()
            console_print("  已停止")
            continue

        match = dict(print_menu.flat).get(num)   # type: ignore[attr-defined]
        if match is None:
            console_print("  没有这个编号")
            continue

        spec = ACTIONS[match]
        if spec.dangerous and not session.auto_yes:
            console_print("")
            console_print(f"  注意：{match} 是危险动作。")

        params = ask_params(spec)
        if params is None:
            continue
        await execute(session, match, params)
        ask("  按回车继续 ...")


# ==========================================================================
# 入口
# ==========================================================================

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


async def main() -> int:
    ap = argparse.ArgumentParser(description="Go2 动作交互式菜单")
    ap.add_argument("--mode", choices=["ap", "sta", "dry"], default="ap")
    ap.add_argument("--ip", default=AP_ROBOT_IP)
    ap.add_argument("--dry-run", action="store_true", help="不连机器人，仅演示流程")
    ap.add_argument("--list", action="store_true", help="打印动作清单后退出")
    ap.add_argument("--run", default=None, help="非交互：直接执行该动作后退出")
    ap.add_argument("--arg", action="append", metavar="K=V", help="配合 --run 传参数")
    ap.add_argument("--yes", action="store_true", help="危险动作不再交互确认")
    ap.add_argument("--no-reconnect", action="store_true",
                    help="链路断开时不自动重连（默认会自动重连）")
    args = ap.parse_args()

    if args.list:
        print_catalogue()
        return 0

    mode = "dry" if args.dry_run else args.mode
    go2 = Go2Controller(Go2Target(mode=mode,
                                  ip=args.ip if mode == "sta" else AP_ROBOT_IP))
    session = Session(go2=go2, dry=(mode == "dry"), auto_yes=args.yes,
                      auto_reconnect=not args.no_reconnect)

    try:
        if mode != "dry":
            console_print("")
            console_print("  正在连接机器狗（WebRTC，约 1-3 秒）...")
            await go2.connect(timeout=25.0)
            motion_mode, _ = await go2.get_motion_mode()
            console_print(f"  已连接。当前运动模式 = {motion_mode!r}")
            height = go2.telemetry.get("body_height")
            console_print(f"  当前 body_height = {height}")
        else:
            console_print("")
            console_print("  dry-run 模式：不会连接机器人，也不会真的动作，")
            console_print("  但菜单、参数输入、结果展示都能正常走一遍。")

        # 非交互模式：跑一个就退出
        if args.run:
            if args.run not in ACTIONS:
                console_print(f"  未知动作 {args.run!r}")
                console_print(f"  可用：{', '.join(list_actions())}")
                return 2
            params: dict[str, Any] = {}
            for pair in args.arg or []:
                if "=" not in pair:
                    console_print(f"  --arg 需要 K=V 形式，收到 {pair!r}")
                    return 2
                k, v = pair.split("=", 1)
                params[k.strip()] = _coerce(v)
            res = await execute(session, args.run, params)
            return 0 if (res and res.ok) else 1

        return await interactive(session)

    finally:
        console_print("  收尾：确保机器狗已停止 ...")
        # 只有在链路还活着的时候才发 StopMove；否则等于空操作。
        if go2.channel_open:
            with contextlib.suppress(Exception):
                await go2.stop_move(quiet=True)
        else:
            console_print("  （链路已断开，无法发送 StopMove —— "
                          "请确认狗已自行停下）")
        if mode != "dry":
            with contextlib.suppress(Exception):
                await go2.disconnect()
            console_print("  已断开连接。")
            if session.history:
                console_print(f"  本次共执行 {len(session.history)} 个动作，"
                              f"重连 {session.reconnects} 次。")
                if session.skipped:
                    console_print(f"  因链路问题跳过：{session.skipped}")


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        console_print("")
        console_print("  用户中断（Ctrl-C）。")
        sys.exit(130)
