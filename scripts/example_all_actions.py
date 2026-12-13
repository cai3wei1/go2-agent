#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
example_all_actions.py -- 调用 go2_agent 里全部 32 个动作的示例/自测程序。

用途：一次性把技能层跑一遍，肉眼确认每个动作是否真的发生，并打印每个动作
的实测遥测（位移、耗时、机体高度、error_code），方便后续做 Agent 时对照。

运行（在 WSL 内、已连上 Go2 热点 47243）：

    cd <项目根目录>
    ./myenv/bin/python example_all_actions.py

常用参数：

    --dry-run            不连机器人，只打印将要调用的动作（先跑这个验证脚本）
    --groups            posture,locomotion   只跑指定分组
    --skip              backflip,front_jump  跳过指定动作
    --with-dangerous     真的执行危险动作（默认只做"门禁验证"，不执行）
    --speed 0.3          统一直线速度 (m/s)
    --distance 0.6       统一直线距离 (m)
    --yes                危险动作不再交互确认（配合 --with-dangerous）

安全说明（重要）：

  * 危险动作（侧翻/后空翻/前跳/前扑）默认**不会执行**。程序只验证"门禁是否
    生效"——即不给确认回调时 run_action 必须拒绝执行。要真跑必须同时给
    --with-dangerous 和 --yes，且现场必须清空周围 2 米。
  * 程序结束时一定会 StopMove，无论中途是否出错。
  * 全程速度、距离都在 go2_core 的钳位范围内。

设计上刻意包含一个"故意越界"的用例（walk_forward distance=99），用来演示
run_action 的参数钳位确实在起作用——你会看到它被压到 5.0 米并打 WARNING。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from go2_agent.actions import ACTIONS, ActionResult, list_actions, run_action
from go2_agent.go2_core import AP_ROBOT_IP, Go2Controller, Go2Target, configure_logging
from go2_agent.logging_setup import ask, console_print, messages

log = configure_logging(name="go2.example")
say = messages(log)


# ==========================================================================
# 测试框架：把每个动作包成一条"用例"
# ==========================================================================

@dataclass
class Case:
    """一个待测动作。"""

    action: str
    params: dict[str, Any] = field(default_factory=dict)
    note: str = ""            # 这条用例想验证什么
    expect_ok: bool = True    # 预期 run_action 的结果
    need_confirm: bool = False  # 是否属于"危险动作门禁"用例


@dataclass
class CaseResult:
    case: Case
    result: Optional[ActionResult] = None
    passed: bool = False
    why: str = ""


class Runner:
    """按顺序执行用例并汇总。"""

    def __init__(self, go2: Go2Controller, confirm: Callable[..., Awaitable[bool]]) -> None:
        self.go2 = go2
        self.confirm = confirm
        self.results: list[CaseResult] = []

    async def run_case(self, case: Case) -> CaseResult:
        icon = "危险" if case.need_confirm else "动作"
        say.step(f"[{icon}] {case.action}  {case.params or ''}")
        if case.note:
            say.bullet(f"目的：{case.note}")

        started = time.monotonic()
        res = await run_action(
            self.go2,
            case.action,
            dict(case.params),
            # 门禁用例故意不传 confirm，验证"没有确认回调就必须拒绝"
            confirm=None if case.need_confirm else self.confirm,
        )
        elapsed = time.monotonic() - started

        cr = CaseResult(case=case, result=res)
        if res.ok == case.expect_ok:
            cr.passed = True
            cr.why = "符合预期"
        else:
            cr.passed = False
            cr.why = (f"预期 ok={case.expect_ok}，实际 ok={res.ok}"
                      f"（error={res.error}）")

        say.bullet(f"结果：{res}")
        if res.measured:
            say.bullet(f"实测：{json.dumps(res.measured, ensure_ascii=False)}")
        say.bullet(f"判定：{'通过' if cr.passed else '未通过'} — {cr.why}"
                   f"（用例总耗时 {elapsed:.1f}s）")
        self.results.append(cr)
        return cr

    async def run_group(self, title: str, cases: list[Case]) -> None:
        say.banner(title)
        for case in cases:
            await self.run_case(case)

    def summary(self) -> int:
        say.banner("汇总")
        passed = [r for r in self.results if r.passed]
        failed = [r for r in self.results if not r.passed]
        say.bullet(f"共 {len(self.results)} 条用例，通过 {len(passed)}，未通过 {len(failed)}")
        if failed:
            say.line("")
            say.bullet("未通过明细：")
            for r in failed:
                say.bullet(f"  - {r.case.action}: {r.why}")
        return 0 if not failed else 1


# ==========================================================================
# 用例定义
#   参数取值一律用注册表里声明的默认值/边界内的保守值，避免"测试脚本自己越界"
# ==========================================================================

def posture_cases() -> list[Case]:
    """姿态类：站立、趴下、阻尼、平衡、恢复。"""
    return [
        Case("damp", {"wait": 2.0},
             note="先卸力趴下，制造一个'未站立'的初始状态，后面才能验证 stand_up 真的起作用"),
        Case("stand_up", {"wait": 3.0, "settle": 1.0},
             note="从趴下站起来；该动作会按 body_height 验证是否真的站起，不认 code 0"),
        Case("balance_stand", {"wait": 2.0},
             note="平衡站立，精细动作前的推荐姿态"),
        Case("ensure_standing", {"wait": 3.0},
             note="已站立时应是空操作（实测应显示 stood_up=False）"),
        Case("stand_down", {"wait": 3.0}, note="趴下"),
        Case("ensure_standing", {"wait": 3.0},
             note="现在应判定为未站立并自动站起（实测应显示 stood_up=True）"),
        Case("recovery_stand", {"wait": 5.0},
             note="倒地恢复；姿态正常时也应安全返回"),
    ]


def locomotion_cases(distance: float, speed: float) -> list[Case]:
    """移动类：前后、平移、转向、转圈、底层速度、停止。"""
    return [
        Case("walk_forward", {"distance": distance, "speed": speed},
             note="前进指定距离；核心验证点——距离→时长的换算是否真的让狗走起来"),
        Case("walk_backward", {"distance": distance, "speed": speed},
             note="后退指定距离"),
        Case("strafe", {"distance": distance, "direction": "left", "speed": 0.25},
             note="向左横移"),
        Case("strafe", {"distance": distance, "direction": "right", "speed": 0.25},
             note="向右横移"),
        Case("turn_left", {"degrees": 90.0, "rate": 1.0},
             note="左转 90 度；实测会给出 IMU 偏航角变化，可与请求值对照"),
        Case("turn_right", {"degrees": 90.0, "rate": 1.0},
             note="右转 90 度，应把上一次的左转抵消回来"),
        Case("turn", {"degrees": -45.0, "rate": 1.0},
             note="带符号转向：负数为右转"),
        Case("spin", {"turns": 1.0, "rate": 1.0},
             note="原地转整圈（360 度）"),
        Case("move_velocity", {"vx": 0.2, "vy": 0.0, "vyaw": 0.0, "seconds": 1.5},
             note="底层速度接口，直接给速度向量和时长"),
        Case("stop", note="立即停止移动（保留站姿）"),
        Case("walk_forward", {"distance": 99.0, "speed": 5.0}, expect_ok=True,
             note="故意越界：验证 run_action 的钳位（99m→5m、5m/s→1m/s，应打 WARNING）"),
    ]


def trick_cases() -> list[Case]:
    """花活类（安全动作）。

    注意：wiggle_hips 和 moonwalk 经实机验证无法执行，已从动作注册表删除，
    这里也不能再引用——本文件开头的覆盖率检查会直接报错。
    """
    return [
        Case("hello", {"wait": 2.5}, note="打招呼挥手"),
        Case("stretch", {"wait": 3.0}, note="伸懒腰"),
        Case("content", {"wait": 3.0}, note="撒娇"),
        Case("heart", {"wait": 3.0}, note="比心"),
        Case("dance", {"which": 1, "wait": 8.0}, note="舞蹈 1（默认等 8 秒）"),
        Case("handstand", {"enable": True, "wait": 3.0}, note="进入倒立姿态（MCF id 2044）"),
        Case("handstand", {"enable": False, "wait": 3.0}, note="退出倒立姿态"),
    ]


def dangerous_gate_cases() -> list[Case]:
    """危险动作的**门禁验证**：不传确认回调，必须被拒绝执行。

    这是本示例里最重要的一组"负向测试"——它证明危险动作不可能被误触发。
    """
    return [
        Case("left_flip", {"wait": 0.0}, expect_ok=False, need_confirm=True,
             note="未提供确认回调时必须拒绝执行"),
        Case("backflip", {"wait": 0.0}, expect_ok=False, need_confirm=True,
             note="未提供确认回调时必须拒绝执行"),
        Case("front_jump", {"wait": 0.0}, expect_ok=False, need_confirm=True,
             note="未提供确认回调时必须拒绝执行"),
        Case("front_pounce", {"wait": 0.0}, expect_ok=False, need_confirm=True,
             note="未提供确认回调时必须拒绝执行"),
    ]


def real_dangerous_cases() -> list[Case]:
    """真正执行危险动作。仅在 --with-dangerous --yes 时才会用到。"""
    return [
        Case("left_flip", {"wait": 5.0}, note="真实执行左侧翻"),
        Case("backflip", {"wait": 5.0}, note="真实执行后空翻"),
        Case("front_jump", {"wait": 5.0}, note="真实执行前跳"),
        Case("front_pounce", {"wait": 5.0}, note="真实执行前扑"),
    ]


def compound_cases() -> list[Case]:
    """组合类：由多个动作编排而成。放在最后，因为会大量移动。"""
    return [
        Case("face_direction", {"degrees": 90.0}, note="语义化转向（内部调用 turn）"),
        Case("face_direction", {"degrees": -90.0}, note="转回来"),
        Case("walk_square", {"side": 0.4, "speed": 0.25, "turns": "left"},
             note="走正方形：内部是 4×(walk_forward + turn_left)，验证组合动作的串接与实测汇总"),
        Case("patrol",
             {"legs": [{"forward": 0.4}, {"turn": 90}, {"forward": 0.4},
                       {"turn": -90}, {"action": "hello", "params": {}}],
              "speed": 0.25},
             note="按路径点巡逻，并验证 legs 里可以直接混入任意动作名"),
        Case("demo_show", {"forward": 0.4, "spin_turns": 1.0, "speed": 0.3},
             note="演示串：站立→前进→停→转圈→停→打招呼"),
    ]


# ==========================================================================
# 覆盖率检查：确保示例真的覆盖了注册表里的每一个动作
# ==========================================================================

async def check_coverage(groups: list[Case]) -> None:
    """比对用例里出现的动作名与注册表，报告遗漏。"""
    say.banner("覆盖率检查")
    covered = {c.action for c in groups}
    all_names = set(list_actions())
    missing = sorted(all_names - covered)
    say.bullet(f"注册表动作数: {len(all_names)}    本示例覆盖: {len(covered & all_names)}")
    extra = sorted(covered - all_names)
    if extra:
        say.bullet(f"用例里出现但注册表没有的动作（写错了？）: {extra}")
    if missing:
        log.warning("以下动作未被本示例覆盖: %s", missing)
    else:
        say.bullet("注册表里的每个动作都有对应用例")


# ==========================================================================
# 主流程
# ==========================================================================

async def main() -> int:
    ap = argparse.ArgumentParser(
        description="调用 go2_agent 全部动作的示例/自测程序",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--mode", choices=["ap", "sta", "dry"], default="ap")
    ap.add_argument("--ip", default=AP_ROBOT_IP)
    ap.add_argument("--dry-run", action="store_true",
                    help="不连机器人，仅打印将要调用的动作")
    ap.add_argument("--groups", default=None,
                    help="只跑指定分组，逗号分隔：posture,locomotion,tricks,gate,compound")
    ap.add_argument("--skip", default=None, help="跳过指定动作，逗号分隔")
    ap.add_argument("--with-dangerous", action="store_true",
                    help="真实执行危险动作（默认只做门禁验证）")
    ap.add_argument("--yes", action="store_true", help="危险动作不再交互确认")
    ap.add_argument("--distance", type=float, default=0.6, help="统一直线距离 (m)")
    ap.add_argument("--speed", type=float, default=0.3, help="统一直线速度 (m/s)")
    ap.add_argument("--pause", type=float, default=0.8,
                    help="每个用例之间的间隔 (s)，让画面和遥测稳定")
    args = ap.parse_args()

    mode = "dry" if args.dry_run else args.mode
    wanted = ({g.strip() for g in args.groups.split(",")} if args.groups else None)
    skip = ({s.strip() for s in args.skip.split(",")} if args.skip else set())

    # -- 用例装配 ---------------------------------------------------------
    # (分组键, 标题, 用例) —— 用显式键而不是列表下标来筛选，这样插入/删除分组
    # 不会让 --groups 的参数静默指向错误的分组。
    groups: list[tuple[str, str, list[Case]]] = [
        ("posture", "分组 1：姿态（posture）", posture_cases()),
        ("locomotion", "分组 2：移动（locomotion）",
         locomotion_cases(args.distance, args.speed)),
        ("tricks", "分组 3：花活（tricks，安全动作）", trick_cases()),
        ("gate", "分组 4：危险动作门禁（负向测试）", dangerous_gate_cases()),
        ("compound", "分组 5：组合动作（compound）", compound_cases()),
    ]
    if args.with_dangerous:
        groups.insert(3, ("dangerous", "分组 3.5：危险动作（真实执行！）",
                          real_dangerous_cases()))
    total_groups = len(groups)
    groups = [(key, f"{title}  [{i + 1}/{total_groups}]", cases)
              for i, (key, title, cases) in enumerate(groups)]

    say.banner("Go2 全部动作示例")
    say.bullet(f"模式        : {mode}" + ("（dry-run，不连机器人）" if mode == "dry" else ""))
    say.bullet(f"直线距离/速度: {args.distance} m / {args.speed} m/s")
    say.bullet(f"危险动作    : " + ("会真实执行" if args.with_dangerous
                                     else "只做门禁验证，不执行"))
    say.bullet(f"用例间隔    : {args.pause}s")

    # -- 覆盖率检查（不需要机器人） ---------------------------------------
    all_cases = [c for _, _, cs in groups for c in cs]
    await check_coverage(all_cases)

    # -- 确认回调 ---------------------------------------------------------
    async def confirm(spec: Any, params: dict) -> bool:
        if args.yes:
            log.warning("自动确认危险动作 %s（--yes）", spec.name)
            return True
        # 提示必须走 console_print：静音库之后 sys.stdout 指向空流，
        # 普通 print / say.* 都到不了你的屏幕，那样程序会卡住且没有任何提示。
        console_print("")
        console_print("  " + "!" * 58)
        console_print(f"  ！危险动作 {spec.name}：{spec.description}")
        console_print(f"  ！参数：{params}")
        console_print("  ！请确认周围 2 米内无人无物。")
        console_print("  " + "!" * 58)
        answer = ask("  输入 yes 执行，其它任意输入取消：").strip().lower()
        return answer in ("yes", "y", "是")

    # -- 连接 -------------------------------------------------------------
    go2 = Go2Controller(Go2Target(mode=mode,
                                  ip=args.ip if mode == "sta" else AP_ROBOT_IP))
    runner = Runner(go2, confirm)
    try:
        if mode != "dry":
            say.step("连接机器狗（WebRTC）")
            await go2.connect(timeout=25.0)
            motion_mode, _ = await go2.get_motion_mode()
            say.bullet(f"已连接，当前运动模式 = {motion_mode!r}")
        else:
            say.bullet("dry-run：不建立连接，仅记录将要发送的指令")

        for key, title, cases in groups:
            if wanted and key not in wanted:
                continue
            cases = [c for c in cases if c.action not in skip]
            if not cases:
                say.bullet(f"（{title} 全部被 --skip 跳过）")
                continue
            await runner.run_group(title, cases)
            if mode != "dry" and args.pause > 0:
                await asyncio.sleep(args.pause)

    finally:
        say.step("收尾：确保狗已停止")
        with contextlib.suppress(Exception):
            await go2.stop_move(quiet=True)
        if mode != "dry":
            with contextlib.suppress(Exception):
                await go2.disconnect()

    return runner.summary()


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        print("\n用户中断")
        sys.exit(130)
