"""
compound.py -- actions built out of other actions.

The point of this module is to show the intended layering: a compound action
composes named actions through `run_action`, so it inherits their safety
clamping, their measurement and their stop-on-exit guarantee for free, instead
of re-implementing all of that on top of raw api_ids.

It also gives a language model somewhere to land when it hears "go around the
table" or "draw a square": the model picks the high-level action and a few
numbers, and the geometry stays in code where it can be reasoned about.
"""

from __future__ import annotations

from ..go2_core import Go2Controller
from .registry import ActionResult, action, run_action


@action(
    "walk_square",
    "走一个正方形：每条边 forward 米，每个转角 90 度",
    params_zh={"side": "边长（米）", "speed": "速度（米/秒）",
               "turns": "转角方向，left 或 right"},
    params={"turns": "string: left|right"},
    bounds={"side": (0.2, 3.0), "speed": (0.05, 1.0)},
)
async def walk_square(go2: Go2Controller, side: float = 0.5,
                      speed: float = 0.3, turns: str = "left") -> ActionResult:
    direction = (turns or "left").strip().lower()
    if direction not in ("left", "right"):
        return ActionResult(action="walk_square", ok=False,
                            error=f"turns 必须是 left 或 right，收到 {turns!r}")

    step_results: list[ActionResult] = []
    for i in range(4):
        forward = await run_action(go2, "walk_forward",
                                   {"distance": side, "speed": speed})
        step_results.append(forward)
        if not forward.ok:
            return ActionResult(action="walk_square", ok=False,
                                message=f"第 {i + 1} 条边失败，中止",
                                error=forward.error,
                                measured={"measured_steps": [r.to_dict() for r in step_results]})
        turn = await run_action(go2, f"turn_{direction}", {"degrees": 90.0})
        step_results.append(turn)
        if not turn.ok:
            return ActionResult(action="walk_square", ok=False,
                                message=f"第 {i + 1} 个转角失败，中止",
                                error=turn.error,
                                measured={"measured_steps": [r.to_dict() for r in step_results]})

    moved = sum(r.measured.get("distance_moved") or 0.0 for r in step_results)
    return ActionResult(action="walk_square",
                        message=f"走完正方形，边长 {side} 米，向{direction}转",
                        measured={"side": side, "turns": direction,
                                  "total_distance_moved": round(moved, 3),
                                  "steps": len(step_results)})


@action(
    "patrol",
    "巡逻：按给定的一串路径点移动，便于上位编排或演示",
    params_zh={"legs": "路径点列表，每项形如 {'forward': 米} 或 {'turn': 度}",
               "speed": "直线运动速度（米/秒）"},
    bounds={},
)
async def patrol(go2: Go2Controller, legs: list | None = None,
                 speed: float = 0.3) -> ActionResult:
    """Execute a list of legs, each either a straight leg or a turn.

        [{"forward": 1.0}, {"turn": 90}, {"forward": 0.5}, {"turn": -90}]

    Kept as a single action rather than a chain of tool calls so the whole
    route is one confirmation and one measured result.
    """
    if not legs:
        return ActionResult(action="patrol", ok=False, error="legs 不能为空")

    executed: list[ActionResult] = []
    total = 0.0
    for i, leg in enumerate(legs):
        if not isinstance(leg, dict):
            return ActionResult(action="patrol", ok=False,
                                error=f"第 {i + 1} 段不是字典：{leg!r}")
        if "forward" in leg:
            res = await run_action(go2, "walk_forward",
                                   {"distance": abs(float(leg["forward"])), "speed": speed})
        elif "backward" in leg:
            res = await run_action(go2, "walk_backward",
                                   {"distance": abs(float(leg["backward"])), "speed": speed})
        elif "turn" in leg:
            res = await run_action(go2, "turn", {"degrees": float(leg["turn"])})
        elif "action" in leg:
            res = await run_action(go2, leg["action"], leg.get("params") or {})
        else:
            return ActionResult(action="patrol", ok=False,
                                error=f"第 {i + 1} 段无法识别：{leg!r}")

        executed.append(res)
        total += res.measured.get("distance_moved") or 0.0
        if not res.ok:
            return ActionResult(action="patrol", ok=False,
                                message=f"第 {i + 1} 段失败，已中止",
                                error=res.error,
                                measured={"completed_legs": i,
                                          "total_distance_moved": round(total, 3),
                                          "legs": [r.to_dict() for r in executed]})

    return ActionResult(action="patrol",
                        message=f"完成 {len(executed)} 段路径",
                        measured={"legs_completed": len(executed),
                                  "total_distance_moved": round(total, 3)})


@action(
    "demo_show",
    "演示串：站好 → 前进 → 停止 → 转圈 → 打招呼，用于现场展示",
    params_zh={"forward": "前进距离（米）", "spin_turns": "转圈圈数",
               "speed": "速度（米/秒）"},
    bounds={"forward": (0.0, 3.0), "spin_turns": (0.0, 2.0), "speed": (0.05, 1.0)},
)
async def demo_show(go2: Go2Controller, forward: float = 0.5,
                    spin_turns: float = 1.0, speed: float = 0.3) -> ActionResult:
    """The bring-up sequence from run_sequence.py, expressed as one action."""
    script: list[tuple[str, dict]] = [("stand_up", {})]
    if forward > 0:
        script.append(("walk_forward", {"distance": forward, "speed": speed}))
        script.append(("stop", {}))
    if spin_turns > 0:
        script.append(("spin", {"turns": spin_turns}))
        script.append(("stop", {}))
    script.append(("hello", {}))

    executed: list[ActionResult] = []
    for name, params in script:
        res = await run_action(go2, name, params)
        executed.append(res)
        if not res.ok:
            return ActionResult(action="demo_show", ok=False,
                                message=f"演示在 {name} 处失败",
                                error=res.error,
                                measured={"steps": [r.to_dict() for r in executed]})

    moved = sum(r.measured.get("distance_moved") or 0.0 for r in executed)
    return ActionResult(action="demo_show", message="演示动作全部完成",
                        measured={"steps_completed": len(executed),
                                  "total_distance_moved": round(moved, 3),
                                  "total_spin_turns": spin_turns})


@action(
    "face_direction",
    "转向指定方位角（相对当前朝向），例如 90 表示左转 90 度",
    params_zh={"degrees": "目标方位角变化（度）"},
    bounds={"degrees": (-180.0, 180.0)},
)
async def face_direction(go2: Go2Controller, degrees: float = 0.0) -> ActionResult:
    """Named so an Agent can express "face that way" without doing geometry."""
    if abs(degrees) < 1.0:
        return ActionResult(action="face_direction", message="角度太小，无需转向",
                            measured={"requested_degrees": degrees})
    res = await run_action(go2, "turn", {"degrees": degrees})
    # A shortest-path turn: pick the smaller of the two equivalent rotations.
    return ActionResult(action="face_direction", ok=res.ok, message=res.message,
                        error=res.error, measured=res.measured)
