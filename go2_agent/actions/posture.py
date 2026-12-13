"""
posture.py -- actions that change what the robot IS, not where it is.

Standing, lying down, relaxing the motors, recovering from a fall. These are
the preconditions for everything else: a dog that was damped (error_code 1001)
is lying on the floor and ignores every velocity command, so most sequences
start here.
"""

from __future__ import annotations

import asyncio

from ..go2_core import Go2Controller
from .registry import ActionResult, action

# Below this body height the dog is on the floor, whatever it claims.
STANDING_HEIGHT_M = 0.15


async def _height(go2: Go2Controller) -> float | None:
    h = go2.telemetry.get("body_height")
    return float(h) if isinstance(h, (int, float)) else None


@action(
    "stand_up",
    "让机器狗站起来（从趴下/阻尼状态恢复站立）",
    params_zh={"wait": "站立后等待几秒再返回", "settle": "等待后判定是否真的站起来的阈值秒数"},
    bounds={"wait": (0.0, 15.0), "settle": (0.0, 5.0)},
    settles=False,
)
async def stand_up(go2: Go2Controller, wait: float = 3.0, settle: float = 1.0) -> ActionResult:
    """StandUp, then wait and verify the dog actually got up.

    Verifying matters: on this robot StandUp returns success even in motion
    modes where it does not take effect, so "code 0" is not evidence.
    """
    await go2.stand_up()
    await asyncio.sleep(wait)
    if settle > 0:
        await asyncio.sleep(settle)

    height = await _height(go2)
    ok = height is None or height >= STANDING_HEIGHT_M
    msg = (f"已站立，body_height={height}" if ok
           else f"指令已发送但狗仍然很低（body_height={height}），可能被当前运动模式拒绝")
    return ActionResult(action="stand_up", ok=ok, message=msg,
                        measured={"body_height": height})


@action(
    "stand_down",
    "让机器狗趴下（四肢着地，保持电机使能）",
    params_zh={"wait": "趴下后等待几秒"},
    bounds={"wait": (0.0, 15.0)},
    settles=False,
)
async def stand_down(go2: Go2Controller, wait: float = 3.0) -> ActionResult:
    await go2.stand_down()
    await asyncio.sleep(wait)
    height = await _height(go2)
    return ActionResult(action="stand_down", message=f"已趴下，body_height={height}",
                        measured={"body_height": height})


@action(
    "damp",
    "阻尼/软停：电机卸力，狗会趴在地上，之后必须重新站立才能移动",
    params_zh={"wait": "阻尼后等待几秒"},
    bounds={"wait": (0.0, 15.0)},
    settles=False,
)
async def damp(go2: Go2Controller, wait: float = 1.5) -> ActionResult:
    """Release the motors. Use when something is wrong and you want it to stop.

    Note this is a *soft* stop: the dog goes limp and lies down, which is safe
    but not repeatable in a tight loop -- always follow with stand_up.
    """
    await go2.damp()
    await asyncio.sleep(wait)
    height = await _height(go2)
    return ActionResult(action="damp", message="电机已卸力（阻尼状态）",
                        measured={"body_height": height})


@action(
    "balance_stand",
    "平衡站立：站姿更稳，是执行精细动作（如伸手、比心）前的推荐姿态",
    params_zh={"wait": "进入平衡站立后等待几秒"},
    bounds={"wait": (0.0, 15.0)},
    settles=False,
)
async def balance_stand(go2: Go2Controller, wait: float = 2.0) -> ActionResult:
    await go2.balance_stand()
    await asyncio.sleep(wait)
    height = await _height(go2)
    return ActionResult(action="balance_stand", message="已进入平衡站立",
                        measured={"body_height": height})


@action(
    "recovery_stand",
    "倒地恢复：狗摔倒或姿态异常时，尝试自己爬起来",
    params_zh={"wait": "恢复后等待几秒"},
    bounds={"wait": (0.0, 20.0)},
    settles=False,
)
async def recovery_stand(go2: Go2Controller, wait: float = 5.0) -> ActionResult:
    await go2.recovery_stand()
    await asyncio.sleep(wait)
    height = await _height(go2)
    return ActionResult(action="recovery_stand", message="已执行倒地恢复",
                        measured={"body_height": height})


@action(
    "ensure_standing",
    "确保狗处于站立可运动状态：若已站立则什么都不做，否则先站起来",
    params_zh={"wait": "需要站立时的等待秒数"},
    bounds={"wait": (0.0, 15.0)},
    settles=False,
)
async def ensure_standing(go2: Go2Controller, wait: float = 3.0) -> ActionResult:
    """Precondition helper for motion actions.

    Cheap to call before any locomotion: it inspects body height first and only
    spends the several seconds of a StandUp when it is actually needed.
    """
    height = await _height(go2)
    if height is not None and height >= STANDING_HEIGHT_M:
        return ActionResult(action="ensure_standing", message="狗已经站立，无需动作",
                            measured={"body_height": height, "stood_up": False})
    res = await stand_up(go2, wait=wait)
    return ActionResult(action="ensure_standing", ok=res.ok,
                        message=f"原先未站立，已尝试站起：{res.message}",
                        measured={**res.measured, "stood_up": True})

# A sitting dog is lower than a standing one but not on the floor. The boundary
# below is a provisional reading, not a measured constant: it exists so the
# action can say "looks like it sat" versus "still at standing height", and it
# should be replaced with a real measurement after the first run.
SITTING_BELOW_STANDING_M = 0.30


@action(
    "sit",
    "让机器狗坐下（前腿支起、后腿折叠），区别于趴下",
    params_zh={"wait": "坐下后等待几秒"},
    bounds={"wait": (0.0, 15.0)},
    settles=False,
)
async def sit(go2: Go2Controller, wait: float = 3.0) -> ActionResult:
    """Sit down, then read back the body height.

    The verification step is not ceremony. On this robot a sport command can
    return success while the current motion mode ignores it, which is how the
    flips silently did nothing until their api_id space was corrected. Reporting
    the measured height makes that failure visible instead of claiming a sit
    that never happened.
    """
    before = await _height(go2)
    await go2.sit()
    await asyncio.sleep(wait)
    after = await _height(go2)

    if before is None or after is None:
        note = "高度读不到，无法确认是否坐下"
        ok = True
    elif after >= before - 0.01:
        note = (f"指令已发送但高度没变化（{before} -> {after}），"
                f"可能被当前运动模式拒绝")
        ok = False
    else:
        note = f"已坐下，body_height {before} -> {after}"
        ok = True

    return ActionResult(action="sit", ok=ok, message=note,
                        measured={"body_height_before": before,
                                  "body_height": after})


@action(
    "rise_sit",
    "从坐姿站起来（与 sit 配对）",
    params_zh={"wait": "站起后等待几秒"},
    bounds={"wait": (0.0, 15.0)},
    settles=False,
)
async def rise_sit(go2: Go2Controller, wait: float = 3.0) -> ActionResult:
    before = await _height(go2)
    await go2.rise_sit()
    await asyncio.sleep(wait)
    after = await _height(go2)

    ok = after is None or after >= STANDING_HEIGHT_M
    msg = (f"已从坐姿站起，body_height={after}" if ok
           else f"指令已发送但狗仍然较低（body_height={after}）")
    return ActionResult(action="rise_sit", ok=ok, message=msg,
                        measured={"body_height_before": before,
                                  "body_height": after})


def _avoid_enabled(reply: dict) -> tuple[bool | None, object]:
    """Pull the switch out of *both* reply shapes.

    The value arrives at `data.data`, which is sometimes a dict and sometimes a JSON
    string. Handling only one shape is how the first version reported "could not
    parse" while the answer was in the payload.
    """
    if not isinstance(reply, dict):
        return None, reply
    outer = reply.get("data")
    if not isinstance(outer, dict):
        return None, outer
    inner = outer.get("data")
    if isinstance(inner, str):
        try:
            import json as _json
            inner = _json.loads(inner)
        except Exception:  # noqa: BLE001
            return None, inner
    if isinstance(inner, dict):
        val = inner.get("enable")
        return (bool(val) if isinstance(val, bool) else None), inner
    return None, inner


@action(
    "avoidance_status",
    "查询机器狗自带的避障功能是否开启（不移动，只读）",
    settles=False,
)
async def avoidance_status(go2: Go2Controller) -> ActionResult:
    """Read the built-in avoidance switch.

    Reported verbatim, because the useful bit is not just on/off: if the robot
    cannot answer, that is different from "off" and the caller should know.
    """
    try:
        reply = await go2.get_avoidance()
    except Exception as exc:  # noqa: BLE001
        return ActionResult(action="avoidance_status", ok=False,
                            error=f"{type(exc).__name__}: {exc}")
    enabled, parsed = _avoid_enabled(reply)
    return ActionResult(
        action="avoidance_status",
        ok=enabled is not None,
        message=(f"自带避障当前：{'开启' if enabled else '关闭'}"
                 if enabled is not None else "查询返回了但读不出开关状态"),
        measured={"enabled": enabled, "parsed": parsed})


@action(
    "set_avoidance",
    "开关机器狗自带的避障功能。开启后它自己会在行走时避开障碍（不用我们逐次检测）",
    params_zh={"enable": "true 开启，false 关闭", "wait": "设置后等待秒数"},
    bounds={"wait": (0.0, 5.0)},
    settles=False,
)
async def set_avoidance(go2: Go2Controller, enable: bool = True,
                        wait: float = 0.5) -> ActionResult:
    """Enable or disable the robot's own avoidance.

    With this on, the robot corrects for obstacles itself while walking, which is the
    only practical answer to "cannot avoid while moving" -- our lidar check runs
    between actions, not during them.

    The setter does not reliably answer, so the switch is read back afterwards: the
    report says what the robot's state actually is, not merely that a command was
    sent.
    """
    await go2.set_avoidance(bool(enable))
    await asyncio.sleep(max(0.0, wait))
    readback = None
    try:
        readback, _ = _avoid_enabled(await go2.get_avoidance())
    except Exception:  # noqa: BLE001
        pass

    ok = readback is None or readback == bool(enable)
    msg = (f"自带避障已{'开启' if enable else '关闭'}"
           + ("" if readback is None else f"（回读：{'开启' if readback else '关闭'}）"))
    if readback is not None and readback != bool(enable):
        msg = (f"命令发了要{'开启' if enable else '关闭'}，但回读是"
               f"{'开启' if readback else '关闭'}，可能没生效")
    return ActionResult(action="set_avoidance", ok=ok, message=msg,
                        measured={"requested": bool(enable), "readback": readback})
