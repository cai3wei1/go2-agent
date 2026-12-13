"""
tricks.py -- expressive actions and acrobatics.

Two groups, and the split matters:

  * safe gestures (hello, stretch, content, heart, dance) -- demo material;
  * acrobatics (flips, jumps, pounces, handstand) -- marked `dangerous=True`
    where appropriate, so `run_action` refuses to run them unless the caller
    supplies a confirmation callback.

----------------------------------------------------------------------------
api_id spaces -- read this before adding an action here
----------------------------------------------------------------------------

The Go2 has two id spaces that share the same topic
(`rt/api/sport/request`) but mean different things. This robot reports motion
mode `mcf`, and asking it to switch to `normal` is rejected with status 7004,
so **MCF ids are the ones that actually work here**.

The trap: several ids are identical in both spaces (Hello 1016, Stretch 1017,
Content 1020, Dance1/2 1022/1023), which makes a wrong-space command look like
it "should" work. The acrobatics differ:

    action      normal   MCF
    BackFlip    1044     2043
    HandStand   --       2044     (normal mode used StandOut 1039)
    LeftFlip    1042     2041
    FrontJump   1031     1031     (same)

That mismatch is exactly why the flips and the handstand did nothing while
hello and the dances worked: those commands were sent with normal-space ids to
a robot running MCF. Anything added here must be checked against
`SPORT_CMD_MCF` first.

Removed on hardware evidence (the robot silently ignores them):
  * `wiggle_hips` (WiggleHips 1033) and `moonwalk` (MoonWalk 1305) -- neither
    produces any motion on this firmware;
  * `right_flip` -- the MCF table only defines `LeftFlip` (2041), and the
    normal-space `RightFlip` (1043) was ignored too, so this firmware appears
    to have no right flip at all.
"""

from __future__ import annotations

import asyncio

from unitree_webrtc_connect.constants import SPORT_CMD, SPORT_CMD_MCF

from ..go2_core import Go2Controller
from .registry import ActionResult, action


def mcf(name: str, fallback: str | None = None) -> int:
    """Resolve an MCF api_id, optionally falling back to a normal-space one.

    Preferring the MCF table everywhere keeps a single rule: this robot runs
    MCF, so look ids up there. The fallback exists for ids that only appear in
    the normal table, and it is explicit at each call site rather than silent.
    """
    if name in SPORT_CMD_MCF:
        return SPORT_CMD_MCF[name]
    if fallback is not None and fallback in SPORT_CMD:
        return SPORT_CMD[fallback]
    raise KeyError(
        f"no MCF api_id for {name!r}"
        + (f" and no normal-space fallback {fallback!r}" if fallback else "")
    )


# --------------------------------------------------------------------------
# gestures
# --------------------------------------------------------------------------

@action(
    "hello",
    "打招呼：抬起前腿做出挥手动作",
    params_zh={"wait": "动作结束后等待几秒"},
    bounds={"wait": (0.0, 10.0)},
    settles=False,
)
async def hello(go2: Go2Controller, wait: float = 2.5) -> ActionResult:
    await go2._request(SPORT_CMD["Hello"], name="Hello")
    await asyncio.sleep(wait)
    return ActionResult(action="hello", message="已挥手打招呼")


@action(
    "stretch",
    "伸懒腰：前后伸展身体",
    params_zh={"wait": "动作结束后等待几秒"},
    bounds={"wait": (0.0, 10.0)},
    settles=False,
)
async def stretch(go2: Go2Controller, wait: float = 3.0) -> ActionResult:
    await go2._request(SPORT_CMD["Stretch"], name="Stretch")
    await asyncio.sleep(wait)
    return ActionResult(action="stretch", message="已伸懒腰")


@action(
    "content",
    "卖萌/撒娇动作",
    params_zh={"wait": "动作结束后等待几秒"},
    bounds={"wait": (0.0, 10.0)},
    settles=False,
)
async def content(go2: Go2Controller, wait: float = 3.0) -> ActionResult:
    await go2._request(SPORT_CMD["Content"], name="Content")
    await asyncio.sleep(wait)
    return ActionResult(action="content", message="已做撒娇动作")


@action(
    "heart",
    "比心：用前腿做出比心手势",
    params_zh={"wait": "动作结束后等待几秒"},
    bounds={"wait": (0.0, 10.0)},
    settles=False,
)
async def heart(go2: Go2Controller, wait: float = 3.0) -> ActionResult:
    # MCF calls this one "Heart" (1036), which is the same value as the normal
    # space's FingerHeart -- looked up via mcf() anyway so the rule holds.
    await go2._request(mcf("Heart", "FingerHeart"), name="Heart")
    await asyncio.sleep(wait)
    return ActionResult(action="heart", message="已比心")


@action(
    "dance",
    "跳舞：which 为 1 或 2，选择舞蹈 1 / 舞蹈 2",
    params_zh={"which": "1 或 2", "wait": "动作结束后等待几秒"},
    bounds={"which": (1, 2), "wait": (0.0, 30.0)},
    settles=False,
)
async def dance(go2: Go2Controller, which: int = 1, wait: float = 0.0) -> ActionResult:
    """Dance for the requested track.

    The two dances need different amounts of time before the robot is ready for
    the next command, so each gets its own default: dance 2 runs about twice as
    long as dance 1.
    """
    which = int(which)
    if which == 1:
        api_id, name, default_wait = mcf("Dance1"), "Dance1", 8.0
    elif which == 2:
        api_id, name, default_wait = mcf("Dance2"), "Dance2", 16.0
    else:
        return ActionResult(action="dance", ok=False,
                            error=f"which 必须是 1 或 2，收到 {which}")

    effective_wait = wait if wait > 0 else default_wait
    await go2._request(api_id, name=name)
    await asyncio.sleep(effective_wait)
    return ActionResult(action="dance", message=f"已跳{which}号舞",
                        measured={"which": which, "waited_s": effective_wait})


@action(
    "handstand",
    "倒立/前腿离地站立",
    params_zh={"enable": "True 进入，False 退出", "wait": "动作结束后等待几秒"},
    params={"enable": "boolean: True 进入，False 退出"},
    bounds={"wait": (0.0, 20.0)},
    settles=False,
)
async def handstand(go2: Go2Controller, enable: bool = True,
                    wait: float = 4.0) -> ActionResult:
    """Enter or leave the handstand posture.

    Uses the MCF id (2044). The normal-space equivalent was `StandOut` (1039),
    which this robot silently ignored -- it runs MCF, so that id means nothing
    to it.
    """
    api_id = mcf("HandStand", "StandOut")
    await go2._request(api_id, parameter={"data": bool(enable)}, name="HandStand")
    await asyncio.sleep(wait)
    state = "进入" if enable else "退出"
    return ActionResult(action="handstand", message=f"已{state}倒立姿态",
                        measured={"enable": bool(enable), "api_id": api_id})


# --------------------------------------------------------------------------
# acrobatics -- gated behind confirmation by run_action()
# --------------------------------------------------------------------------

@action(
    "backflip",
    "后空翻（危险动作，需要周围有充足空间）",
    params_zh={"wait": "动作结束后等待几秒"},
    bounds={"wait": (0.0, 20.0)},
    dangerous=True,
    settles=False,
)
async def backflip(go2: Go2Controller, wait: float = 5.0) -> ActionResult:
    api_id = mcf("BackFlip")          # 2043 in MCF, not 1044
    ret = await go2._request(api_id, parameter={"data": True}, name="BackFlip")
    await asyncio.sleep(wait)
    return ActionResult(action="backflip", message="已执行后空翻",
                        measured={"api_id": api_id, "reply": ret or None})


@action(
    "left_flip",
    "左侧翻（危险动作，需要周围有充足空间）",
    params_zh={"wait": "动作结束后等待几秒"},
    bounds={"wait": (0.0, 20.0)},
    dangerous=True,
    settles=False,
)
async def left_flip(go2: Go2Controller, wait: float = 5.0) -> ActionResult:
    api_id = mcf("LeftFlip")          # 2041 in MCF, not 1042
    ret = await go2._request(api_id, name="LeftFlip")
    await asyncio.sleep(wait)
    return ActionResult(action="left_flip", message="已执行左侧翻",
                        measured={"api_id": api_id, "reply": ret or None})


@action(
    "front_jump",
    "前跳（危险动作，需要前方空间）",
    params_zh={"wait": "动作结束后等待几秒"},
    bounds={"wait": (0.0, 20.0)},
    dangerous=True,
    settles=False,
)
async def front_jump(go2: Go2Controller, wait: float = 5.0) -> ActionResult:
    api_id = mcf("FrontJump")         # 1031 in both spaces
    ret = await go2._request(api_id, name="FrontJump")
    await asyncio.sleep(wait)
    return ActionResult(action="front_jump", message="已执行前跳",
                        measured={"api_id": api_id, "reply": ret or None})


@action(
    "front_pounce",
    "前扑（危险动作，需要前方空间）",
    params_zh={"wait": "动作结束后等待几秒"},
    bounds={"wait": (0.0, 20.0)},
    dangerous=True,
    settles=False,
)
async def front_pounce(go2: Go2Controller, wait: float = 5.0) -> ActionResult:
    api_id = mcf("FrontPounce")       # 1032 in both spaces
    ret = await go2._request(api_id, name="FrontPounce")
    await asyncio.sleep(wait)
    return ActionResult(action="front_pounce", message="已执行前扑",
                        measured={"api_id": api_id, "reply": ret or None})
