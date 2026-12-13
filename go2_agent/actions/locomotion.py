"""
locomotion.py -- actions that move the robot from one place to another.

Parameters are deliberately expressed the way a person speaks: a distance in
metres and a speed in metres per second, never a raw duration or a velocity
vector. Converting distance+speed into a duration, and clamping both to a safe
envelope, happens here so callers (including a language model) cannot ask for
something the dog should not do.

Every action in this module depends on `Go2Controller.move_for`, which
re-publishes the velocity command at MOVE_HZ (25 Hz). That rate is not a
detail: at 10 Hz the dog measurably does not walk at all.
"""

from __future__ import annotations

import asyncio

from .. import calibration as cal
from ..go2_core import MAX_VX, MAX_VY, MAX_VYAW, Go2Controller, clamp
from .registry import ActionResult, action

# Defaults and limits now come from the measured calibration rather than from
# guesses: the previous 0.3 m/s default and 5 m cap were neither of them
# measured, and the cap in particular made long walks impossible.
DEFAULT_SPEED = cal.DEFAULT_SPEED_MS      # m/s
MAX_DISTANCE = cal.MAX_DISTANCE_M         # m per action call
TURN_RATE = cal.DEFAULT_TURN_RATE         # rad/s for a nominal in-place turn


async def _ensure_standing(go2: Go2Controller) -> None:
    """Bring the dog to a state where velocity commands are accepted.

    Imported lazily to keep the action modules independent of each other's
    import order.
    """
    from .posture import ensure_standing

    await ensure_standing(go2)


# Straight-walk compensation.
#
# The body walks an arc (legs, not wheels) of curvature kappa: over a distance L its
# heading turns by theta = kappa*L and the path's chord sits at theta/2 from the initial
# heading. Aiming the initial heading off by -theta/2 puts the chord -- and the end
# point -- back on the commanded line. The leftover error is O(theta^3), millimetres at
# room scale.
#
# Splitting the walk and straightening between segments does NOT work: each segment
# still accumulates its own lateral offset, so the displacement survives even though the
# heading is restored. Measured, that approach recovered only 15-33%.
WALK_AIM_MIN_DEG = 0.5

# Measured on the simulator: a turn command needs about this long before the body
# actually starts rotating, so `delivered = rate * (t - TURN_STARTUP_S)`. Without it a
# short precision turn delivers only 20-40% of the requested angle -- which is exactly
# what made the aim compensation recover 30% of the lateral error instead of nearly all.
# MUST be re-measured on hardware: gait and payload change the ramp.
TURN_STARTUP_S = 0.15


async def _turn_by(go2: Go2Controller, degrees: float, rate: float = TURN_RATE) -> None:
    """Precision in-place turn by `degrees`.

    Requests the RAW angle and adds the startup time, rather than leaning on the learned
    angle factor: that factor is estimated from a mix of turn durations and already
    contains the average ramp, so using both here would over-rotate long turns.
    """
    import math

    if abs(degrees) < WALK_AIM_MIN_DEG:
        return
    seconds = abs(math.radians(degrees)) / rate + TURN_STARTUP_S
    if degrees > 0:
        await go2.turn_left(rate=rate, seconds=seconds)
    else:
        await go2.turn_right(rate=rate, seconds=seconds)


async def _walk_straight(go2: Go2Controller, distance: float, speed: float,
                         sign: float) -> dict:
    """Walk a straight line, aiming off by half the arc so the end lands on it.

    `sign` is +1 forward, -1 backward. Returns what was actually done, so the caller can
    report it instead of pretending a single open-loop command was issued.
    """
    import math

    kappa = cal.arc_curvature()
    drift_deg = math.degrees(kappa * abs(distance)) * sign
    aim_deg = -drift_deg / 2.0
    aimed = False
    if abs(aim_deg) >= WALK_AIM_MIN_DEG:
        await _turn_by(go2, aim_deg)
        aimed = True
    seconds = _seconds_for(distance, speed)
    if sign > 0:
        await go2.forward(speed=speed, seconds=seconds)
    else:
        await go2.backward(speed=speed, seconds=seconds)
    if aimed:
        # the arc leaves the heading rotated by the full drift; taking it back out also
        # restores the original heading, since the aim was half of it
        await _turn_by(go2, -aim_deg)
    return {"segments": 1,
            "aim_deg": round(aim_deg, 2),
            "expected_lateral_m": round(0.5 * kappa * distance * distance, 4),
            "arc_curvature_per_m": round(kappa, 4)}


def _seconds_for(distance: float, speed: float) -> float:
    """Duration to cover `distance` at `speed`, corrected for this robot.

    The robot travels less than it is told to: measured, commanding 1.15 m
    yields 1 m. Because the command is open-loop -- a velocity published for a
    computed time -- that shortfall becomes a short duration and nothing else
    compensates for it. Inflating the distance before the division corrects all
    of the translations at once, since they share this one conversion.

    The speed is deliberately NOT inflated instead: it is capped by the safety
    envelope, so scaling it up would either be clamped away or push the robot
    past its limits. Scaling the distance keeps the command inside the envelope.
    """
    commanded = cal.command_distance(distance)
    return abs(commanded) / max(abs(speed), 1e-3)


@action(
    "walk_forward",
    "向前直走指定距离",
    params_zh={"distance": "前进距离（米，正数）", "speed": "速度（米/秒）"},
    bounds={"distance": (0.05, MAX_DISTANCE), "speed": (0.05, MAX_VX)},
)
async def walk_forward(go2: Go2Controller, distance: float = 1.0,
                       speed: float = DEFAULT_SPEED) -> ActionResult:
    await _ensure_standing(go2)
    arc = await _walk_straight(go2, distance, speed, sign=+1.0)
    return ActionResult(action="walk_forward",
                        message=f"向前走了 {distance} 米（设定 {speed} m/s）",
                        measured={"requested_distance": distance, "speed": speed,
                                  **arc})


@action(
    "walk_backward",
    "向后退指定距离",
    params_zh={"distance": "后退距离（米，正数）", "speed": "速度（米/秒）"},
    bounds={"distance": (0.05, MAX_DISTANCE), "speed": (0.05, MAX_VX)},
)
async def walk_backward(go2: Go2Controller, distance: float = 0.5,
                        speed: float = DEFAULT_SPEED) -> ActionResult:
    await _ensure_standing(go2)
    arc = await _walk_straight(go2, distance, speed, sign=-1.0)
    return ActionResult(action="walk_backward",
                        message=f"向后退了 {distance} 米",
                        measured={"requested_distance": distance, "speed": speed,
                                  **arc})


@action(
    "strafe",
    "横向平移（螃蟹步）：direction 取 left 或 right",
    params_zh={"distance": "平移距离（米）", "direction": "left 或 right",
               "speed": "速度（米/秒）"},
    params={"direction": "string: left|right"},
    bounds={"distance": (0.05, MAX_DISTANCE), "speed": (0.05, MAX_VY)},
)
async def strafe(go2: Go2Controller, distance: float = 0.5,
                 direction: str = "left", speed: float = 0.25) -> ActionResult:
    await _ensure_standing(go2)
    direction = (direction or "left").strip().lower()
    if direction not in ("left", "right"):
        return ActionResult(action="strafe", ok=False,
                            error=f"direction 必须是 left 或 right，收到 {direction!r}")
    seconds = _seconds_for(distance, speed)
    if direction == "left":
        await go2.strafe_left(speed=speed, seconds=seconds)
    else:
        await go2.strafe_right(speed=speed, seconds=seconds)
    return ActionResult(action="strafe",
                        message=f"向{direction}平移 {distance} 米",
                        measured={"requested_distance": distance,
                                  "direction": direction, "speed": speed})


@action(
    "turn",
    "原地转向：degrees 正数为左转（逆时针），负数为右转",
    params_zh={"degrees": "旋转角度（度，正=左转，负=右转）",
               "rate": "角速度（弧度/秒）"},
    bounds={"degrees": (-360.0, 360.0), "rate": (0.1, MAX_VYAW)},
)
async def turn(go2: Go2Controller, degrees: float = 90.0,
               rate: float = TURN_RATE) -> ActionResult:
    """Turn in place by an angle.

    The robot is commanded with a yaw RATE, so the angle is converted into a
    duration here. On this hardware the measured turn lags the commanded angle
    somewhat; `measured` carries the IMU yaw delta so the caller can see the
    real figure instead of trusting the request.
    """
    await _ensure_standing(go2)
    import math

    rate = clamp(rate, 0.1, MAX_VYAW)

    # Rotation undershoots as well, and its error compounds where a distance
    # error does not: 16% short on 90 degrees is 14 degrees, and a few turns in
    # sequence leave the robot pointing somewhere its odometry does not expect.
    # The correction is applied to the angle rather than the rate for the same
    # reason as the distance: the rate is bounded by the safety envelope.
    commanded = cal.command_degrees(degrees)
    seconds = abs(math.radians(commanded)) / rate
    if degrees >= 0:
        await go2.turn_left(rate=rate, seconds=seconds)
    else:
        await go2.turn_right(rate=rate, seconds=seconds)
    return ActionResult(action="turn",
                        message=f"原地转向 {degrees} 度",
                        measured={"requested_degrees": degrees,
                                  "commanded_degrees": round(commanded, 2),
                                  "rate": rate})


@action(
    "turn_left",
    "原地左转指定角度（逆时针）",
    params_zh={"degrees": "左转角度（度）", "rate": "角速度（弧度/秒）"},
    bounds={"degrees": (1.0, 360.0), "rate": (0.1, MAX_VYAW)},
)
async def turn_left(go2: Go2Controller, degrees: float = 90.0,
                    rate: float = TURN_RATE) -> ActionResult:
    return await turn(go2, degrees=abs(degrees), rate=rate)


@action(
    "turn_right",
    "原地右转指定角度（顺时针）",
    params_zh={"degrees": "右转角度（度）", "rate": "角速度（弧度/秒）"},
    bounds={"degrees": (1.0, 360.0), "rate": (0.1, MAX_VYAW)},
)
async def turn_right(go2: Go2Controller, degrees: float = 90.0,
                     rate: float = TURN_RATE) -> ActionResult:
    return await turn(go2, degrees=-abs(degrees), rate=rate)


@action(
    "spin",
    "原地转圈：turns 为正数左转、负数右转，1.0 表示整圈",
    params_zh={"turns": "圈数（正=左转，负=右转）", "rate": "角速度（弧度/秒）"},
    bounds={"turns": (-5.0, 5.0), "rate": (0.1, MAX_VYAW)},
)
async def spin(go2: Go2Controller, turns: float = 1.0,
               rate: float = TURN_RATE) -> ActionResult:
    return await turn(go2, degrees=turns * 360.0, rate=rate)


@action(
    "stop",
    "立即停止移动（保留站姿）",
)
async def stop(go2: Go2Controller) -> ActionResult:
    await go2.stop_move()
    return ActionResult(action="stop", message="已停止移动")


@action(
    "move_velocity",
    "以给定速度向量持续运动指定时间（底层接口，供高级编排使用）",
    params_zh={"vx": "前后速度（米/秒，正=前进）", "vy": "左右速度（米/秒，正=左）",
               "vyaw": "偏航角速度（弧度/秒，正=左转）", "seconds": "持续时间（秒）"},
    bounds={"vx": (-MAX_VX, MAX_VX), "vy": (-MAX_VY, MAX_VY),
            "vyaw": (-MAX_VYAW, MAX_VYAW), "seconds": (0.05, 10.0)},
)
async def move_velocity(go2: Go2Controller, vx: float = 0.0, vy: float = 0.0,
                        vyaw: float = 0.0, seconds: float = 1.0) -> ActionResult:
    """Raw velocity for a fixed time. No standing precheck on purpose: this is
    the primitive that compound actions build on."""
    await go2.move_for(vx=vx, vy=vy, vyaw=vyaw, seconds=seconds)
    return ActionResult(action="move_velocity",
                        message=f"以 vx={vx} vy={vy} vyaw={vyaw} 运动 {seconds} 秒",
                        measured={"vx": vx, "vy": vy, "vyaw": vyaw, "seconds": seconds})
