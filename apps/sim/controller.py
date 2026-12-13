"""
controller.py -- the virtual robot, as a drop-in for Go2Controller.

## Why subclass instead of reimplement

`Go2Controller` already contains all the protocol plumbing: `move_for` brackets a
move with `stop_move`, the action helpers translate degrees into a yaw rate, and every
sport command funnels through `_request`. Overriding just the two places that touch
hardware -- `_request` and the velocity publisher -- makes all 33 actions work in the
simulator without duplicating any of them, and guarantees the simulator cannot quietly
disagree with the real client about how an action is invoked.

## The imperfections, and why they are modelled this way

**Straight-line drift as curvature.** Measured: asked for 2 m the robot advanced
0.66 m and drifted 0.97 m; the user's figure is ~0.3 m of lateral travel per 2 m
forward. Modelled as the actual heading slowly rotating while walking at the
commanded speed, so the error grows with distance and long walks end on an arc. A
constant sideways velocity would instead look identical at every range, which is not
what the hardware does.

**Dropped commands are silent.** The reply is a success with `code 0`, exactly like
the real robot, and nothing happens. This is the most valuable failure to reproduce
because it is invisible: the agent reports it moved, and it did not. The simulator UI
shows the drop; the agent never sees it.

**Gyro bias is in the REPORTED pose only.** `true_pose` is physics; `odom_pose` is
what telemetry returns. The lidar builds its map from the believed pose, so the bias
turns into map smear on its own.

**The 25 Hz requirement is real.** If the publish interval exceeds `starve_after_s`
the robot simply does not move -- at 10 Hz it stands still on hardware, and reproducing
that here stops anyone from "optimising" the publish rate in a way that only works in
the simulator.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import random
import time
from typing import Any, Optional

from go2_agent import calibration as cal
from go2_agent.go2_core import Go2Controller

from .lidar import LidarSim
from .params import SimParams
from .world import FLOOR_Z_IN_BODY, Pose, World

# Postures, and the camera height that goes with each. Sitting really does lower the
# head -- that is the mechanism behind "sit down to see tall things", so it has to
# exist here or that behaviour cannot be tested.
POSTURE_CAMERA_Z = {
    "standing": 0.385,
    "sitting": 0.23,
    "prostrate": 0.10,
}
POSTURE_BY_CMD = {
    1001: "prostrate",   # Damp
    1002: "standing",    # BalanceStand
    1004: "standing",    # StandUp
    1005: "prostrate",   # StandDown
    1006: "standing",    # RecoveryStand
    1009: "sitting",     # Sit
    1010: "standing",    # RiseSit
    1003: "standing",    # StopMove -- verified on hardware: this drops out of a sit
}


class SimGo2Controller(Go2Controller):
    """A Go2 that walks badly, on schedule, in a room that does not exist."""

    def __init__(self, world: World, params: SimParams,
                 log: Optional[logging.Logger] = None) -> None:
        super().__init__(log=log or logging.getLogger("go2.sim"))
        self.world = world
        self.sp = params.resolved()
        self.rng = params.rng()

        # Physics truth vs what telemetry reports. A scanned scene need not have a
        # clear spot at the origin, so the world supplies its own start pose.
        spawn = getattr(self.world, "spawn", None) or Pose()
        self.true_pose = Pose(spawn.x, spawn.y, spawn.yaw)
        self._yaw_bias = math.radians(self.sp.motion.yaw_bias_deg)
        self._drift_sign = self.sp.motion.drift_sign

        self.posture = "standing"
        self._vx = self._vy = self._vyaw = 0.0
        self._target_v = (0.0, 0.0, 0.0)
        self._last_cmd_at = 0.0
        self._connected_at = time.time()

        # Counters the simulator UI shows and the agent never sees.
        self.stats = {"commands": 0, "dropped": 0, "collisions": 0,
                      "distance_m": 0.0, "turned_deg": 0.0}

        self.lidar = LidarSim(world, self.sp.lidar, self.rng)
        self._lidar_task: Optional[asyncio.Task] = None
        self._battery = 94.0

    # -- connection: always healthy ---------------------------------------

    @property
    def channel_open(self) -> bool:
        return True

    @property
    def is_alive(self) -> bool:
        return True

    @property
    def seconds_since_state(self) -> Optional[float]:
        return 0.0

    def check_alive(self, raise_on_dead: bool = True) -> bool:
        return True

    async def connect(self, timeout: float = 25.0, **kw: Any) -> None:
        self.log.info("sim: connected")
        if self._lidar_task is None or self._lidar_task.done():
            self._lidar_task = asyncio.create_task(self._lidar_loop())

    async def disconnect(self) -> None:
        if self._lidar_task is not None:
            self._lidar_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._lidar_task
            self._lidar_task = None
        self.log.info("sim: disconnected")

    # -- the believed pose ------------------------------------------------

    def odom_pose(self) -> Pose:
        """Where the robot thinks it is: truth plus the accumulated gyro bias."""
        t = time.time() - self._connected_at
        drift = math.radians(self.sp.motion.yaw_drift_deg_per_min) * (t / 60.0)
        yaw = self.true_pose.yaw - self._yaw_bias - drift * self._drift_sign
        return Pose(self.true_pose.x, self.true_pose.y, yaw)

    # -- lidar loop --------------------------------------------------------

    async def _lidar_loop(self) -> None:
        """Scan on a timer, independent of how often anyone asks for a picture.

        The real map accumulates whether or not someone is watching, which is why a
        person who walked through leaves a ghost even if the robot was idle.
        """
        while True:
            try:
                self.lidar.scan(self.true_pose, self.odom_pose(), time.time())
            except Exception as exc:  # noqa: BLE001
                self.log.warning("sim lidar scan failed: %s", exc)
            # Datasheet azimuth scan rate is 11 Hz; take it from the params so the
            # loop and the ray budget stay consistent if either changes.
            rate = max(1.0, float(getattr(self.lidar.params, 'scan_hz', 10.0)))
            await asyncio.sleep(1.0 / rate)

    # -- telemetry ---------------------------------------------------------

    @property
    def telemetry(self) -> dict[str, Any]:
        odom = self.odom_pose()
        return {
            "position": [round(odom.x, 3), round(odom.y, 3), 0.30],
            "rpy": [0.0, 0.0, round(odom.yaw, 5)],
            "velocity": [round(self._vx, 3), round(self._vy, 3),
                         round(self._vyaw, 3)],
            "imu_state": {"rpy": [0.0, 0.0, odom.yaw],
                          "temperature": 79},
            "mode": 0,
            "gait_type": 0,
            "sport_mode": self.posture,
            # MEASURED on hardware: 0.325 standing, 0.225 seated. The posture
            # actions verify themselves against this, so leaving it out makes them
            # report "could not confirm" instead of confirming.
            "body_height": round(self.body_height(), 4),
            "sim": True,
        }

    @property
    def lowstate(self) -> dict[str, Any]:
        return {
            "bms_state": {"soc": int(self._battery), "cycle": 11},
            "power_v": 29.6,
            "imu_temperature": 79,
            "motor_temperature_max": 41,
            "age_s": 0.0,
            "sim": True,
        }

    # -- sport commands ----------------------------------------------------

    async def _request(self, api_id: int, parameter: Optional[dict] = None,
                       topic: str = "SPORT_MOD", timeout: float = 3.0,
                       name: Optional[str] = None) -> dict[str, Any]:
        """Accept a sport command, and sometimes do nothing about it."""
        self.stats["commands"] += 1
        label = name or str(api_id)

        dropped = self.rng.random() < max(0.0, self.sp.motion.drop_probability)
        if dropped:
            self.stats["dropped"] += 1
            self.log.info("sim: DROPPED command %s (agent is not told)", label)
        else:
            if api_id in POSTURE_BY_CMD:
                self.posture = POSTURE_BY_CMD[api_id]
                if api_id == 1003:      # StopMove
                    self._vx = self._vy = self._vyaw = 0.0
                    self._target_v = (0.0, 0.0, 0.0)
            # Flips/jumps end upright; a gesture leaves the posture alone.

        # The real robot answers with code 0 whether or not anything happened.
        return {
            "type": "res",
            "topic": "rt/api/sport/response",
            "data": {"header": {"identity": {"api_id": api_id},
                                "status": {"code": 0}},
                     "data": ""},
            "sim_dropped": dropped,
        }

    async def get_motion_mode(self) -> tuple[Optional[str], dict]:
        return "mcf", {"sim": True}

    # -- motion ------------------------------------------------------------

    async def _move_publisher(self, vx: float, vy: float, vyaw: float) -> None:
        """Integrate the commanded velocity into the simulated world.

        Reproduces, in order: the publish-rate requirement, dropped commands,
        acceleration limits, the systematic turn radius, and collision.
        """
        m = self.sp.motion

        # 1. The publish-rate requirement. At 10 Hz the real robot does not move.
        interval = 1.0 / max(0.001, m.publish_hz)
        if m.enforce_publish_hz and interval > m.starve_after_s:
            self.log.warning(
                "sim: publish interval %.3fs > %.3fs, robot will not move "
                "(this is the real 25 Hz behaviour)", interval, m.starve_after_s)
            return

        # 2. A dropped command means this whole move does nothing.
        self.stats["commands"] += 1
        if self.rng.random() < max(0.0, m.drop_probability):
            self.stats["dropped"] += 1
            self.log.info("sim: DROPPED move (vx=%.2f) -- agent is not told", vx)
            return

        self._target_v = (vx, vy, vyaw)
        self._last_cmd_at = time.time()

        # 3. Integrate with acceleration limits and a curvature bias.
        dt = interval
        last = time.time()
        while True:
            now = time.time()
            if now - last < interval:
                await asyncio.sleep(max(0.0, interval - (now - last)))
                continue
            dt = min(0.25, now - last)
            last = now

            # Accelerate toward the target, clamped to the speed envelope.
            tvx = max(-m.max_speed_ms, min(m.max_speed_ms, self._target_v[0]))
            tvy = max(-m.max_speed_ms, min(m.max_speed_ms, self._target_v[1]))
            tvyaw = max(-m.max_vyaw, min(m.max_vyaw, self._target_v[2]))
            self._vx = _approach(self._vx, tvx, m.accel_ms2 * dt)
            self._vy = _approach(self._vy, tvy, m.accel_ms2 * dt)
            self._vyaw = _approach(self._vyaw, tvyaw, m.yaw_accel * dt)

            # Heading change: the commanded yaw, plus the systematic curvature that
            # makes a straight walk curve.
            yaw_delta = self._vyaw * dt
            speed = math.hypot(self._vx, self._vy)
            if speed > 0.02 and self._vx > 0:
                # Curvature chosen so that walking `d` metres drifts
                # `straight_drift_ratio * d` sideways: on a circular arc of radius R,
                # lateral offset after distance d is about d^2 / (2R), so
                # R = d / (2 * ratio) for a unit reference of d = 1 m.
                # Radius is derived from the measurement rather than from a
                # per-metre ratio: on an arc, lateral offset is d^2 / (2R), so a
                # ratio only means something at a stated distance.
                lateral = max(0.0, m.drift_lateral_m)
                over = max(0.1, m.drift_over_m)
                if lateral > 0:
                    radius = (over * over) / (2.0 * lateral)
                    yaw_delta += self._drift_sign * (self._vx * dt) / radius

            new_yaw = self.true_pose.yaw + yaw_delta
            step_x = (self._vx * math.cos(new_yaw) - self._vy * math.sin(new_yaw)) * dt
            step_y = (self._vx * math.sin(new_yaw) + self._vy * math.cos(new_yaw)) * dt

            candidate = Pose(self.true_pose.x + step_x,
                             self.true_pose.y + step_y, new_yaw)

            if self.sp.allow_collision:
                reason = self.world.collides(candidate)
                # Rotation also sweeps the body, so a turn can hit something a
                # translation would clear.
                if reason is None and abs(yaw_delta) > 1e-4:
                    reason = self.world.rotation_collides(
                        Pose(self.true_pose.x, self.true_pose.y, new_yaw))
                if reason is not None:
                    self.stats["collisions"] += 1
                    if self.sp.collision_stops:
                        self._vx = self._vy = self._vyaw = 0.0
                        # Rotation may still be possible if only translation was
                        # blocked, so try the yaw alone before giving up.
                        if self.world.rotation_collides(
                                Pose(self.true_pose.x, self.true_pose.y, new_yaw)):
                            self.log.info("sim: collision (%s), stopped", reason)
                            return
                        self.true_pose = Pose(self.true_pose.x, self.true_pose.y,
                                              new_yaw)
                        continue
                else:
                    self.stats["distance_m"] += math.hypot(step_x, step_y)
                    self.stats["turned_deg"] += math.degrees(abs(yaw_delta))
                    self.true_pose = candidate
            else:
                self.stats["distance_m"] += math.hypot(step_x, step_y)
                self.stats["turned_deg"] += math.degrees(abs(yaw_delta))
                self.true_pose = candidate

    async def stop_move(self, quiet: bool = False) -> None:
        self._target_v = (0.0, 0.0, 0.0)
        self._vx = self._vy = self._vyaw = 0.0
        # Real hardware: StopMove drops the robot out of a sit. Verified earlier in
        # this project, and the reason posture actions use settles=False.
        if self.posture == "sitting":
            self.posture = "standing"
        await super().stop_move(quiet=quiet)

    # -- what the simulator UI needs --------------------------------------

    def body_height(self) -> float:
        """Height of the body above the floor, by posture.

        Values from the hardware session that established `settles=False`.
        """
        return {"standing": 0.325, "sitting": 0.225, "prostrate": 0.10}.get(
            self.posture, 0.325)

    def reset_belief(self) -> None:
        """Put the believed pose back to its initial relationship with the truth.

        The bias is re-derived from the current parameters and the drift clock is
        restarted, so the reported heading equals the true heading plus (minus) the
        power-on offset and nothing else. Without this a "refresh" left the old offset
        and the already-accumulated drift in place.
        """
        self._yaw_bias = math.radians(self.sp.motion.yaw_bias_deg)
        self._connected_at = time.time()

    def apply_params(self, params) -> None:
        """Adopt a new parameter set, including the ones held as attributes.

        `yaw_bias_deg` is read once into `_yaw_bias`; without re-deriving it the
        parameter was inert and the slider that edits it did nothing observable.
        """
        self.sp = params
        self.lidar.params = params.lidar
        self.lidar.rng = params.rng()
        self.rng = params.rng()
        self._yaw_bias = math.radians(params.motion.yaw_bias_deg)
        self._drift_sign = params.motion.drift_sign

    def camera_pitch_deg(self) -> float:
        """Camera tilt for the current posture.

        Sitting tilts up steeply: the reason to sit is to see something taller than
        the frame allows while standing, and lowering the head without tilting up
        would just show more floor.
        """
        cam = self.sp.camera
        return cam.sitting_pitch_deg if self.posture == "sitting" else cam.pitch_deg

    def camera_height(self) -> float:
        return POSTURE_CAMERA_Z.get(self.posture, 0.385)

    def snapshot(self) -> dict[str, Any]:
        """Truth, belief and counters. God view only -- never sent to the agent."""
        odom = self.odom_pose()
        return {
            "true": {"x": round(self.true_pose.x, 3),
                     "y": round(self.true_pose.y, 3),
                     "yaw_deg": round(math.degrees(self.true_pose.yaw), 2)},
            "odom": {"x": round(odom.x, 3), "y": round(odom.y, 3),
                     "yaw_deg": round(math.degrees(odom.yaw), 2)},
            "yaw_error_deg": round(
                math.degrees(self.true_pose.yaw - odom.yaw), 2),
            "posture": self.posture,
            "velocity": [round(self._vx, 3), round(self._vy, 3),
                         round(self._vyaw, 3)],
            "stats": dict(self.stats),
            "lidar": self.lidar.status(),
            "battery": round(self._battery, 1),
        }


def _approach(current: float, target: float, max_delta: float) -> float:
    """Move `current` toward `target` by at most `max_delta`."""
    if abs(target - current) <= max_delta:
        return target
    return current + math.copysign(max_delta, target - current)
