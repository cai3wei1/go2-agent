"""
lidar.py -- keeps the newest lidar frame, already transformed into the body frame.

The pipeline, end to end:

    rt/utlidar/voxel_map_compressed   compressed occupancy grid, ~8 Hz, ~23k points
        -> LidarDecoder               -> (N,3) points in the odom frame
        -> to_body_frame              -> (N,3) points relative to the robot, +x forward
        -> obstacles.analyse          -> per-sector nearest distances

The pose comes from `rt/utlidar/robot_pose` (with the sport-state telemetry as a
fallback), because the cloud is in the odom frame and turning it into "what is in
front of me" needs the robot's position and heading in that same frame.

Two behaviours that matter for a robot that moves:

  * **Frames can be stale.** A report is timestamped; `report()` refuses to serve
    one older than `max_age_s`, and says so, rather than reporting the distances
    from an unknown moment as if they were current.

  * **Unknown is not clear.** When the lidar has not delivered anything, or a
    direction has no returns, the answer is `None`. The safety layer must treat
    that as "do not know", never as "empty".
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass
from typing import Any, Optional

from .decoder import LidarDecoder, PointCloud
from .frame import pose_from_robot_pose, to_body_frame, yaw_from_rpy_state
from .obstacles import ObstacleReport, analyse, clearance, path_blocked

log = logging.getLogger("go2.lidar")

# The library's topic names, imported lazily so this module can be unit-tested
# without the WebRTC dependency (which exists only in the WSL environment).
_TOPICS = {
    "ULIDAR_SWITCH": "rt/utlidar/switch",
    "ULIDAR_ARRAY": "rt/utlidar/voxel_map_compressed",
    "ROBOTODOM": "rt/utlidar/robot_pose",
    "ULIDAR_STATE": "rt/utlidar/lidar_state",
}


@dataclass
class Pose:
    x: float
    y: float
    yaw: Optional[float]
    received_at: float
    source: str

    @property
    def age_s(self) -> float:
        return time.monotonic() - self.received_at


@dataclass
class LidarStatus:
    running: bool
    frames: int
    last_frame_age_s: Optional[float]
    pose_age_s: Optional[float]
    decoder: dict[str, Any]
    lidar_state: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "frames": self.frames,
            "last_frame_age_s": (round(self.last_frame_age_s, 2)
                                 if self.last_frame_age_s is not None else None),
            "pose_age_s": (round(self.pose_age_s, 2)
                           if self.pose_age_s is not None else None),
            "decoder": self.decoder,
            "lidar_state": self.lidar_state,
        }


class Go2Lidar:
    """Owns the lidar subscription and serves body-frame obstacle reports."""

    def __init__(self, controller: Any, on_state: Optional[Any] = None) -> None:
        self.controller = controller
        self.decoder = LidarDecoder()
        self.max_age_s = 2.0
        self.pose_max_age_s = 3.0
        self._pose: Optional[Pose] = None
        self._cloud: Optional[PointCloud] = None
        self._lidar_state: Optional[dict[str, Any]] = None
        self._last_body: Optional[Any] = None
        self._on_state = on_state
        self.frames = 0
        self.transformed = 0
        self.pose_messages = 0
        self.running = False
        self._subscribed = False

    # -- lifecycle --------------------------------------------------------

    async def start(self) -> None:
        """Turn the lidar on and subscribe. Safe to call more than once."""
        if self._subscribed:
            return

        dc = self.controller.conn.datachannel

        # THE critical step, and the one that was missing for a long time.
        #
        # `WebRTCDataChannel.__init__` sets the lidar decoder to **libvoxel**:
        #
        #     self.set_decoder(decoder_type = 'libvoxel')
        #
        # and for utlidar topics `deal_array_buffer_for_normal` decodes the payload
        # with that decoder *before* dispatching to subscribers. The libvoxel path
        # returns a mujoco mesh -- {positions, uvs, indices, point_count,
        # face_count} -- whose `positions` are not coordinates (interpreting them
        # as float32 yields NaN / 0.0 / 2.0e38, and the two counts disagree:
        # point_count 32252 vs face_count 47538 vs 142614 floats).
        #
        # The `native` decoder returns the actual point cloud:
        #     {"points": ndarray (N,3) in metres}
        #
        # The published usage example calls `set_decoder('native')` before
        # subscribing for exactly this reason. Skipping it is why the callback
        # kept receiving a mesh. Setting it here, before subscribing, means the
        # library hands us real points and no buffer hook is needed at all.
        try:
            dc.set_decoder("native")
            log.info("lidar decoder set to native (libvoxel returns a mesh, not points)")
        except Exception as exc:  # noqa: BLE001
            log.warning("could not set the native lidar decoder: %s: %s",
                        type(exc).__name__, exc)

        # Bulk lidar data is dropped unless traffic saving is disabled; this has
        # to happen before subscribing.
        with contextlib.suppress(Exception):
            await dc.disableTrafficSaving(True)

        dc.pub_sub.subscribe(_TOPICS["ULIDAR_ARRAY"], self._on_cloud)
        dc.pub_sub.subscribe(_TOPICS["ROBOTODOM"], self._on_pose)
        dc.pub_sub.subscribe(_TOPICS["ULIDAR_STATE"], self._on_lidar_state)

        # The switch is what actually starts the sensor spinning.
        from unitree_webrtc_connect.constants import DATA_CHANNEL_TYPE
        with contextlib.suppress(Exception):
            dc.pub_sub.publish_without_callback(
                _TOPICS["ULIDAR_SWITCH"], "on", DATA_CHANNEL_TYPE["REQUEST"])

        self._subscribed = True
        self.running = True
        log.info("lidar started")

    async def stop(self) -> None:
        """Switch the sensor off so it stops drawing power and bandwidth."""
        if not self._subscribed:
            return
        with contextlib.suppress(Exception):
            from unitree_webrtc_connect.constants import DATA_CHANNEL_TYPE
            self.controller.conn.datachannel.pub_sub.publish_without_callback(
                _TOPICS["ULIDAR_SWITCH"], "off", DATA_CHANNEL_TYPE["REQUEST"])
        with contextlib.suppress(Exception):
            self.controller.conn.datachannel.pub_sub.unsubscribe(_TOPICS["ULIDAR_ARRAY"])
        self._subscribed = False
        self.running = False
        log.info("lidar stopped")

    # -- callbacks --------------------------------------------------------

    def _on_pose(self, message: Any) -> None:
        pose = pose_from_robot_pose(message or {})
        self.pose_messages += 1
        if pose is None:
            return
        yaw = pose.get("yaw")
        if yaw is None:
            # Fall back to the sport-state IMU when robot_pose has no orientation.
            tel = getattr(self.controller, "telemetry", None) or {}
            yaw = yaw_from_rpy_state(tel.get("imu_state") or {})
        self._pose = Pose(pose["x"], pose["y"], yaw, time.monotonic(),
                          "robot_pose")

    def _on_lidar_state(self, message: Any) -> None:
        data = ((message or {}).get("data") or {})
        # Keep a trimmed copy: the raw message is large and mostly firmware noise.
        self._lidar_state = {
            k: data.get(k) for k in
            ("error_state", "cloud_frequency", "cloud_packet_loss_rate",
             "dirty_percentage", "software_version", "imu_frequency")
            if k in data
        }
        if self._on_state:
            with contextlib.suppress(Exception):
                self._on_state(self._lidar_state)

    def _on_cloud(self, message: Any) -> None:
        cloud = self.decoder.decode(message or {}, received_at=time.monotonic())
        if cloud is None or cloud.empty:
            return
        self.frames += 1
        self._cloud = cloud

        pose = self._pose
        if pose is None or pose.age_s > self.pose_max_age_s:
            # Without a fresh pose the cloud cannot be placed relative to the
            # robot, and reporting odom-frame distances as body-frame distances
            # would point the robot at the wrong obstacle. Skip the transform.
            return
        try:
            body = to_body_frame(cloud.points, pose.x, pose.y, pose.yaw or 0.0)
        except Exception as exc:  # noqa: BLE001
            log.warning("body-frame transform failed: %s", exc)
            return
        self._last_body = body
        self.transformed += 1

    # -- queries ----------------------------------------------------------

    @property
    def frame_age_s(self) -> Optional[float]:
        if self._cloud is None:
            return None
        return max(0.0, time.monotonic() - self._cloud.received_at)

    @property
    def pose_age_s(self) -> Optional[float]:
        return None if self._pose is None else self._pose.age_s

    def sample_age_s(self) -> Optional[float]:
        """Age of the transformed sample actually used for answers."""
        if self._last_body is None or self._cloud is None:
            return None
        return max(0.0, time.monotonic() - self._cloud.received_at)

    def status(self) -> LidarStatus:
        return LidarStatus(
            running=self.running,
            frames=self.frames,
            last_frame_age_s=self.frame_age_s,
            pose_age_s=self.pose_age_s,
            decoder=self.decoder.stats(),
            lidar_state=self._lidar_state,
        )

    def report(self, max_age_s: Optional[float] = None,
               **kwargs: Any) -> tuple[Optional[ObstacleReport], str]:
        """Body-frame obstacle report, or (None, reason) when unusable."""
        limit = self.max_age_s if max_age_s is None else max_age_s
        age = self.sample_age_s()
        if self._last_body is None:
            return None, ("雷达还没有可用点云（可能刚开启，需要几秒；"
                          "或没有收到机器人位姿，无法转到机体坐标系）")
        if age is not None and age > limit:
            return None, f"雷达点云已过期（{age:.1f}s > {limit}s），不能当作当前状态"
        rep = analyse(self._last_body, frame="body", **kwargs)
        return rep, "ok"

    def clearance(self, direction: str = "front",
                  half_angle_deg: float = 30.0) -> dict[str, Any]:
        """Room in one direction, in the body frame."""
        age = self.sample_age_s()
        if self._last_body is None:
            return {"direction": direction, "distance_m": None, "known": False,
                    "reason": "雷达没有可用点云"}
        if age is not None and age > self.max_age_s:
            return {"direction": direction, "distance_m": None, "known": False,
                    "reason": f"点云过期 {age:.1f}s"}
        c = clearance(self._last_body, direction, half_angle_deg)
        out = c.to_dict()
        out["age_s"] = round(age, 2) if age is not None else None
        return out

    def path_blocked(self, half_angle_deg: float = 25.0,
                     min_clearance_m: float = 0.6) -> dict[str, Any]:
        """Whether the robot can drive forward, with the reason."""
        age = self.sample_age_s()
        if self._last_body is None:
            return {"blocked": None, "reason": "雷达没有可用点云，无法判断（未知 ≠ 安全）",
                    "clearance_m": None}
        if age is not None and age > self.max_age_s:
            return {"blocked": None,
                    "reason": f"点云过期 {age:.1f}s，无法判断（未知 ≠ 安全）",
                    "clearance_m": None}
        out = path_blocked(self._last_body, half_angle_deg, min_clearance_m)
        out["age_s"] = round(age, 2) if age is not None else None
        out["points"] = int(self._last_body.shape[0])
        return out
