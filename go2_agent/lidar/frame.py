"""
frame.py -- convert the lidar cloud from the odom (world) frame into the body frame.

Why this is necessary, established by measurement rather than assumption:

  * `rt/utlidar/robot_pose` carries `header.frame_id = "odom"`, so the voxel map
    is in the odometry frame.
  * A captured frame spanned x[-1.125, 5.225], y[-4.475, 1.875] while the robot
    itself stood at about (2.06, -1.24) -- i.e. the robot is *inside* the cloud's
    extent but nowhere near its centre. A body-frame cloud would always have the
    robot at the origin.
  * The same position is available two ways (`rt/utlidar/robot_pose` and the
    sport-state `position` field) and the two agreed: [1.90, -1.08, 0.30] vs
    (2.06, -1.24, 0.31) around the same moment.

Transforming is then a standard rigid-body operation:

    p_body = R(yaw)^T @ (p_odom - t_robot)

Yaw-only is deliberate. The robot walks on a floor; using the full quaternion
would tilt the cloud by the body's pitch and roll, so "forward" would tilt with
the dog's gait and obstacles would appear and disappear as it rocked. Yaw is what
matters for "which way am I facing", and roll/pitch are noise here.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Optional

log = logging.getLogger("go2.lidar.frame")


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    """Yaw (radians) from a quaternion, for a robot on a level floor.

    Standard formula, and worth writing out because the field order in the
    robot's message is easy to get wrong: `robot_pose.pose.orientation` is
    {x, y, z, w}, not {w, x, y, z}.
    """
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def yaw_from_rpy_state(imu_state: dict[str, Any]) -> Optional[float]:
    """Fallback yaw from the sport-state IMU rpy triple.

    Useful when robot_pose is unavailable: the telemetry also carries an
    orientation, and having two independent sources means a missing one is not
    fatal.
    """
    rpy = (imu_state or {}).get("rpy")
    if isinstance(rpy, (list, tuple)) and len(rpy) >= 3:
        try:
            return float(rpy[2])
        except (TypeError, ValueError):
            return None
    return None


def pose_from_robot_pose(message: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Extract {x, y, yaw} from an `rt/utlidar/robot_pose` message."""
    data = (message or {}).get("data") or {}
    pose = data.get("pose") or {}
    pos = pose.get("position") or {}
    ori = pose.get("orientation") or {}
    try:
        x = float(pos["x"])
        y = float(pos["y"])
    except (KeyError, TypeError, ValueError):
        return None
    yaw = None
    if all(k in ori for k in ("x", "y", "z", "w")):
        yaw = quaternion_to_yaw(float(ori["x"]), float(ori["y"]),
                                float(ori["z"]), float(ori["w"]))
    return {"x": x, "y": y, "yaw": yaw, "frame_id": (data.get("header") or {}).get("frame_id")}


def to_body_frame(points: Any, robot_x: float, robot_y: float, yaw: float) -> Any:
    """Rotate and translate odom-frame points into the body frame.

    Body frame convention: +x forward, +y left, +z up -- the same convention the
    robot's own `foot_position_body` uses.
    """
    import numpy as np

    arr = np.asarray(points, dtype=float)
    if arr.size == 0:
        return arr

    c, s = math.cos(-yaw), math.sin(-yaw)
    # Rotate world->body by the inverse yaw, then translate to the robot.
    out = np.empty_like(arr)
    dx = arr[:, 0] - robot_x
    dy = arr[:, 1] - robot_y
    out[:, 0] = c * dx - s * dy
    out[:, 1] = s * dx + c * dy
    out[:, 2] = arr[:, 2]
    return out


def verify_yaw_convention(quat: dict[str, float], telemetry_imu: dict[str, Any]) -> dict[str, Any]:
    """Cross-check the quaternion yaw against the telemetry's IMU yaw.

    Two independent orientation sources should agree. If they do not, this
    returns the discrepancy instead of quietly picking one -- a wrong yaw would
    rotate every obstacle in the report.
    """
    out: dict[str, Any] = {}
    qy = quaternion_to_yaw(quat["x"], quat["y"], quat["z"], quat["w"])
    out["quaternion_yaw_deg"] = round(math.degrees(qy), 2)

    ry = yaw_from_rpy_state(telemetry_imu)
    if ry is not None:
        out["telemetry_yaw_deg"] = round(math.degrees(ry), 2)
        diff = (out["quaternion_yaw_deg"] - out["telemetry_yaw_deg"] + 180) % 360 - 180
        out["difference_deg"] = round(diff, 2)
        out["agree"] = abs(diff) < 15.0
        if not out["agree"]:
            log.warning("orientation sources disagree by %.1f deg", diff)
    else:
        out["telemetry_yaw_deg"] = None
        out["agree"] = None
    return out
