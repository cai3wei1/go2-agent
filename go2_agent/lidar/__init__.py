"""
lidar -- obstacle sensing from the robot's L2 lidar.

    decoder.py    compressed voxel map -> (N,3) points in metres
    frame.py      odom frame -> body frame (the cloud is *not* robot-relative)
    obstacles.py  points -> per-sector nearest distances -> "can I go forward"
    lidar.py      Go2Lidar: subscription, fresh-frame bookkeeping, queries

Measured on this robot:

    topic      rt/utlidar/voxel_map_compressed
    rate       8.02 Hz
    points     22,910 - 23,585 per frame (mean 23,291)
    resolution 0.05 m
    sensor     firmware 1.0.0.38, 0% packet loss, error_state 0

Two facts that shape the whole design:

  * **The cloud is in the odom frame, not the body frame.** `robot_pose` reports
    `frame_id = "odom"`, and a captured cloud spanned x[-1.125, 5.225] while the
    robot stood at (2.06, -1.24): the robot is inside the extent but far from the
    centre. So "what is in front of me" requires the robot's pose -- see frame.py.

  * **`None` means unknown, and unknown is not clear.** A direction with no
    returns was not measured; treating that as empty space is how a robot drives
    into the one thing its sensor could not see. Every query returns `None` rather
    than a large number when it does not know.

This is the real obstacle-avoidance path. The camera-based `check_path_clear` in
`go2_agent.vision` remains a stopgap that can only see objects it can classify.

    from go2_agent.lidar import Go2Lidar

    lidar = Go2Lidar(controller)
    await lidar.start()
    await asyncio.sleep(3)                  # the sensor needs a moment to spin up
    print(lidar.status().to_dict())
    print(lidar.clearance("front").to_dict())
    print(lidar.path_blocked())             # {"blocked": bool|None, "reason": ...}
"""

from __future__ import annotations

from .decoder import LidarDecoder, PointCloud  # noqa: F401
from .frame import (  # noqa: F401
    pose_from_robot_pose,
    quaternion_to_yaw,
    to_body_frame,
    verify_yaw_convention,
    yaw_from_rpy_state,
)
from .lidar import Go2Lidar, LidarStatus  # noqa: F401
from .obstacles import (  # noqa: F401
    SECTORS,
    Clearance,
    ObstacleReport,
    analyse,
    clearance,
    path_blocked,
)

__all__ = [
    "Go2Lidar",
    "LidarStatus",
    "LidarDecoder",
    "PointCloud",
    "analyse",
    "clearance",
    "path_blocked",
    "Clearance",
    "ObstacleReport",
    "SECTORS",
    "to_body_frame",
    "quaternion_to_yaw",
    "pose_from_robot_pose",
    "yaw_from_rpy_state",
    "verify_yaw_convention",
]
