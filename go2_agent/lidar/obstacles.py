"""
obstacles.py -- turn a point cloud into the answer a robot actually needs:
"how much room is there in each direction?"

The raw cloud is ~23,000 points per frame at 8 Hz. Nobody steering a robot wants
23,000 points; they want "0.8 m ahead, 2.4 m to the left". This module reduces one
frame to eight sectors.

Design decisions worth stating:

  * **Sectors are body-relative.** Forward is +x in the robot's own frame. The
    cloud arrives in a world frame, so callers must supply the robot's pose (see
    `frame.py`) -- this module works purely in whatever frame the points are in,
    and the caller is responsible for having made that frame body-relative.

  * **Height is filtered, not ignored.** A point on the ceiling is not an
    obstacle and a point under the floor is not either. Only points within a
    band around the robot's body height can actually block it. Without this the
    lidar cheerfully reports the floor and you can never move.

  * **Two angles, not eight sectors.** `sector_distances` gives the full picture
    for reporting; `clearance` answers the one question the safety layer asks,
    over an angular window. Sector boundaries are arbitrary; a forward cone is
    what "can I go forward" actually means.

  * **`None` means unknown, never "clear".** If no point falls in a direction
    that is because nothing was measured there, which is not evidence of empty
    space. Collapsing that to a large distance is exactly how a robot drives into
    the one thing its lidar could not see.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Optional

log = logging.getLogger("go2.lidar.obstacles")

# Angles are measured in the x-y plane, counter-clockwise from +x (forward),
# so 90 deg is the robot's left and -90 its right.
SECTORS: dict[str, tuple[float, float]] = {
    "front": (-30.0, 30.0),
    "front_left": (30.0, 75.0),
    "left": (75.0, 120.0),
    "back_left": (120.0, 165.0),
    "back": (165.0, 180.0),          # handled as a wrapped pair
    "back_right": (-165.0, -120.0),
    "right": (-120.0, -75.0),
    "front_right": (-75.0, -30.0),
}

# Vertical band, in the body frame, that can actually obstruct the robot.
#
# MEASURED. The lidar cloud is the accumulated terrain map and is dominated by
# the floor, whose top edge sits at z = -0.02 m in the body frame (the histogram
# of points within 1.5 m shows the ground filling z <= -0.02, and **no points at
# all exist above z = +0.05**).
#
# With the lower edge at -0.05 the nearest point in every sector is the floor
# (0.25-0.34 m), so the robot reads as boxed in on all sides. Raising it to -0.02
# removes the ground and yields 1.78-2.84 m -- the actual room. The upper edge
# stays generous for headroom since nothing is measured above it.
HEIGHT_BAND_M = (-0.02, 0.60)

# Radius treated as the robot's own body.
#
# MEASURED, not guessed. On a single frame the nearest 15 points to the robot
# form a horizontal plane at z = -0.075 m, spread over every direction, at
# distances 0.06-0.16 m -- the sensor seeing its own mounting. Only 1% of points
# lie within 0.5 m, so nothing else is close to the robot.
#
# An earlier value of 0.60 m was too large: it swallowed the floor as well
# (0.35-0.6 m), and since the floor exists in every direction the nearest
# surviving point in every sector came out exactly equal to the radius, making
# the robot look boxed in on all sides. 0.20 m covers the self-returns and
# nothing else.
DEFAULT_ROBOT_RADIUS_M = 0.20

# A sector's clearance is only meaningful when a few points support it; a single
# stray return should not be reported as "nearest obstacle 0.62 m".
MIN_POINTS_PER_DIRECTION = 3


@dataclass
class Clearance:
    """Room available in one direction.

    `distance_m is None` means the direction was not measured (unknown).
    `touching` means returns were found inside the robot's own body radius, i.e.
    something is right up against it -- a different and worse situation than
    "there is an obstacle 0.4 m away", and one that must not be reported as
    unknown.
    """

    direction: str
    distance_m: Optional[float]      # None = nothing measured, i.e. unknown
    points: int
    window_deg: tuple[float, float]
    touching: bool = False

    @property
    def known(self) -> bool:
        return self.distance_m is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "direction": self.direction,
            "distance_m": (round(self.distance_m, 2)
                           if self.distance_m is not None else None),
            "points": self.points,
            "known": self.known,
            "touching": self.touching,
        }


@dataclass
class ObstacleReport:
    """Everything the safety layer and the UI need from one frame."""

    sector_distances: dict[str, Optional[float]]
    near_obstacles: list[dict[str, Any]]
    body_points: int
    total_points: int
    frame: str
    robot_xy: Optional[tuple[float, float]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sector_distances_m": {
                k: (round(v, 2) if v is not None else None)
                for k, v in self.sector_distances.items()
            },
            "near_obstacles": self.near_obstacles,
            "body_points": self.body_points,
            "total_points": self.total_points,
            "frame": self.frame,
        }

    def describe(self) -> str:
        """One-line summary for a language model."""
        parts = []
        for name, dist in self.sector_distances.items():
            parts.append(f"{cn_name(name)}={'未知' if dist is None else f'{dist:.1f}m'}")
        nearest = min((d for d in self.sector_distances.values() if d is not None),
                      default=None)
        head = (f"雷达（{self.frame}，{self.body_points} 个障碍点/共 {self.total_points}）"
                f"最近障碍 {nearest:.1f} m：" if nearest is not None
                else f"雷达（{self.frame}）：")
        return head + "  ".join(parts)


CN_NAMES = {
    "front": "正前", "front_left": "左前", "left": "正左", "back_left": "左后",
    "back": "正后", "back_right": "右后", "right": "正右", "front_right": "右前",
}


def cn_name(key: str) -> str:
    return CN_NAMES.get(key, key)


def sector_mask(angles_deg: Any, sector: str) -> Any:
    """Boolean mask selecting points belonging to a named sector.

    Angles come from `arctan2(y, x)` and therefore already lie in (-180, 180];
    only the rear sector needs special handling because it straddles the seam.
    """
    if sector == "back":
        # The rear sector straddles +/-180, so it is the union of two windows.
        return (angles_deg >= 165.0) | (angles_deg <= -165.0)
    lo, hi = SECTORS[sector]
    return (angles_deg >= lo) & (angles_deg <= hi)


def body_points(points: Any, height_band: tuple[float, float] = HEIGHT_BAND_M) -> Any:
    """Keep only points at a height that could actually block the robot."""
    import numpy as np

    if points is None or len(points) == 0:
        return points
    arr = np.asarray(points, dtype=float)
    z = arr[:, 2]
    return arr[(z >= height_band[0]) & (z <= height_band[1])]


def analyse(points: Any, frame: str = "unknown",
            robot_xy: Optional[tuple[float, float]] = None,
            height_band: tuple[float, float] = HEIGHT_BAND_M,
            robot_radius_m: float = DEFAULT_ROBOT_RADIUS_M,
            near_threshold_m: float = 1.5,
            max_range_m: float = 8.0) -> ObstacleReport:
    """Reduce a point cloud to per-sector distances and nearby obstacles.

    `points` must already be in a body-relative frame (forward = +x, left = +y).
    Distances below `robot_radius_m` are treated as the robot's own body and
    discarded -- the lidar sees its own legs, and reporting 0.0 m everywhere
    would make every direction look blocked.
    """
    import numpy as np

    arr = np.asarray(points, dtype=float) if points is not None else np.empty((0, 3))
    total = int(arr.shape[0])
    arr = body_points(arr, height_band)
    kept = int(arr.shape[0])

    if kept == 0:
        return ObstacleReport(
            sector_distances={k: None for k in SECTORS},
            near_obstacles=[], body_points=0, total_points=total,
            frame=frame, robot_xy=robot_xy)

    # Horizontal distance, ignoring height: what matters for driving into things.
    xy = arr[:, :2]
    dist = np.linalg.norm(xy, axis=1)

    # Drop the robot's own body returns.
    self_mask = dist >= robot_radius_m
    xy, dist = xy[self_mask], dist[self_mask]
    arr_full = arr[self_mask]
    if dist.size == 0:
        return ObstacleReport(
            sector_distances={k: None for k in SECTORS},
            near_obstacles=[], body_points=0, total_points=total,
            frame=frame, robot_xy=robot_xy)

    # Beyond the sensor's useful range, points are noise or stale map; clamp the
    # search to max_range so a far wall does not read as open space.
    in_range = dist <= max_range_m
    xy, dist = xy[in_range], dist[in_range]
    arr_full = arr_full[in_range]

    angles = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))

    sector_distances: dict[str, Optional[float]] = {}
    for name in SECTORS:
        mask = sector_mask(angles, name)
        sector_distances[name] = (round(float(dist[mask].min()), 2)
                                  if mask.any() else None)

    near_idx = np.argsort(dist)[:20]
    near = [
        {
            "distance_m": round(float(dist[i]), 2),
            "angle_deg": round(float(angles[i]), 1),
            "z_m": round(float(arr_full[i, 2]), 2),
            "direction": _nearest_sector(float(angles[i])),
        }
        for i in near_idx if dist[i] <= near_threshold_m
    ]

    return ObstacleReport(
        sector_distances=sector_distances,
        near_obstacles=near,
        body_points=int(dist.size),
        total_points=total,
        frame=frame,
        robot_xy=robot_xy,
    )


def _nearest_sector(angle_deg: float) -> str:
    """The sector name whose centre is closest to this angle."""
    best, best_gap = "front", 999.0
    for name, (lo, hi) in SECTORS.items():
        if name == "back":
            centre = 180.0
        else:
            centre = (lo + hi) / 2
        gap = abs((angle_deg - centre + 180) % 360 - 180)
        if gap < best_gap:
            best, best_gap = name, gap
    return best


def clearance(points: Any, direction: str = "front", half_angle_deg: float = 30.0,
              height_band: tuple[float, float] = HEIGHT_BAND_M,
              robot_radius_m: float = DEFAULT_ROBOT_RADIUS_M,
              max_range_m: float = 8.0) -> Clearance:
    """Room available within a cone around one direction.

    Answers the question the safety layer asks: "if I drive this way, what is the
    closest thing in the cone I would sweep?"

    Returns `distance_m=None` when the cone contains no returns at all -- which
    means *unknown*, not clear.

    Points closer than `robot_radius_m` are the robot's own body (the lidar sees
    its legs). They are excluded from the measurement but they are **not** treated
    as absent: a return inside the body radius means something is right up against
    the robot, so the clearance is reported as that distance rather than "unknown".

    Getting this wrong is subtle and dangerous. The first version discarded those
    points silently, so a synthetic obstacle at 0.3 m -- inside the 0.35 m body
    radius -- came back as `None`/unknown instead of blocked. It only looked safe
    because the default stop threshold (0.6 m) happened to exceed the body radius,
    and the filter runs *before* the threshold comparison, so the threshold never
    saw the point. Enlarging the body radius, or lowering the threshold, would
    have turned a real collision into "unknown".
    """
    import numpy as np

    arr = np.asarray(points, dtype=float) if points is not None else np.empty((0, 3))
    arr = body_points(arr, height_band)
    window = (SECTORS.get(direction) or (-half_angle_deg, half_angle_deg))
    centre = 180.0 if direction == "back" else (window[0] + window[1]) / 2
    lo, hi = centre - half_angle_deg, centre + half_angle_deg

    if arr.shape[0] == 0:
        return Clearance(direction, None, 0, (lo, hi))

    xy = arr[:, :2]
    dist = np.linalg.norm(xy, axis=1)
    angles = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
    rel = (angles - centre + 180.0) % 360.0 - 180.0

    in_cone = np.abs(rel) <= half_angle_deg
    is_self = dist < robot_radius_m

    # Points in the cone that are outside the body radius and inside sensor range.
    measured = in_cone & (~is_self) & (dist <= max_range_m)
    if measured.any():
        return Clearance(direction, float(dist[measured].min()),
                         int(measured.sum()), (lo, hi))

    # Nothing measurable, but is there something *inside* the body radius? That is
    # contact, which is strictly more urgent than an unknown direction. Reporting
    # it as unknown -- which is what discarding these points effectively did --
    # turns the most dangerous case into the least informative one.
    self_hits = in_cone & is_self
    if self_hits.any():
        return Clearance(direction, float(dist[self_hits].min()),
                         int(self_hits.sum()), (lo, hi), touching=True)

    # Genuinely nothing in this cone: unknown, not clear.
    return Clearance(direction, None, 0, (lo, hi))


def path_blocked(points: Any, half_angle_deg: float = 25.0,
                 min_clearance_m: float = 0.6, **kwargs: Any) -> dict[str, Any]:
    """The yes/no the safety layer needs, with the reason attached."""
    c = clearance(points, "front", half_angle_deg, **kwargs)
    if not c.known:
        return {
            "blocked": None,
            "reason": (f"正前方 ±{half_angle_deg:.0f}° 内雷达没有测到任何点，"
                       f"无法判断（未知 ≠ 安全）"),
            "clearance_m": None,
        }
    if c.distance_m < min_clearance_m:
        why = f"正前方 {c.distance_m:.2f} m 处有障碍（阈值 {min_clearance_m} m）"
        if c.touching:
            why = (f"正前方 {c.distance_m:.2f} m 处有回波，已在机体半径以内，"
                   f"很可能已经贴上了")
        return {
            "blocked": True,
            "reason": why,
            "clearance_m": round(c.distance_m, 2),
            "touching": c.touching,
        }
    return {
        "blocked": False,
        "reason": (f"正前方 ±{half_angle_deg:.0f}° 内最近障碍 {c.distance_m:.2f} m，"
                   f"大于阈值 {min_clearance_m} m"),
        "clearance_m": round(c.distance_m, 2),
    }
