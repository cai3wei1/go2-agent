"""
calibration.py -- measured correction factors for this specific robot and camera.

Every number here was measured on the hardware, not derived. Keeping them in one
place, each with its provenance, matters because a wrong constant here silently
degrades every movement while looking perfectly healthy in the logs.

Nothing in this file is a guess. Where a value is an approximation, it says so.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# --------------------------------------------------------------------------
# motion
# --------------------------------------------------------------------------

# Commanded distance vs distance actually travelled.
#
# MEASURED: commanding 1.15 m produces 1 m of travel. So to obtain a requested
# distance the command has to be inflated by this factor:
#
#     commanded = requested * DISTANCE_FACTOR
#
# Applied where a distance becomes a duration, because the robot is driven
# open-loop for a computed time -- so an error in distance shows up as an error
# in duration, and nothing else corrects it.
#
# Note this is a *systematic* factor, which is not the same as the "walks ~0.62x
# of what was asked" seen in earlier sessions: that varied run to run (0.62,
# 0.66, 0.64), whereas this is a fixed ratio. Both can be true at once -- a
# systematic offset plus random slip. This removes the former; the closed-loop
# `walk_toward` routine in the agent handles the latter.
DISTANCE_FACTOR = 1.15

# Commanded rotation vs rotation actually performed.
#
# MEASURED, same convention as the distance factor: commanding 1.16 degrees
# yields 1 degree of rotation:
#
#     commanded_degrees = requested_degrees * ANGLE_FACTOR
#
# Rotation error compounds in a way distance error does not: a 16% shortfall is
# 14 degrees on a 90-degree turn, and several turns in sequence leave the robot
# pointing somewhere unrelated to its odometry. So this is applied to every turn,
# including the small ones the agent uses to line up on a target.
ANGLE_FACTOR = 1.16

# Movement limits.
#
# The robot's own ceiling is about 5 m/s; 2.5 m/s is the practical maximum here.
# Note which side of the calibration this sits on: it caps the value *sent to the
# robot*, so the speed actually achieved is this divided by DISTANCE_FACTOR
# (~2.17 m/s).
#
# Not raised to the ceiling automatically, because at 2.5 m/s the robot covers
# 31 cm between consecutive lidar frames (8 Hz), so the stopping distance grows
# well beyond what the current one-shot checks can guarantee. Raising speed is
# safe only together with closed-loop obstacle handling.
MAX_SPEED_MS = 2.5
MAX_DISTANCE_M = 10.0
MAX_TURN_DEG = 360.0

def arc_curvature() -> float:
    """Signed curvature of a straight walk, 1/m, as currently estimated.

    The robot has legs, not wheels: this is the body walking an arc, not slipping. A
    straight walk of length L ends up 0.5 * kappa * L^2 off the commanded line.
    """
    from . import autocal
    return autocal.get().arc_curvature


def calibration_defaults() -> dict:
    """The measured constants, independent of what the estimator currently says."""
    return {"distance_factor": DISTANCE_FACTOR, "angle_factor": ANGLE_FACTOR,
            "arc_curvature_per_m": DEFAULT_ARC_CURVATURE_M}


DEFAULT_ARC_CURVATURE_M = 0.15      # radius 6.67 m; 0.30 m over 2 m

# Startup deadband of a turn: the body needs this long before it starts rotating, so a
# turn commanded for t seconds only performs rate*(t - TURN_STARTUP_S).
#
# MEASURED ON THE SIMULATOR (commanding 1.0 rad/s): 0.177 s -> 3.15 deg,
# 0.646 s -> 26.39 deg, 1.500 s -> 78.25 deg, which fits t0 = 0.13-0.19 s.
# MUST BE RE-MEASURED ON HARDWARE: gait and payload change the ramp.
#
# It is used in two places and must be the SAME value in both:
#   * `actions.locomotion._turn_by` adds it to the commanded duration of a precision turn
#   * `go2_core._observe_motion` subtracts it when deciding what the robot "should" have
#     turned, so the auto-calibrator does not learn the deadband as a gain
TURN_STARTUP_S = 0.15

# Defaults for ordinary, unhurried movement.
DEFAULT_SPEED_MS = 0.35
DEFAULT_TURN_RATE = 1.0          # rad/s

# --------------------------------------------------------------------------
# body geometry
# --------------------------------------------------------------------------

# Measured overall dimensions, in metres.
BODY_LENGTH_M = 0.73
BODY_WIDTH_M = 0.35
BODY_HEIGHT_M = 0.47

# Distance from the body centre to its furthest corner. This is the radius the
# body sweeps when turning in place, and therefore the clearance a turn needs: a
# turning robot does not collide with what is in front of it, it collides with
# what is *beside* it.
#
#     0.405 = hypot(0.73/2, 0.35/2)
BODY_DIAGONAL_M = math.hypot(BODY_LENGTH_M / 2.0, BODY_WIDTH_M / 2.0)

# Clearance to insist on before rotating, plus a margin for the legs swinging
# outside the body outline and for odometry drift during the turn.
TURN_CLEARANCE_M = round(BODY_DIAGONAL_M + 0.10, 2)      # 0.50

# Clearance needed to walk forward: only the half-width matters (plus legs), not
# the diagonal, because the body moves along its long axis.
WALK_CLEARANCE_M = round(BODY_WIDTH_M / 2.0 + 0.10, 2)   # 0.28

# Both sensors sit at the FRONT edge of the robot, which has a useful
# consequence: lidar distances relate to the front face, so "clearance ahead"
# needs no body-length correction. It also means the robot's own body lies
# *behind* the sensor, which is why self-returns appear to the rear and the front
# sector reads clear.
SENSOR_AT_FRONT = True

# --------------------------------------------------------------------------
# camera
# --------------------------------------------------------------------------

# Height of the camera above the ground, measured.
CAMERA_HEIGHT_M = 0.385

# Horizontal field of view, measured on a photograph. Both numbers are real
# measurements and they disagree, which is the point:
#
#     at the middle row of the image : 95.33 deg
#     at the bottom row              : 86.64 deg
#
# A distortion-free (rectilinear) camera shows the same horizontal span at every
# row, because the span is fixed by sensor width and focal length. An 8.7-degree
# narrowing toward the image edge is therefore lens distortion, and it is large
# enough to matter: converting pixels to angles with one linear scale is off by
# several percent near the edges.
#
# The centre value is used as the scale because it is exact at the middle of the
# frame, which is where a target sits once the robot has lined up on it.
FOV_CENTER_DEG = 95.33
FOV_BOTTOM_DEG = 86.64

# Image size the FOV applies to. The robot's camera reports this resolution.
IMAGE_WIDTH_PX = 1280
IMAGE_HEIGHT_PX = 720


def _vertical_fov_deg(horizontal_deg: float = FOV_CENTER_DEG,
                      width_px: int = IMAGE_WIDTH_PX,
                      height_px: int = IMAGE_HEIGHT_PX) -> float:
    """Vertical field of view, DERIVED from the horizontal one and the aspect ratio.

    Only the horizontal FOV was measured on this robot. The vertical figure
    therefore assumes the sensor fills the frame without cropping, which is normal
    for a fixed lens but is an assumption, not a measurement. It is used only for
    the height estimate, which is itself labelled as approximate -- but the
    assumption is recorded here rather than buried in a formula.
    """
    half_h = math.radians(horizontal_deg / 2.0)
    aspect = (float(height_px) / float(width_px)) if width_px else 0.5625
    return 2.0 * math.degrees(math.atan(math.tan(half_h) * aspect))


# Derived, not measured. See _vertical_fov_deg.
FOV_VERTICAL_DEG = _vertical_fov_deg()


def pixel_to_angle_deg(px: float, width_px: int = IMAGE_WIDTH_PX,
                       fov_deg: float = FOV_CENTER_DEG) -> float:
    """Horizontal angle of an image column, relative to the centre of the frame.

    Positive is to the right, matching the sign convention used everywhere else
    (a bearing of +20 deg means the object is 20 deg right of straight ahead).

    Linear approximation. Exact at the centre, increasingly approximate toward
    the edges because of the measured distortion -- see
    `pixel_to_angle_error_deg` for how much.
    """
    half = max(1.0, float(width_px)) / 2.0
    return ((float(px) - half) / half) * (fov_deg / 2.0)


def pixel_to_angle_error_deg(px: float, width_px: int = IMAGE_WIDTH_PX) -> float:
    """Rough worst-case error of `pixel_to_angle_deg` at this column, in degrees.

    The two measured fields of view bound the size of the distortion without
    correcting it: the true angle at a column lies between the values implied by
    the centre and bottom scales. Reported so a caller knows how much to distrust
    an angle derived from the edge of the frame.
    """
    a_centre = pixel_to_angle_deg(px, width_px, FOV_CENTER_DEG)
    a_bottom = pixel_to_angle_deg(px, width_px, FOV_BOTTOM_DEG)
    return abs(a_centre - a_bottom)


def angle_to_pixel(deg: float, width_px: int = IMAGE_WIDTH_PX,
                   fov_deg: float = FOV_CENTER_DEG) -> float:
    """Inverse of `pixel_to_angle_deg`: which column shows this angle."""
    half = max(1.0, float(width_px)) / 2.0
    return half + (float(deg) / (fov_deg / 2.0)) * half


# --------------------------------------------------------------------------
# applying the motion corrections
# --------------------------------------------------------------------------

def command_distance(distance_m: float) -> float:
    """Inflate a requested distance into the value to send to the robot.

    The factor is the live estimate from `autocal`, which starts at the measured
    constant DISTANCE_FACTOR and is refined from odometry as the robot moves. Nothing
    changes until at least three usable observations exist.
    """
    from . import autocal
    return distance_m * autocal.get().distance_factor


def command_degrees(degrees: float) -> float:
    """Inflate a requested rotation into the value to send to the robot.

    The sign is preserved, so this is safe for left (positive) and right
    (negative) turns alike. Like `command_distance`, the factor is the live estimate
    from `autocal`, defaulting to the measured ANGLE_FACTOR.
    """
    from . import autocal
    return degrees * autocal.get().angle_factor


@dataclass
class CalibrationSummary:
    distance_factor: float
    angle_factor: float
    max_speed_ms: float
    fov_center_deg: float
    fov_bottom_deg: float
    body_diagonal_m: float
    turn_clearance_m: float
    walk_clearance_m: float
    camera_height_m: float

    def to_dict(self) -> dict:
        return {
            "distance_factor": self.distance_factor,
            "angle_factor": self.angle_factor,
            "max_speed_ms": self.max_speed_ms,
            "fov_center_deg": self.fov_center_deg,
            "fov_bottom_deg": self.fov_bottom_deg,
            "distortion_note": (
                "真实镜头有畸变：画面中心水平视场 95.33°，下沿 86.64°。"
                "用中心值做线性换算，在画面边缘会有几个百分点的误差。"),
            "body_diagonal_m": self.body_diagonal_m,
            "turn_clearance_m": self.turn_clearance_m,
            "walk_clearance_m": self.walk_clearance_m,
            "camera_height_m": self.camera_height_m,
        }


def summary() -> CalibrationSummary:
    # Report what is actually in use, which may be the auto-estimated value rather
    # than the constant; `calibration_defaults()` still exposes the measured ones.
    from . import autocal
    live = autocal.get()
    return CalibrationSummary(
        distance_factor=round(live.distance_factor, 4),
        angle_factor=round(live.angle_factor, 4),
        max_speed_ms=MAX_SPEED_MS,
        fov_center_deg=FOV_CENTER_DEG,
        fov_bottom_deg=FOV_BOTTOM_DEG,
        body_diagonal_m=round(BODY_DIAGONAL_M, 3),
        turn_clearance_m=TURN_CLEARANCE_M,
        walk_clearance_m=WALK_CLEARANCE_M,
        camera_height_m=CAMERA_HEIGHT_M,
    )
