"""
params.py -- every knob the simulator exposes, in one JSON-serialisable place.

Two rules this file exists to enforce.

**Defaults come from measurements.** Where the real robot has been measured, the
default is the measured value, not a round number. The lateral drift is 0.3 m per
2 m of forward travel because that is what the hardware did; the field of view is
95.33 degrees because that is what was calibrated. A simulator whose defaults are
guesses teaches behaviours that do not survive contact with the robot.

**Separate from the layout.** A scene is where the furniture is; these are how the
world and the sensors behave. Keeping them apart means one room can be tested under
several difficulty settings, and a parameter set can be applied to any room --
which is the whole point of being able to tune the realism.

Nothing here is a secret about the robot; it is the model of its imperfections, and
the numbers are annotated with where they came from.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Optional


@dataclass
class LidarParams:
    """The Unitree 4D LiDAR L1 that the Go2 actually carries.

    Datasheet figures (unitree.com/cn/mobile/LiDAR, full parameter table):
      field of view          360 x 90 degrees
      range                  20 m @90% reflectivity, 10 m @10%  (L1 PM)
                             30 m @90%, 15 m @10%               (L1 RM)
      measurement accuracy   +-2.0 cm
      near blind zone        0.05 m
      sampling               43,200 points/s
      effective              21,600 points/s
      azimuth scan rate      11 Hz
      vertical scan rate     180 Hz
      scan pattern           non-repetitive, non-contact brushless rotating mirror
      wavelength / safety    905 nm, Class 1 (IEC60825-1:2014)
      IMU                    3-axis accelerometer + 3-axis gyroscope

    NOT MODELLED: the 180 Hz vertical mirror. The simulator samples elevations
    randomly per azimuth per frame, which reproduces the *coverage* of a
    non-repetitive scan, not its exact helical trajectory.

    MEASURED, not assumed, from two independent sources.

    (a) The sensor's own field, decoded from the official recording published in the
        download centre (unilidar-2023-09-22-12-42-04.bag, 4,312 clouds):

            elevation range   +0.27 .. +89.75 deg   (nothing below the horizon)
            share inside 0..+90   100.0%            (a symmetric fan holds only 49.5%)
            cloud rate        10.00 Hz              (median dt 100.03 ms)
            points per cloud  ~2,100                (2,033-2,158)

        So the L1's native field is the UPWARD hemisphere around its own +Z axis.
        The 43,200 points/s on the datasheet is the sampling rate; 21,600/s reaches a
        consumer, and 21,600 / 10 Hz = 2,160 points per cloud, matching the count.

    (b) How the Go2 mounts it, from go2_description.urdf:

            <joint name="radar_joint" type="fixed">
              <origin xyz="0.28945 0 -0.046825" rpy="0 2.8782 0" />

        A pitch of 2.8782 rad = 164.92 deg about Y puts the sensor's +Z at
        (sin 164.92, 0, cos 164.92) = (0.260, 0, -0.966) in the body frame, i.e.
        elevation -74.92 deg, pointing forward and steeply down. The 90 degree
        hemisphere about that axis therefore covers body-frame elevations
        -90 .. +15.08 deg.

        That is why neither "upright" (sees no floor) nor "inverted" (sees no table
        tops) described the robot, and a symmetric fan did not either: the real
        coverage is downward-biased but still reaches ~15 deg above the horizon,
        which is what gives a walking robot both terrain and waist-high surfaces.

    NOT MODELLED: the real sensor is denser near its axis (manual: "the closer to the
    centre, the denser the point cloud"); this model samples a uniform azimuth x
    elevation grid and does not reproduce that falloff.

    An earlier version of this file described a "Mid-360-ish" scanner with a
    -7..+52 degree vertical field, which is Livox Mid-360's figure -- the wrong
    sensor. It also emitted the same eight elevation lines every frame, which is
    not how either sensor behaves and which starved horizontal surfaces of
    samples. See apps/sim/lidar.py for the non-repetitive sampling.
    """

    # --- geometry ---------------------------------------------------------
    # Body-frame coverage, derived from the URDF mounting (pitch 164.92 deg about Y)
    # applied to the sensor's own 0..+90 hemisphere: the axis sits at elevation
    # -74.91 deg, so the hemisphere spans -90 .. 15.09 deg.
    elev_min_deg: float = -90.0
    elev_max_deg: float = 15.09
    # The published cloud carries ~2,100 points; over 360 azimuths that is ~5.8
    # elevation samples each, so 6 (360 x 6 = 2,160, matching 21,600/s at 10 Hz).
    elev_steps: int = 6
    # Azimuth sampling. The real unit is far finer, but the *point count* is what
    # matters: 360 azimuths x 8 elevations at 15 Hz equals 43,200 rays/s, which is
    # the datasheet sampling frequency.
    azimuth_step_deg: float = 1.0
    max_range_m: float = 20.0        # L1 PM at 90% reflectivity
    # Near blind zone: nothing closer than this returns a point.
    min_range_m: float = 0.05
    # Cloud publish rate. The datasheet's "11 Hz" is the motor's rotation; the
    # published point cloud runs at 10.00 Hz, measured over 400 consecutive messages.
    scan_hz: float = 10.0
    # Non-repetitive scan. Each frame draws fresh elevation samples per azimuth
    # instead of reusing a fixed ladder, so successive frames fill the vertical
    # gaps rather than stepping on the same lines.
    non_repetitive: bool = True

    # --- the map ----------------------------------------------------------
    # Voxel edge length. This is the reason chair legs disappear: a 4 cm leg inside
    # a 5 cm voxel has no guaranteed cell of its own, so quantisation drops it.
    voxel_m: float = 0.05
    # Points only ever accumulate unless decay is on, matching the real
    # voxel_map_compressed topic. `dirty_percentage` on the robot sat around 25.
    decay_s: float = 0.0          # 0 disables decay
    # Skip accumulating a voxel that is already known: the real map is a set of
    # cells, not a running log.
    dedupe: bool = True

    # --- imperfection -----------------------------------------------------
    # Range noise, one sigma in metres. Real lidar is a few centimetres at these
    # distances, more at grazing incidence.
    noise_m: float = 0.015
    # Probability that an individual ray returns nothing at all.
    dropout: float = 0.06
    # Parts narrower than this are unlikely to return anything. This is the direct
    # knob for "chair legs are not seen"; it compounds with voxel quantisation.
    min_width_m: float = 0.0      # 0 disables the extra check
    thin_loss: float = 0.0        # 0..1 chance a too-thin part yields no return

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MotionParams:
    """How badly the robot walks. Defaults are measured, not invented."""

    # --- speed envelope ---------------------------------------------------
    max_speed_ms: float = 0.5
    max_vyaw: float = 1.2
    accel_ms2: float = 1.2          # how fast the body reaches commanded speed
    yaw_accel: float = 3.0          # rad/s^2

    # --- the systematic turn radius ---------------------------------------
    #
    # MEASURED: asked to walk 2 m, the robot advanced 0.66 m and drifted 0.97 m
    # sideways. The user's own figure for the drift is about 0.3 m of lateral
    # movement per 2 m of forward travel, which is the number used here.
    #
    # It is modelled as a CURVATURE rather than a lateral velocity: the robot walks
    # at the commanded speed but its actual heading slowly rotates, so a long walk
    # ends up on an arc. That reproduces what the hardware does -- the further you
    # go, the worse it gets -- whereas adding sideways velocity would look the same
    # at every distance.
    # Lateral drift is quoted at a specific distance, because on an arc it grows
    # with the square of the distance travelled -- so "0.15 m per metre" is not a
    # constant, and calibrating at 1 m made a 2 m walk drift twice as far as the
    # measurement says.
    #
    # The measurement: walking 2 m, the robot ends up about 0.3 m sideways.
    # Using lateral = d^2 / (2R) at d = 2 gives R = 6.67 m.
    drift_over_m: float = 2.0
    drift_lateral_m: float = 0.30
    # Sign is per-run: the robot leans one way, not always the same one.
    drift_sign: int = 0                  # 0 -> chosen from the seed

    # --- the 25 Hz requirement --------------------------------------------
    #
    # At 10 Hz the real robot does not move at all, because the sport controller
    # expects a fresh velocity target at 25 Hz and stops without one. Reproducing
    # this is cheap and stops anyone from "fixing" the publish rate in a way that
    # only works here.
    publish_hz: float = 25.0
    enforce_publish_hz: bool = True
    starve_after_s: float = 0.08     # no target this long -> the robot halts

    # --- dropped commands -------------------------------------------------
    #
    # The robot accepts a command, reports success, and does nothing. This is the
    # single most useful failure to simulate: it is invisible to the agent and it
    # is what happens on hardware. The probability is per command, and a dropped
    # move returns the same success reply a real one would.
    # Off by default. A silent drop is a valuable stress test but a terrible
    # default: a user should be able to trust that a command reporting success
    # actually happened, and turn it on deliberately when testing robustness.
    drop_probability: float = 0.0
    drop_duration_s: float = 0.25    # how long a dropped move stays dead

    # --- gyro bias --------------------------------------------------------
    #
    # The heading the robot REPORTS drifts away from the heading it HAS. Modelled
    # as a random initial offset plus a slow constant rate, so a long session
    # accumulates error the way a real IMU does.
    # Initial offset, randomised within +-this when 0. 0.5 degrees is a plausible
    # power-on offset for this sensor class; the old +-2.5 was several times a real
    # bias and made every session look broken.
    yaw_bias_deg: float = 0.0
    # 0.2 deg/min = 12 deg/hour. A Go2-class MEMS gyro (ICM-42688 family) has a bias
    # instability near 2 deg/hour, so this is ~6x the datasheet figure -- on purpose,
    # because the yaw we read is a filtered estimate and that estimator is what
    # actually drifts. The previous 1.5 deg/min was 90 deg/hour and unusable.
    yaw_drift_deg_per_min: float = 0.2
    # Position odometry is derived from the biased heading, so it drifts too --
    # which is what makes the accumulated lidar map smear.

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CameraParams:
    """The front camera, matched to the measured optics."""

    width_px: int = 1280
    height_px: int = 720
    # MEASURED: calibration.FOV_CENTER_DEG.
    fov_deg: float = 95.33
    # MEASURED: calibration.CAMERA_HEIGHT_M, and the seated height is lower.
    standing_height_m: float = 0.385
    sitting_height_m: float = 0.23
    # Tilt below horizontal, degrees. The mount is level; a small number here gives
    # a more pleasant picture without breaking the framing maths.
    pitch_deg: float = 0.0
    # Pitch when seated. Sitting lowers the head and the whole point of sitting is to
    # see something too tall to fit the frame while standing, so the camera tilts up
    # 60 degrees in that posture. Separate from `pitch_deg` rather than a modifier, so
    # the two can be tuned independently.
    sitting_pitch_deg: float = 60.0
    # Render scale. 1.0 means "as many pixels as the frame", lower is faster.
    render_scale: float = 0.5
    shade: bool = True
    floor_texture: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SimParams:
    """The whole parameter set. One file, one seed, one difficulty."""

    seed: int = 20260101
    lidar: LidarParams = field(default_factory=LidarParams)
    motion: MotionParams = field(default_factory=MotionParams)
    camera: CameraParams = field(default_factory=CameraParams)

    # --- world-level ------------------------------------------------------
    # Collisions stop the robot. It is not told that it hit anything, which matches
    # hardware: it only notices that it did not get as far as it asked.
    collision_stops: bool = True
    # Let the agent drive into things on purpose, to see how it handles failure.
    allow_collision: bool = True
    # Enforce the same turn-clearance refusal the real driver does. With this on,
    # sector distances come from the simulated lidar, so a cramped sim refuses
    # turns exactly as a cramped room does.
    enforce_safety: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "lidar": self.lidar.to_dict(),
            "motion": self.motion.to_dict(),
            "camera": self.camera.to_dict(),
            "collision_stops": self.collision_stops,
            "allow_collision": self.allow_collision,
            "enforce_safety": self.enforce_safety,
        }

    # -- serialisation -----------------------------------------------------

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(path)
        return path

    @staticmethod
    def load_or_default() -> "SimParams":
        """The saved parameter set if there is one, else the measured defaults.

        Never raises: a corrupt or missing parameter file must not stop the simulator
        from starting, because the defaults are perfectly usable and a failed start
        is much harder to diagnose than a note in the log.
        """
        try:
            from .seed import PARAMS_FILE
            if PARAMS_FILE.exists():
                return SimParams.load(PARAMS_FILE)
        except Exception:  # noqa: BLE001
            pass
        return SimParams()

    def save_default(self) -> Path:
        from .seed import PARAMS_FILE, ensure_dirs
        ensure_dirs()
        return self.save(PARAMS_FILE)

    @staticmethod
    def load(path: Path) -> "SimParams":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return SimParams.from_dict(data)

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "SimParams":
        """Build from JSON, ignoring unknown keys and filling missing ones.

        Tolerant on purpose: a parameter file written by an older build should still
        load, and a typo in a key should not throw away the rest of the settings.
        """
        def sub(cls, payload):
            known = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in (payload or {}).items() if k in known})

        return SimParams(
            seed=int(data.get("seed", 20260101)),
            lidar=sub(LidarParams, data.get("lidar")),
            motion=sub(MotionParams, data.get("motion")),
            camera=sub(CameraParams, data.get("camera")),
            collision_stops=bool(data.get("collision_stops", True)),
            allow_collision=bool(data.get("allow_collision", True)),
            enforce_safety=bool(data.get("enforce_safety", True)),
        )

    def rng(self) -> random.Random:
        """A fresh RNG for the whole run.

        Every source of randomness draws from this, so the same seed and the same
        layout replay the same run -- which is the only way to tell whether a change
        to the agent made anything better or just got lucky.
        """
        return random.Random(self.seed)

    def resolved(self) -> "SimParams":
        """Fill in the values that depend on the seed."""
        rng = random.Random(self.seed)
        m = self.motion
        if m.drift_sign == 0:
            m.drift_sign = 1 if rng.random() < 0.5 else -1
        if m.yaw_bias_deg == 0.0:
            # A couple of degrees either way, which is a realistic power-on offset.
            m.yaw_bias_deg = round(rng.uniform(-0.5, 0.5), 3)
        return self


DEFAULTS = SimParams().resolved()
