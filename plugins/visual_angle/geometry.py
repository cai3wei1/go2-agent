"""geometry.py -- pure geometry between a wall's vanishing point and the signed
wall/robot angle.  Stage 2 deliverable; no image processing here.

Run the verification suite with::

    python plugins/visual_angle/selfcheck.py

================================================================================
ANGLE DEFINITION (D17, authoritative)
================================================================================
    psi = atan2(n x h, n . h)

  * h = 机器狗机体正前方（单位向量，世界系）
  * n = 墙面法线（单位向量），取**指向机器狗一侧**的那一支
  * 右手定则 / 逆时针为正（2-D 叉积 n x h = n_x h_y - n_y h_x，z 轴朝上）
  * 数值范围 (−90°, +90°]

语义（本模块的实现就是按这三条自检的）：

  * psi =  0°  ->  h 与 n 共线：狗**正对墙面**（相机光轴垂直于墙面）。
                 此时墙面迹线垂直于视线，它的消失点在**无穷远**。
  * psi = ±90° ->  h 垂直于 n：狗**与墙面平行**（沿墙走）。
                 此时墙面迹线的消失点在画面中心。
  * 符号：在"墙面在狗的右侧"这类几何里，psi<0 对应消失点在画面**右**侧
            （selfcheck Test 2 用具体数据把这条写死，见 METRICS.md）。

**为什么还要一次 mod-180° 折叠。** 式子里 n 的两支法线都可以叫"墙面法线"；取哪一支
只影响 psi 的 ±180° 分支，而**单族消失点本身分辨不出墙在狗的左还是右**（左右两面平行墙
的迹线方向相同 → 同一个消失点）。所以由消失点反解时，ψ 只能确定到 mod 180°：

    psi = fold180( delta - 90° ),      delta = atan2(u_vp - cx, f_eff)   (1)

其中 fold180 把角度折到 (−90°, +90°]（−90° 与 +90° 同一点，取 +90°）。
直接算 atan2(n x h, n . h) 会给出 (−180°, 180°]，其中 0° 与 180° 的差别（正对 / 背对）
在单目单族条件下不可观测；折叠后两者都落到 0°，与 D17 的 (−90°,+90°] 一致。
**如果调用方另外知道墙在哪一侧**（例如任务一的雷达扇形距离、或多帧跟踪），
D18 跨模态层负责还原这个 ±180° 分支（``disambiguate`` 在环节 4 已实现最小版）。本几何模块只输出 D17 的折叠值 (−90°, +90°]。

输出字段（D24，见 AngleEstimate）：``psi_deg``（折叠值）、``psi_ambiguous``、
``facing``；``usable_for_turning`` 只有在 ``psi_ambiguous=False`` 且 ``facing`` 非空时
才为 True——**psi_ambiguous=True 时不得把 ψ 当有向角用于转向决策**。

================================================================================
CAMERA MODEL AND THE VP COLUMN
================================================================================
针孔相机：主点 (cx, cy)，焦距 f_px（水平视场 95.33°、宽 1280 px -> f = 583.070 px）。
相机相对水平面的俯仰角 pitch（抬头为正；roll 必须≈0，见 D21），则

    delta_px = f * tan(pitch)                 # 地平线相对主点的行偏移 Δ
    f_eff    = f / cos(pitch) = sqrt(f^2 + Δ^2)   # 方位角等效焦距

对一族墙面迹线（水平方向），消失点列坐标满足

    u_vp - cx = f_eff * tan(delta),   delta = 迹线方向相对机体前方的方位差

于是 (1) 给出 ψ。vp_from_psi 是它的反函数，用于往返自检与合成 GT。

================================================================================
D24: psi_deg 是折叠值，必须同时给出 psi_ambiguous / facing
================================================================================
* ``psi_deg``       折叠值，(−90°, +90°]（D17）。
* ``psi_ambiguous`` 是否只能把方向确定到"差 180°"（即知道与法线的夹角，但不知道
                   狗是朝着这面墙还是背对着它）。
* ``facing``        "wall" | "away" | None，配套的朝向判定。
规则（D24，2026-12-13 负责人批准）：
  - 模式 A 单族（``psi_from_vp`` 单 VP） -> ``psi_ambiguous=True, facing=None``
  - 模式 A 两族 / 模式 B（``estimate_angle`` 两族） -> ``psi_ambiguous=False, facing="wall"``
    （视觉只能看见前方墙面，所以参考墙一定在相机前半球；"away" 只能由 D18 雷达
     先验/多传感器给出——相机看不到身后的墙）
  - D18 雷达先验到位后可以消除/改写歧义（``disambiguate``）。
**``psi_ambiguous=True`` 时不得把 ψ 当有向角用于转向决策**（只能用于"对齐质量"或
"需要更多证据"的判断）。``AngleEstimate.usable_for_turning`` 就是这个门禁。

================================================================================
UNAVAILABLE (结构化，不返回数字)
================================================================================
以下情况一律返回 ``AngleEstimate(available=False, psi_deg=None, reason=...)``：

  * ``vp_at_infinity``    : u 非有限，或 |u-cx| 超过数值无穷远阈值
  * ``f_invalid``         : f <= 0 或非有限
  * ``posture_not_standing`` : 姿态不是 standing（D21：sitting / stand_down 相机
                              上仰或下俯，几何失效）
  * ``roll_too_large``    : |roll| > ROLL_TOL_DEG（两个水平消失点不再共行）
  * ``pitch_unavailable`` : 仅当调用方显式要求 require_pitch=True 且 pitch=None；
                             默认行为按 D21 回退 0 并置 pitch_assumed_zero=True
  * ``one_family_only``   : 只给了一个消失点而模式要求两族（self_calibrate_f /
                             estimate_angle 的默认模式）
  * ``vps_not_orthogonal``: 两族消失点解出的 f^2 <= 0

所有"不可用"结果里 psi_deg 一律为 None；诊断字段（pitch/posture 等）保留，
但不得被当成角度结果使用。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np

# --------------------------------------------------------------------------
# constants straight from the project's measurements
# --------------------------------------------------------------------------
FOV_GO2_H_DEG = 95.33          # go2_agent/calibration.py: FOV_CENTER_DEG (measured)
WIDTH_GO2_PX = 1280            # go2_agent/calibration.py: IMAGE_WIDTH_PX
HEIGHT_GO2_PX = 720
MOUNT_PITCH_DEG = 0.0          # D21: 安装角 0°，站立时光轴水平

ROLL_TOL_DEG = 3.0             # 两族水平消失点共行的容忍度（roll≈0 假定）
VP_INFINITE_PX = 1.0e9         # |u-cx| 超过它按"消失点在无穷远"处理（数值阈值）
MAX_SIGMA_PSI_DEG = 5.0        # 仅用于 estimate_angle 的软判据，不作为硬门限

POSTURE_STANDING = "standing"
NON_STANDING_POSTURES = ("sitting", "prostrate", "stand_down", "lying", "prone",
                         "unknown", "unknown_posture")

# reason codes (stable strings; stage 3/4 code and the agent layer key off these)
OK = "ok"
VP_AT_INFINITY = "vp_at_infinity"
F_INVALID = "f_invalid"
POSTURE_NOT_STANDING = "posture_not_standing"
ROLL_TOO_LARGE = "roll_too_large"
PITCH_UNAVAILABLE = "pitch_unavailable"
ONE_FAMILY_ONLY = "one_family_only"
VPS_NOT_ORTHOGONAL = "vps_not_orthogonal"
PRINCIPAL_POINT_INVALID = "principal_point_invalid"


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class AngleEstimate:
    """Result of turning a vanishing point into the signed wall angle ψ (D17)."""

    available: bool
    psi_deg: Optional[float]                 # folded ψ, (−90, +90]; None if unavailable
    reason: str                              # OK or one of the reason codes above
    detail: str = ""
    # D24: 折叠值必须配这两个字段
    psi_ambiguous: bool = True               # 只能确定到"差 180°"
    facing: Optional[str] = None             # "wall" | "away" | None
    n_families: int = 1                      # 本结果用了几族墙面方向（1 或 2）
    reference_family: Optional[int] = None   # 返回的 ψ 对应 vps 里的第几族（0/1）
    # diagnostics -- numbers here are never an angle result
    f_px: Optional[float] = None
    f_eff_px: Optional[float] = None
    pitch_deg: Optional[float] = None
    pitch_assumed_zero: bool = False
    posture: str = ""
    roll_deg: float = 0.0
    delta_px: Optional[float] = None         # horizon offset Δ = f·tan(pitch)
    u_offset_px: Optional[float] = None      # u_vp - cx
    sigma_psi_deg: Optional[float] = None    # only if sigma_u_px was supplied
    # derived semantics for logging (never used as the returned angle)
    facing_semantics: str = (
        "psi=0: 正对墙面; psi=±90: 与墙面平行; 逆时针为正; 范围(-90,90]")

    @property
    def is_usable(self) -> bool:
        return self.available and self.psi_deg is not None

    @property
    def usable_for_turning(self) -> bool:
        """D24：psi_ambiguous=True 时禁止把 ψ 当有向角做转向决策。"""
        return self.is_usable and (not self.psi_ambiguous) and self.facing is not None


@dataclass(frozen=True)
class FocalEstimate:
    """Result of the orthogonal-two-VP focal self-calibration (mode B)."""

    available: bool
    f_px: Optional[float]
    reason: str
    detail: str = ""
    sigma_f_px: Optional[float] = None
    sigma_f_over_f: Optional[float] = None
    f_over_width: Optional[float] = None
    principal_point: tuple[float, float] = (0.0, 0.0)
    f2_px2: Optional[float] = None           # the raw −(v1−c)·(v2−c) value


@dataclass(frozen=True)
class HomographyResult:
    """Result of the synthetic-yaw homography used for stage-4 evaluation."""

    image: np.ndarray                        # warped image (same dtype/shape as input)
    H: np.ndarray                            # 3×3 homography, source -> destination
    theta_deg: float
    valid_mask: np.ndarray                   # float32 0..1, 1 = pixel came from inside src
    valid_pixel_fraction: float
    recommended: bool                        # |theta| inside the validated range
    warning: str = ""


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def fold180_deg(x: float) -> float:
    """Fold an angle in degrees to (−90°, +90°]  (D17's declared range).

    −90 and +90 are the same physical direction; the closed end is +90.
    """
    y = math.fmod(x + 90.0, 180.0)
    if y <= 0.0:
        y += 180.0
    return y - 90.0


def fold180_rad(x: float) -> float:
    """Radian version of fold180_deg."""
    y = math.fmod(x + math.pi / 2.0, math.pi)
    if y <= 0.0:
        y += math.pi
    return y - math.pi / 2.0


def f_from_fov(fov_h_deg: float = FOV_GO2_H_DEG,
               width_px: float = WIDTH_GO2_PX) -> float:
    """f = (W/2) / tan(FOV_H/2).  95.33°, 1280 px -> 583.070 px."""
    if not (0.0 < fov_h_deg < 180.0) or width_px <= 0:
        raise ValueError("fov_h_deg must be in (0,180) and width_px > 0")
    return (float(width_px) / 2.0) / math.tan(math.radians(fov_h_deg) / 2.0)


def intrinsics_from_fov(fov_h_deg: float = FOV_GO2_H_DEG,
                        width_px: int = WIDTH_GO2_PX,
                        height_px: Optional[int] = None,
                        principal_point: Optional[tuple[float, float]] = None) -> np.ndarray:
    """3×3 pinhole K from the measured horizontal FOV and image size.

    height_px defaults to the Go2 aspect (9:16 -> 720 at 1280 wide).  The principal
    point defaults to the image centre.  Only the horizontal FOV was measured (the
    vertical one is derived from the aspect ratio -- see calibration.py).
    """
    f = f_from_fov(fov_h_deg, width_px)
    cx, cy = (principal_point if principal_point is not None
              else (width_px / 2.0, (height_px if height_px else width_px * 9 / 16) / 2.0))
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=float)


def pitch_deg_from_imu_rpy_rad(rpy) -> tuple[Optional[float], bool, str]:
    """Camera pitch in degrees from the robot's IMU rpy (radians), D21.

    Unitree / the project's telemetry report rpy in **radians** (see
    apps/sim/controller.py, where ``rpy=[0,0,yaw_rad]``).  The mount angle is 0°.

    Returns (pitch_deg, available, note).  ``available=False`` means the caller
    should fall back to 0 and set ``pitch_assumed_zero`` (D21).
    """
    try:
        if rpy is None or len(rpy) < 2:
            return None, False, "IMU rpy 不可用"
        pitch = float(rpy[1])
    except (TypeError, ValueError):
        return None, False, "IMU rpy 无法解析"
    if not math.isfinite(pitch):
        return None, False, "IMU rpy[1] 非有限"
    return math.degrees(pitch) + MOUNT_PITCH_DEG, True, ""


def camera_pitch_deg(imu_rpy_rad=None, posture: str = POSTURE_STANDING,
                     require_pitch: bool = False) -> tuple[Optional[float], bool, str]:
    """Camera pitch for the current posture, following D21.

    * non-standing posture -> (None, False, "姿态不是 standing …") and the caller
      must treat the frame as unavailable;
    * rpy unavailable -> (MOUNT_PITCH_DEG, True, note) **with the 0° fallback**,
      and the caller must flag ``pitch_assumed_zero=True``;
    * require_pitch=True and rpy unavailable -> (None, False, ...) -> unavailable.
    """
    if posture != POSTURE_STANDING:
        return None, False, (
            "姿态 %r 不是 standing：sitting 相机上仰 60°，stand_down 光轴下俯，"
            "水平消失点模型失效（D21）" % (posture,))
    pitch, ok, note = pitch_deg_from_imu_rpy_rad(imu_rpy_rad)
    if not ok:
        if require_pitch:
            return None, False, note
        return MOUNT_PITCH_DEG, True, note + "；回退 0°，pitch_assumed_zero=True（D21）"
    return pitch, True, note


def horizon_offset_px(f_px: float, pitch_deg: float) -> float:
    """Δ = f·tan(pitch): horizon row relative to the principal point."""
    return float(f_px) * math.tan(math.radians(float(pitch_deg)))


def f_effective(f_px: float, pitch_deg: float) -> float:
    """f_eff = sqrt(f² + Δ²) = f / cos(pitch): the azimuth-equivalent focal length."""
    d = horizon_offset_px(f_px, pitch_deg)
    return math.hypot(float(f_px), d)


def _validate_f(f_px: Optional[float]) -> Optional[str]:
    if f_px is None:
        return F_INVALID
    try:
        f = float(f_px)
    except (TypeError, ValueError):
        return F_INVALID
    if not math.isfinite(f) or f <= 0.0:
        return F_INVALID
    return None


# --------------------------------------------------------------------------
# core: VP column <-> signed wall angle ψ (D17)
# --------------------------------------------------------------------------
def psi_from_vp(u: float, f: float, pitch: Optional[float],
                posture: str = POSTURE_STANDING, *,
                principal_x: float = 0.0,
                roll_deg: float = 0.0,
                require_pitch: bool = False,
                sigma_u_px: Optional[float] = None) -> AngleEstimate:
    """Vanishing-point column -> signed wall angle ψ (D17 convention).

    Parameters
    ----------
    u : float
        消失点列坐标。若给 principal_x，则 u 是绝对列；默认 principal_x=0，
        即 u 视为相对主点的偏移 (u_vp - cx)。
    f : float
        像素焦距（模式 A：由 95.33°/1280 px 推得；模式 B：由 self_calibrate_f）。
    pitch : float | None
        相机俯仰角（度，抬头为正）。None 时按 D21 回退 0 并标记 pitch_assumed_zero。
    posture : str
        D21：只有 "standing" 可用；sitting / stand_down 等一律不可用。
    principal_x, roll_deg, require_pitch, sigma_u_px : keyword-only
        roll_deg 超过 ROLL_TOL_DEG 判不可用；sigma_u_px 给了才返回 σψ。
        注意：单族消失点分辨不出墙在狗的左/右（也分辨不出正对/背对），输出的 ψ 是
        mod 180° 的折叠值。知道墙在哪一侧时如何还原分支，见模块 docstring 与
        ``disambiguate``（D18，接口冻结、实现后置）。
    """
    # ---- hard gates first: never return a number if any of these fails
    if posture != POSTURE_STANDING:
        return AngleEstimate(
            available=False, psi_deg=None, reason=POSTURE_NOT_STANDING,
            detail="姿态 %r 不是 standing（D21）" % (posture,), posture=posture,
            roll_deg=float(roll_deg))
    if not math.isfinite(float(roll_deg)) or abs(float(roll_deg)) > ROLL_TOL_DEG:
        return AngleEstimate(
            available=False, psi_deg=None, reason=ROLL_TOO_LARGE,
            detail="|roll|=%.3f° > %.1f°：两族水平消失点不再共行，模型失效"
                   % (abs(float(roll_deg)), ROLL_TOL_DEG),
            posture=posture, roll_deg=float(roll_deg))
    err = _validate_f(f)
    if err:
        return AngleEstimate(available=False, psi_deg=None, reason=err,
                             detail="f=%r 非法" % (f,), posture=posture,
                             roll_deg=float(roll_deg))

    f_px = float(f)
    if pitch is None:
        if require_pitch:
            return AngleEstimate(
                available=False, psi_deg=None, reason=PITCH_UNAVAILABLE,
                detail="require_pitch=True 但 pitch=None（IMU 不可用）",
                posture=posture, f_px=f_px, roll_deg=float(roll_deg))
        pitch_deg = MOUNT_PITCH_DEG          # D21 fallback
        pitch_assumed_zero = True
        pitch_note = "pitch 缺省；回退 0°，pitch_assumed_zero=True（D21）"
    else:
        pitch_deg = float(pitch) + MOUNT_PITCH_DEG
        pitch_assumed_zero = False
        pitch_note = ""

    try:
        u_f = float(u)
    except (TypeError, ValueError):
        u_f = float("nan")
    if not math.isfinite(u_f):
        return AngleEstimate(available=False, psi_deg=None, reason=VP_AT_INFINITY,
                             detail="消失点列坐标非有限：墙面迹线在图像上严格平行，"
                                    "单族消失点不可观测",
                             posture=posture, f_px=f_px, pitch_deg=pitch_deg,
                             pitch_assumed_zero=pitch_assumed_zero,
                             roll_deg=float(roll_deg))
    du = u_f - float(principal_x)
    if abs(du) > VP_INFINITE_PX:
        return AngleEstimate(available=False, psi_deg=None, reason=VP_AT_INFINITY,
                             detail="|u-cx|=%.3e px > %.0e px，按消失点在无穷远处理"
                                    % (abs(du), VP_INFINITE_PX),
                             posture=posture, f_px=f_px, pitch_deg=pitch_deg,
                             pitch_assumed_zero=pitch_assumed_zero,
                             roll_deg=float(roll_deg), u_offset_px=du)

    delta_px = horizon_offset_px(f_px, pitch_deg)
    f_eff = f_effective(f_px, pitch_deg)
    delta = math.atan2(du, f_eff)            # trace bearing relative to heading
    psi = math.degrees(fold180_rad(delta - math.pi / 2.0))

    sigma_psi = None
    if sigma_u_px is not None:
        try:
            s_u = float(sigma_u_px)
        except (TypeError, ValueError):
            s_u = float("nan")
        if math.isfinite(s_u) and s_u >= 0:
            sigma_psi = math.degrees(s_u * f_eff / (f_eff ** 2 + du ** 2))

    # D24: a single wall family cannot tell "facing the wall" from "back to the
    # wall" (h and -h produce the same vanishing points), so the folded psi is
    # ambiguous and facing is unknown.  estimate_angle() clears this when two
    # families corroborate the geometry.
    return AngleEstimate(
        available=True, psi_deg=psi, reason=OK,
        detail=pitch_note, f_px=f_px, f_eff_px=f_eff, pitch_deg=pitch_deg,
        pitch_assumed_zero=pitch_assumed_zero, posture=posture,
        roll_deg=float(roll_deg), delta_px=delta_px, u_offset_px=du,
        sigma_psi_deg=sigma_psi, psi_ambiguous=True, facing=None,
        n_families=1, reference_family=None)


def vp_from_psi(psi_deg: float, f: float, pitch: Optional[float] = 0.0, *,
                principal_x: float = 0.0, principal_y: float = 0.0) -> tuple[float, float]:
    """Inverse of :func:`psi_from_vp`: signed angle ψ -> vanishing point (u, v).

    Returns absolute (u, v) if principal_x/principal_y are given (default 0,0 ->
    returns offsets relative to the principal point).  ψ=0 (facing the wall) maps
    to a VP at ±infinity; ψ=±90 (parallel to the wall) maps to the image column of
    the principal point, row = principal_y + Δ.

    ψ and ψ+180 are the same physical configuration; use fold180_deg first if the
    input may be outside (−90, 90].
    """
    f_px = float(f)
    err = _validate_f(f_px)
    if err:
        raise ValueError("f must be finite and > 0")
    pitch_deg = MOUNT_PITCH_DEG if pitch is None else float(pitch)
    f_eff = f_effective(f_px, pitch_deg)
    delta_px = horizon_offset_px(f_px, pitch_deg)
    delta = fold180_rad(math.radians(float(psi_deg)) + math.pi / 2.0)
    du = f_eff * math.tan(delta)
    return principal_x + du, principal_y + delta_px


# --------------------------------------------------------------------------
# mode B: focal length from two orthogonal horizontal vanishing points
# --------------------------------------------------------------------------
def self_calibrate_f(vp1: Optional[Sequence[float]],
                     vp2: Optional[Sequence[float]],
                     principal_point: tuple[float, float] = (0.0, 0.0),
                     *,
                     sigma_vp_px: Optional[float] = None,
                     width_px: Optional[float] = None) -> FocalEstimate:
    """Solve f from two orthogonal horizontal directions (D8/D9, mode B).

        (u1-cx)(u2-cx) + (v1-cy)(v2-cy) = -f²      (IAC, principal point at centre)

    Parameters
    ----------
    vp1, vp2 : (u, v) or None.  None for either one means "only one wall family was
        detected" -> unavailable ``one_family_only`` (mode B cannot get f).
    principal_point : (cx, cy), assumed the image centre for mode B.
    sigma_vp_px : optional isotropic VP coordinate noise (px).  When given, the
        focal uncertainty is propagated analytically:

            d(f²) = -[(u2-cx)du1 + (u1-cx)du2 + (v2-cy)dv1 + (v1-cy)dv2]
            σ_f   = sqrt( Σ (∂f²/∂x_i)² σ_i² ) / (2 f)

        (This is what selfcheck.py compares against Monte-Carlo noise tests.)
    width_px : optional, to also report f/width (scale-free).
    """
    if vp1 is None or vp2 is None:
        return FocalEstimate(available=False, f_px=None, reason=ONE_FAMILY_ONLY,
                             detail="模式 B 需要两族正交墙面方向；只检测到一族",
                             principal_point=principal_point)
    try:
        cx, cy = float(principal_point[0]), float(principal_point[1])
        u1, v1 = float(vp1[0]), float(vp1[1])
        u2, v2 = float(vp2[0]), float(vp2[1])
    except (TypeError, ValueError, IndexError):
        return FocalEstimate(available=False, f_px=None, reason=PRINCIPAL_POINT_INVALID,
                             detail="消失点/主点无法解析", principal_point=principal_point)
    if not all(math.isfinite(x) for x in (cx, cy, u1, v1, u2, v2)):
        return FocalEstimate(available=False, f_px=None, reason=VP_AT_INFINITY,
                             detail="消失点或主点含非有限值",
                             principal_point=principal_point)
    du1, dv1 = u1 - cx, v1 - cy
    du2, dv2 = u2 - cx, v2 - cy
    f2 = -(du1 * du2 + dv1 * dv2)
    if not math.isfinite(f2) or f2 <= 0.0:
        return FocalEstimate(available=False, f_px=None, reason=VPS_NOT_ORTHOGONAL,
                             detail="(v1-c)·(v2-c) >= 0：两个方向不构成正交对，"
                                    "解不出正的 f²",
                             principal_point=principal_point, f2_px2=f2)
    f = math.sqrt(f2)
    out = FocalEstimate(available=True, f_px=f, reason=OK,
                        principal_point=principal_point, f2_px2=f2,
                        f_over_width=(f / float(width_px) if width_px else None))
    if sigma_vp_px is not None:
        try:
            s = float(sigma_vp_px)
        except (TypeError, ValueError):
            s = float("nan")
        if math.isfinite(s) and s >= 0.0:
            var_f2 = (s ** 2) * (du2 ** 2 + du1 ** 2 + dv2 ** 2 + dv1 ** 2)
            sf = math.sqrt(max(0.0, var_f2)) / (2.0 * f)
            out = FocalEstimate(
                available=True, f_px=f, reason=OK,
                sigma_f_px=sf, sigma_f_over_f=sf / f,
                principal_point=principal_point, f2_px2=f2,
                f_over_width=(f / float(width_px) if width_px else None),
                detail="σ_f 由 σ_vp=%.3f px 解析传播" % s)
    return out


# --------------------------------------------------------------------------
# synthetic-yaw homography for stage-4 evaluation
# --------------------------------------------------------------------------
def synthetic_yaw_homography(image: np.ndarray, theta_deg: float,
                             K: np.ndarray, *,
                             pitch_deg: float = 0.0,
                             border_mode: int = None,
                             border_value: float = 0.0) -> HomographyResult:
    """Warp an image by a known camera yaw θ about the world vertical (stage 4 GT).

    H = K · R(axis = world up expressed in this camera frame, angle = θ) · K⁻¹

    **Sign**: θ > 0 is a counter-clockwise (left) camera yaw, matching D17's
    "逆时针为正".  Consequently the recovered ψ shifts by exactly +θ (folded to
    (−90, 90]): ``psi' = fold180(psi + theta)``.  selfcheck.py T5 asserts this.

    * ``pitch_deg`` is the camera elevation (head-up positive).  With pitch=0 the
      axis is the camera y axis, exactly the yaw that a level mount produces.  When
      the camera is pitched, rotating about the camera y axis would introduce roll
      and break the "two horizontal VPs stay on one row" model -- so the axis is the
      world vertical expressed in the camera frame: ``(0, -cos p, sin p)``.
    * border: default ``cv2.BORDER_REFLECT_101`` so the frame border does not become
      a strong artificial straight line (a black border is detected as structure by
      line detectors; this was observed in stage-1 probe 03).  ``valid_mask`` marks
      which output pixels came from inside the source, so an evaluator can restrict
      measurement to unaffected pixels / drop a border band.

    **Valid θ range (measured, stage-1 probe 03)**: the fraction of output pixels
    with a source inside the image is ~1.00 at θ=0°, ~0.82 at ±10°, ~0.70 at ±20°,
    ~0.61 at ±30°.  Use |θ| ≤ 30° (preferably ≤ 20°); beyond that the effective
    content shrinks and the test stops being meaningful.  ``recommended`` reports
    this.  The GT is exact only **relative to the assumed K** (the photo's focal
    length is self-calibrated): this measures end-to-end geometry, not absolute
    accuracy against the real room.
    """
    import cv2                                  # local import: geometry stays pure-python

    K = np.asarray(K, dtype=float)
    if K.shape != (3, 3):
        raise ValueError("K must be a 3x3 intrinsic matrix")
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("K must have positive focal lengths")
    if border_mode is None:
        border_mode = cv2.BORDER_REFLECT_101

    f = 0.5 * (K[0, 0] + K[1, 1])
    cx, cy = K[0, 2], K[1, 2]
    pitch = math.radians(float(pitch_deg))
    axis = np.array([0.0, -math.cos(pitch), math.sin(pitch)], dtype=float)
    axis /= np.linalg.norm(axis)
    # sign chosen so that theta>0 is a CCW camera yaw (D17: 逆时针为正), i.e. the
    # heading bearing increases by theta and the recovered psi shifts by +theta.
    # selfcheck.py T5 asserts exactly this relation.
    R = cv2.Rodrigues(axis * -math.radians(float(theta_deg)))[0]
    H = K @ R @ np.linalg.inv(K)
    h, w = image.shape[:2]
    warped = cv2.warpPerspective(image, H, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=border_mode, borderValue=border_value)
    ones = np.full((h, w), 255, dtype=np.uint8)
    valid = cv2.warpPerspective(ones, H, (w, h), flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid_mask = (valid.astype(np.float32) / 255.0)
    frac = float(valid_mask.mean())
    recommended = abs(float(theta_deg)) <= 30.0
    warning = ""
    if not recommended:
        warning = ("|θ|=%.1f° 超出台阶 4 已验证范围（≤30°）；有效像素比例仅 %.2f，"
                   "图像边缘内容大量丢失" % (abs(float(theta_deg)), frac))
    return HomographyResult(
        image=warped, H=H, theta_deg=float(theta_deg), valid_mask=valid_mask,
        valid_pixel_fraction=frac, recommended=recommended, warning=warning)


# --------------------------------------------------------------------------
# higher-level orchestration (two families / mode A vs B / usability)
# --------------------------------------------------------------------------
def estimate_angle(vps: Sequence[Optional[Sequence[float]]],
                   *, mode: str = "auto",
                   f_px: Optional[float] = None,
                   pitch_deg: Optional[float] = None,
                   posture: str = POSTURE_STANDING,
                   roll_deg: float = 0.0,
                   principal_point: tuple[float, float] = (0.0, 0.0),
                   width_px: Optional[float] = None,
                   sigma_vp_px: Optional[float] = None,
                   sigma_u_px=None,
                   require_pitch: bool = False,
                   require_two_families: Optional[bool] = None,
                   reference_family: Optional[int] = None) -> AngleEstimate:
    """Turn one or two detected wall-family VPs into the D17 signed angle ψ.

    * ``mode="A"``: f known (Go2: 95.33° + 1280 px -> 583.070 px).  One family is
      enough; the returned ψ refers to **that family's wall normal**.
    * ``mode="B"``: f unknown -> self-calibrate from the two orthogonal VPs.
    * ``mode="auto"``: B if f_px is None, else A.

    Two-family observations return the ψ of ``vps[0]`` (the family the caller wants
    to measure) plus a consistency check that the second family's ψ differs from it
    by 90° (up to the fold); the caller picks the family via the D18 cross-modal
    prior.

    ``require_two_families`` defaults to True for modes "B"/"auto" and False for "A".
    With only one VP and two families required, the result is unavailable
    ``one_family_only`` -- never a number.
    """
    m = (mode or "auto").lower()
    if m == "auto":
        m = "a" if f_px is not None else "b"
    if m not in ("a", "b"):
        m = "b"
    obs = [vp for vp in vps if vp is not None]
    n_vps = len(obs)
    if require_two_families is None:
        require_two_families = (m == "b")
    if n_vps == 0:
        return AngleEstimate(available=False, psi_deg=None, reason=ONE_FAMILY_ONLY,
                             detail="没有检测到任何墙面族的消失点", posture=posture)
    if n_vps == 1 and require_two_families:
        return AngleEstimate(available=False, psi_deg=None, reason=ONE_FAMILY_ONLY,
                             detail="模式 %s 需要两族正交方向；只检测到一族"
                                    % m.upper(), posture=posture)

    # posture/roll must be checked even before f handling (they are global gates)
    if posture != POSTURE_STANDING:
        return AngleEstimate(available=False, psi_deg=None, reason=POSTURE_NOT_STANDING,
                             detail="姿态 %r 不是 standing（D21）" % (posture,),
                             posture=posture, roll_deg=float(roll_deg))
    if not math.isfinite(float(roll_deg)) or abs(float(roll_deg)) > ROLL_TOL_DEG:
        return AngleEstimate(available=False, psi_deg=None, reason=ROLL_TOO_LARGE,
                             detail="|roll|=%.2f° > %.1f°" % (abs(roll_deg), ROLL_TOL_DEG),
                             posture=posture, roll_deg=float(roll_deg))

    if m == "b":
        res = self_calibrate_f(obs[0], obs[1] if n_vps > 1 else None,
                               principal_point, sigma_vp_px=sigma_vp_px,
                               width_px=width_px)
        if not res.available:
            return AngleEstimate(available=False, psi_deg=None, reason=res.reason,
                                 detail=res.detail, posture=posture,
                                 roll_deg=float(roll_deg))
        f_used = res.f_px
    else:
        err = _validate_f(f_px)
        if err:
            return AngleEstimate(available=False, psi_deg=None, reason=err,
                                 detail="模式 A 需要已知焦距 f_px", posture=posture,
                                 roll_deg=float(roll_deg))
        f_used = float(f_px)

    # Evaluate each observed family.  With two families the returned psi refers to
    # the REFERENCE family: by default the wall the dog is most nearly facing (the
    # smaller |psi|); a caller (D18 lidar prior) can force one with reference_family.
    fams = []
    for k, vp in enumerate(obs):
        e = psi_from_vp(vp[0], f_used, pitch_deg, posture,
                        principal_x=principal_point[0], roll_deg=roll_deg,
                        require_pitch=require_pitch,
                        sigma_u_px=(sigma_u_px[k] if isinstance(sigma_u_px, (list, tuple))
                                    else sigma_u_px))
        if not e.available:
            return e
        fams.append(e)
    if reference_family is None:
        ref = min(range(len(fams)), key=lambda k: abs(fams[k].psi_deg))
    else:
        if not (0 <= int(reference_family) < len(fams)):
            raise ValueError("reference_family out of range")
        ref = int(reference_family)
    est = fams[ref]

    if n_vps >= 2:
        # orthogonality self-consistency: with two VPs the two folded psi must differ
        # by 90 deg (folded).  This holds BY CONSTRUCTION once f is solved from the
        # orthogonality constraint, so it only catches numerical problems -- it does
        # NOT prove the right families were chosen (see DESIGN.md 6.2).
        diff = fold180_deg(fams[0].psi_deg - fams[1].psi_deg)
        consistent = abs(abs(diff) - 90.0) <= 5.0
        if not consistent:
            return AngleEstimate(
                available=False, psi_deg=None, reason=VPS_NOT_ORTHOGONAL,
                detail="两族角度差 %.2f° 不接近 90°（应差 90°）" % diff,
                posture=posture, f_px=est.f_px, f_eff_px=est.f_eff_px,
                pitch_deg=est.pitch_deg, pitch_assumed_zero=est.pitch_assumed_zero,
                roll_deg=est.roll_deg, n_families=n_vps)
        # D24: two families + visibility convention -> the direction is resolved:
        # the measured wall faces the camera, so the dog is "facing" that wall.
        # "away" can only come from an external sensor (D18) seeing a wall behind.
        est = _replace(est, psi_ambiguous=False, facing="wall",
                       n_families=n_vps, reference_family=ref)
    else:
        # D24: a single family leaves the facing/away (180 deg) ambiguity open
        est = _replace(est, psi_ambiguous=True, facing=None,
                       n_families=1, reference_family=0)
    return est


def _replace(est: AngleEstimate, **changes) -> AngleEstimate:
    """frozen dataclass replace without importing dataclasses.replace on py3.6."""
    from dataclasses import replace as _dc_replace
    return _dc_replace(est, **changes)


# --------------------------------------------------------------------------
# D18 cross-modal prior: signature only, implementation deferred by design
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class DisambiguationResult:
    """Chosen visual hypothesis after applying the lidar wall-direction prior."""

    available: bool
    reason: str
    candidate_index: Optional[int] = None       # index into `candidates`
    psi_deg: Optional[float] = None
    supported_by: tuple[str, ...] = ()          # e.g. ("lidar_wall_normal",)
    detail: str = ""


def disambiguate(candidates: Sequence[AngleEstimate],
                 wall_directions: Sequence[float],
                 *, tol_deg: float = 10.0,
                 margin_deg: float = 3.0) -> DisambiguationResult:
    """Pick the visual wall-family hypothesis consistent with the lidar wall prior.

    D18: the dominant error is choosing the wrong pair of line families / the wrong
    wall ("翻族").  The lidar plugin (task 1) knows the wall directions in the robot
    frame, so the visual candidates can be constrained by it instead of relying on
    the single-frame score margin (which stage 1 showed does NOT predict flips).

    Parameters
    ----------
    candidates : sequence of AngleEstimate
        Candidate visual solutions, one per detected wall family.  Each ``psi_deg``
        is the D17 folded angle between the heading and that wall's normal.
    wall_directions : sequence of float
        Wall normal bearings in the **robot frame**, degrees, CCW positive, mod
        180 (a wall normal and its opposite describe the same wall).  This is what
        the lidar wall-detection path (task 1) produces; this function does not care
        how they were obtained.
    tol_deg : acceptance tolerance between a candidate's implied wall normal and the
        nearest lidar direction.
    margin_deg : the best candidate must beat the second-best by at least this much,
        otherwise the result is unavailable ("ambiguous") -- never guess.

    Returns
    -------
    DisambiguationResult
        ``candidate_index`` / ``psi_deg`` of the chosen candidate, or
        ``available=False`` with reason ``"no_prior"``, ``"no_match"`` or
        ``"ambiguous"``.  When the prior says the wall is behind the robot the
        caller may additionally set ``facing="away"`` (D24); this function reports
        the chosen bearing so the caller can do that.
    """
    if not candidates:
        return DisambiguationResult(available=False, reason="no_candidates")
    dirs = [fold180_deg(float(d)) for d in wall_directions]
    if not dirs:
        return DisambiguationResult(available=False, reason="no_prior")
    scored = []
    for idx, cand in enumerate(candidates):
        if not cand.available or cand.psi_deg is None:
            continue
        # psi = angle from the wall normal n to the heading h (D17), so the normal's
        # bearing relative to the heading is -psi (mod 180).
        n_rel = fold180_deg(-cand.psi_deg)
        best = min(abs(fold180_deg(n_rel - d)) for d in dirs)
        scored.append((best, idx))
    if not scored:
        return DisambiguationResult(available=False, reason="no_candidates")
    scored.sort()
    best_d, best_idx = scored[0]
    second_d = scored[1][0] if len(scored) > 1 else float("inf")
    if best_d > tol_deg:
        return DisambiguationResult(
            available=False, reason="no_match",
            detail="最近雷达墙面方向差 %.2f° > %.1f°" % (best_d, tol_deg))
    if second_d - best_d < margin_deg and second_d <= tol_deg:
        return DisambiguationResult(
            available=False, reason="ambiguous",
            detail="两个候选的匹配度接近（%.2f° vs %.2f°）" % (best_d, second_d))
    return DisambiguationResult(
        available=True, reason=OK, candidate_index=best_idx,
        psi_deg=candidates[best_idx].psi_deg,
        supported_by=("lidar_wall_normal",),
        detail="匹配残差 %.2f°（次优 %.2f°）" % (best_d, second_d))
