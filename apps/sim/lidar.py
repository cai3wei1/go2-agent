"""
lidar.py -- 累积地图。

本文件实现的规则，仅此而已：

    每一帧，取激光雷达在机体坐标系中测得的点，连同机器人当时认为自己拥有的位姿，
    把它们放入同一个固定坐标系：

        p_world = (x, y) + R(theta) * p_body

    然后就让它们永远留在那里。

地图就是世界坐标系中一组普通的占据体素单元。读取它就是一次字典读取：读出时不会
对任何东西做变换、移动或重新投影。这正是它保持刚性的原因，也是为什么航向漂移会
表现为机器人重访某区域处的一条未对齐接缝，而不是一堆鬼影副本。
"""
from __future__ import annotations

import math
import random
from typing import Any, Optional

import numpy as np

from .params import LidarParams
from .world import FLOOR_Z_IN_BODY, LIDAR_Z_IN_BODY, Pose, World

# 低于此值时，机器人算作“没有移动”，一帧会被视为对已知几何的重复观察，而不是新的发现。
MOVE_EPS_M = 0.02
TURN_EPS_RAD = math.radians(0.5)
# 站立不动时采集的一帧中保留的回波比例。
IDLE_KEEP = 0.02

# 仰角的工作范围。传感器标称覆盖到 -90°，但本仿真的距离噪声是沿射线加的，换算到
# 高度会乘以 tan(仰角)：-85° 时 1.5 cm 的距离噪声会变成 17 cm 的高度噪声，-89° 时
# 会变成 86 cm。把范围夹到 [-80°, +15°]，让噪声留在模型适用的区间内。
ELEV_MIN_RAD = math.radians(-80.0)
ELEV_MAX_RAD = math.radians(15.0)


class LidarSim:
    """一个扫描器，以及它所供给的累积地图。"""

    def __init__(self, world: World, params: LidarParams,
                 rng: random.Random) -> None:
        self.world = world
        self.params = params
        self.rng = rng
        # 固定坐标系中的占据单元：(ix, iy, iz) -> 首次看到的时间。
        self._voxels: dict[tuple[int, int, int], float] = {}
        self._last_pose: Optional[Pose] = None
        self.frames = 0
        self.last_points = 0
        # Every pose the lidar has swept from, deduped by 5 cm. The planning grid's
        # known area is derived from these: the wall lines alone are too sparse to
        # describe a real flat, and a bbox of the points clips the far end of the
        # sweep. Memory is bounded, and clear() drops it with the map.
        self._pose_history: list[tuple[float, float]] = []
        self._pose_history_max = 4000
        self._pose_min_spacing = 0.05

    # -- 辅助函数 ----------------------------------------------------------

    @property
    def _voxel(self) -> float:
        """体素边长，单位米。"""
        return max(0.01, float(self.params.voxel_m))

    def clear(self) -> None:
        """忘记整张地图。用于重置和刷新。"""
        self._voxels.clear()
        self._last_pose = None
        self._pose_history.clear()

    # -- 单帧 --------------------------------------------------------

    def scan(self, true_pose: Pose, odom_pose: Pose, now: float) -> int:
        """测量一帧并将其并入地图。

        `true_pose` 决定射线击中什么：传感器确实在那里。
        `odom_pose` 决定回波被写入哪里：机器人使用它相信的位姿。
        两者之差就是航位推算误差，也正是它让重复到访的位置落得略有偏差。

        返回新增的体素数。
        """
        self._note_pose(odom_pose)
        # ------------------------------------------------------------------
        # 1) 读取参数并缓存每帧都要用的常量
        # ------------------------------------------------------------------
        # p 是本帧使用的雷达参数对象：最大量程、噪声标准差、丢包率、
        # 仰角层数与范围、方位角步长、体素边长、衰减时间等，全都从这里取。
        p = self.params
        # v 是体素边长（米）。后面把世界坐标换算成整数体素索引时要用它做除数，
        # 缓存成局部变量，避免在双层循环里反复走一次 property 调用。
        v = self._voxel
        # sensor_z 是传感器光心在机体坐标系中的高度（米）。
        # 它等于“地面在机体坐标系中的 z 偏移”加上“雷达相对地面的高度偏移”。
        # 之所以要这么算，是因为机体原点在地面高度，而射线是从雷达出射的，
        # 光心高度必须先补偿掉，否则算出来的 z 会整体偏低。
        sensor_z = FLOOR_Z_IN_BODY + LIDAR_Z_IN_BODY   # 传感器离地高度

        # ------------------------------------------------------------------
        # 2) 生成本帧的扫描方向集合
        # ------------------------------------------------------------------
        # elevations 是若干仰角（弧度），代表多线雷达的每一线，
        # 或者单线雷达近似出的若干条假想仰角。同一方位角上要为每条线各打一条射线。
        non_rep = bool(getattr(p, "non_repetitive", False))
        elevations = [] if non_rep else self._elevations()
        # azimuths 是在一圈 360° 内按步长切分出的所有方位角（弧度，机体坐标系）。
        # 方位角是水平方向的扫描角，0 表示机器人正前方。
        azimuths = self._azimuths()

        # ------------------------------------------------------------------
        # 3) 决定本帧哪些“细部件”可以丢失
        # ------------------------------------------------------------------
        # 一个很薄的部件在同一帧中要么被看见，要么不被看见；如果按仰角分别决定，
        # 就会让同一根椅子腿在它的高度层之间闪烁。
        # _thin_boxes 返回一组“本帧看不见”的箱子索引；这些箱子在本帧的所有仰角上
        # 统一被跳过，从而保证同一帧内对同一个薄物体的观测是自洽的。
        thin = self._thin_boxes()

        # ------------------------------------------------------------------
        # 4) 判断机器人是否原地不动
        # ------------------------------------------------------------------
        # _moved 会比较本次 true_pose 与上一帧记录的位姿：超过 MOVE_EPS_M 或
        # TURN_EPS_RAD 就认为发生了新发现，返回 True；否则返回 False。
        # 注意这里用的是 true_pose（真实位姿）而不是 odom_pose（估计位姿），
        # 因为“是否真的移动了”是一个物理事实，而写入位置才需要用到带误差的估计位姿。
        # 同时 _moved 内部会更新 _last_pose，所以它必须在每帧开始时被调用一次。
        idle = not self._moved(true_pose)

        # added 累计本帧真正写进地图的新体素数量，作为返回值告诉调用方
        # 本帧贡献了多少新信息（便于统计、调试、判断建图是否饱和）。
        added = 0

        # ------------------------------------------------------------------
        # 5) 最外层循环：遍历所有方位角（每条水平方向各打一条射线）
        # ------------------------------------------------------------------
        for az in azimuths:
            # 传感器报告的是机体坐标系中的角度：0 是机器人正前方，而不是世界 +x 方向。
            # 投射射线需要世界方向；存储的偏移仍留在机体坐标系中，因为位姿是在
            # 后面的配准步骤中才应用的。
            #
            # body_dx / body_dy 是机体坐标系下单位射线的 x、y 分量，
            # 因为打的是水平射线，所以不需要 z 分量。
            body_dx, body_dy = math.cos(az), math.sin(az)
            # 下面这两个量是同一方向在世界坐标系中的分量：
            # 把机体方位角加上机器人当前偏航角 true_pose.yaw 就得到世界方位角。
            # 注意这里用 true_pose.yaw 而不是 odom_pose.yaw：射线到底会不会撞上东西，
            # 取决于传感器真实的朝向，所以在“投射”阶段必须用真实位姿。
            world_az = az + true_pose.yaw
            ray_dx, ray_dy = math.cos(world_az), math.sin(world_az)

            # ------------------------------------------------------------------
            # 6) 在世界里投射这一条水平射线，拿到它穿过的所有表面
            # ------------------------------------------------------------------
            # cast_azimuth 返回 hits：一组 (distance, z_bottom, z_top)，
            # 表示这条水平射线由近到远先后穿过的所有垂直面，
            # 以及每个面在距离 distance 处的下沿和上沿高度。
            # 这里只需要“有哪些面、在多远处”，还不需要区分是哪一条仰角线命中了它。
            # max_range_m 是雷达的最大量程，超过这个距离的面根本不会被考虑。
            hits = self.world.cast_azimuth_boxes(true_pose.x, true_pose.y,
                                                 ray_dx, ray_dy, p.max_range_m)
            # 如果一条水平射线什么都没穿过（比如朝着一片开阔地），
            # 那么无论哪个仰角都不会命中，直接跳过整条方位角。
            if not hits:
                continue

            # ------------------------------------------------------------------
            # 7) 内层循环：对同一条方位角，遍历每一条仰角线
            # ------------------------------------------------------------------
            # Non-repetitive mode redraws the ladder for every azimuth, so no two
            # azimuths share the same vertical samples. Fixed mode reuses the one
            # computed above.
            azimuth_elevations = self._elevations() if non_rep else elevations
            for elev in azimuth_elevations:
                # _first_hit 会在 hits 中找出“在该仰角下射线实际撞到的第一个表面”，
                # 返回对应的距离；如果所有表面都够不着（太高或太低），返回 None。
                # 之所以要在这里做，是因为水平射线不关心仰角，而倾角射线会随仰角升高，
                # 可能直接掠过矮墙，或者钻到某个面下沿以下。
                dist = self._first_hit(hits, elev, sensor_z, p.max_range_m,
                                       true_pose.x, true_pose.y, ray_dx, ray_dy)
                if dist is None:
                    continue
                # 模拟丢点：每个回波以 dropout 概率被丢弃（例如传感器偶发漏检）。
                # rng.random() 返回 [0,1) 均匀随机数，小于概率就丢弃。
                if p.dropout and self.rng.random() < p.dropout:
                    continue
                # 模拟薄部件漏检：只有**命中的那个盒子**被判为本帧看不清时才丢弃。
                # 原来是"薄件集合非空就按概率丢所有回波"，等于薄件存在时连墙也会漏。
                hit_box = None
                for (_t, _z0, _z1, _box) in hits:
                    if abs(_t - dist) < 1e-6:
                        hit_box = _box
                        break
                if hit_box is not None and id(hit_box) in thin:
                    continue

                # 距离噪声应该加在距离上，而不是加在坐标上：真实测量值
                # 是沿射线方向出错的，而不是每个轴独立出错。
                # 所以下面是在标量 dist 上加一个高斯噪声，而不是在 x、y 上各加一个噪声，
                # 后者会让误差分布变成一个各向同性的圆斑，与物理不符。
                dist += self.rng.gauss(0.0, max(0.0, p.noise_m))
                # 噪声后可能变成非正数或超出量程，这类点没有物理意义，直接丢弃。
                # max(0.0, p.noise_m) 是防御性写法，即使参数被误设为负数也不会崩。
                if dist <= 0 or dist > p.max_range_m:
                    continue
                # Near blind zone: the L1 cannot report anything closer than 5 cm.
                if dist < getattr(p, "min_range_m", 0.0):
                    continue

                # --------------------------------------------------------------
                # 8) 由距离反算回波在机体坐标系中的三维位置
                # --------------------------------------------------------------
                # body 是本帧的“测量结果”，格式是 (x_b, y_b, z_b)：
                #   - x_b, y_b：水平方向用单位向量乘以距离；
                #   - z_b：出射点高度 sensor_z 加上沿仰角爬升的距离 dist * tan(elev)，
                #          再减去 FLOOR_Z_IN_BODY，把结果换算回“以地面为 z=0”的机体坐标系。
                # 之所以要减 FLOOR_Z_IN_BODY，是因为 body 约定原点在地面，
                # 而 sensor_z 是从地面起算的高度，两者需要统一基准。
                body = (body_dx * dist, body_dy * dist,
                        sensor_z + dist * math.tan(elev) - FLOOR_Z_IN_BODY)

                # --------------------------------------------------------------
                # 9) 用“机器人相信的位姿”把机体坐标映射到世界坐标
                # --------------------------------------------------------------
                # 这一步就是整个建图模型的核心公式：
                #     p_world = (x, y) + R(theta) * p_body
                # 注意用的是 odom_pose（估计位姿），不是 true_pose：
                # 机器人并不知道自己真实在哪里，它只能按自己相信的位置去放置点。
                # 正是 true_pose 与 odom_pose 的差，会在重访时造成那条错位接缝。
                point = _to_world(body, odom_pose)
                # The floor model is unbounded; a return that lands outside the storey
                # footprint came through an opening and is not part of the apartment.
                if not self.world.on_floor(point[0], point[1]):
                    continue

                # --------------------------------------------------------------
                # 10) 体素化：把连续的世界坐标量化成整数体素索引
                # --------------------------------------------------------------
                # 每个轴都除以体素边长 v，再四舍五入到最近的整数，作为该体素的编号。
                # 所有落在同一个体素里的点共享同一个 key，从而做到去重 ——
                # 这也正是为什么地图大小与点数无关、只与体素分辨率有关的根本原因。
                key = (int(round(point[0] / v)), int(round(point[1] / v)),
                       int(round(point[2] / v)))
                # 如果这个体素之前已经被占据过，就什么都不做。
                # 这样不会重复计数，也不会刷新它的“首次看到时间”，从而保留首次发现的时间戳。
                if key in self._voxels:
                    continue
                # 原地不动时的稀疏化：如果机器人这一帧没怎么动，绝大多数回波都是
                # 对同一片已知几何的重复观测，没必要全部写进地图。
                # 用 IDLE_KEEP（例如 2%）的概率随机保留一部分，其余直接丢弃，
                # 既控制了内存增长，又不会让已建好的地图完全冻结。
                if idle and self.rng.random() > IDLE_KEEP:
                    continue

                # --------------------------------------------------------------
                # 11) 登记新体素：记录首次看到的时间 now
                # --------------------------------------------------------------
                # 时间戳有双重用途：既可用于调试/统计，也被下面的衰减逻辑用来判断过期。
                # 注意只记录首次看到时间，后续重复观测不会再更新它（上面已有 continue）。
                self._voxels[key] = now
                # 本帧新增体素计数加一，最终作为 scan 的返回值。
                added += 1

        # ------------------------------------------------------------------
        # 12) 时间衰减：删除太久没有再被看到的体素
        # ------------------------------------------------------------------
        # 如果启用了衰减（decay_s > 0），把“首次看到时间早于 now - decay_s”的体素
        # 全部移除。这个机制可以处理环境变化（例如椅子被挪走），
        # 也可以防止长时间运行后地图无限膨胀。
        # 先构造列表再删除，是为了避免在遍历字典的同时修改字典（会抛 RuntimeError）。
        if p.decay_s > 0:
            cutoff = now - p.decay_s
            for key in [k for k, seen in self._voxels.items() if seen < cutoff]:
                del self._voxels[key]

        # ------------------------------------------------------------------
        # 13) 更新统计量并返回本帧新增的体素数
        # ------------------------------------------------------------------
        # frames 是累计扫描帧数，用于状态展示和外部监控。
        self.frames += 1
        # last_points 记录当前地图总点数（体素数），status() 会把它报出去。
        self.last_points = len(self._voxels)
        return added

    # -- 扫描几何 ----------------------------------------------------

    def _elevations(self) -> list[float]:
        """The elevation angles this call will cast at one azimuth.

        With `non_repetitive` on, this returns a *fresh* stratified random set
        every call: the vertical field is divided into `elev_steps` strata and one
        angle is drawn uniformly inside each. Calling it per azimuth, per frame,
        reproduces what the L1's rotating mirror does -- a single frame samples the
        90 degree field sparsely and differently at every azimuth, and successive
        frames land in different places, so the vertical gaps fill in over time.

        With it off, the old behaviour is preserved: a fixed ladder of
        `elev_steps` angles, identical every frame. That mode is kept because it
        is the v1 model against which earlier measurements were taken.
        """
        p = self.params
        n = max(1, int(p.elev_steps))
        lo, hi = p.elev_min_deg, p.elev_max_deg
        span = hi - lo
        if getattr(p, "non_repetitive", False):
            width = span / n
            raw = [math.radians(lo + width * (i + self.rng.random()))
                   for i in range(n)]
        elif n == 1:
            raw = [math.radians(lo)]
        else:
            raw = [math.radians(lo + span * i / (n - 1)) for i in range(n)]
        # Cap the elevation: the range-noise model adds sigma along the ray, and the
        # height error is sigma * tan(elevation), which explodes near -90 degrees.
        # Measured consequence of not capping: points 0.45 m below the floor.
        return [max(ELEV_MIN_RAD, min(ELEV_MAX_RAD, e)) for e in raw]

    def _azimuths(self) -> list[float]:
        """Azimuths for one frame.

        The real L1 is non-repetitive in azimuth as well as in elevation, and that is
        not a detail: with a fixed 1-degree grid a 5 cm object at 3 m (0.97 degree
        wide) can sit exactly between two rays and never be hit, no matter how long
        the robot stays still. Measured before this change: aiming straight at a
        kitchen utensil hit it, scanning that pose for 40 frames hit it zero times.
        The random sub-step offset per ray reproduces the coverage the real sensor
        gets from its non-repetitive pattern.
        """
        step = max(0.1, float(self.params.azimuth_step_deg))
        n = int(round(360.0 / step))
        if getattr(self.params, "non_repetitive", False):
            return [math.radians((a + self.rng.random()) * step) for a in range(n)]
        return [math.radians(a * step) for a in range(n)]

    def _thin_boxes(self) -> set[int]:
        """Box ids that are too narrow to be picked up this frame.

        Returns ids (not indices) so the caller can test the box it actually hit.
        """
        p = self.params
        if p.min_width_m <= 0 or p.thin_loss <= 0:
            return set()
        out = set()
        for box in self.world.boxes():
            if min(box.hx, box.hy) * 2.0 < p.min_width_m and self.rng.random() < p.thin_loss:
                out.add(id(box))
        return out

    @staticmethod
    def _first_hit(hits, elev: float, sensor_z: float, max_range: float,
                   ox: float, oy: float, dx: float, dy: float) -> Optional[float]:
        """Distance to the first surface this elevation actually meets.

        `hits` holds the boxes the horizontal ray crosses as
        (distance, z_bottom, z_top, box), nearest first.

        Three candidate families are considered and the nearest valid one wins:

          * a box's vertical faces -- the ray's height at the crossing distance must
            fall inside that box's z span, which is the original 2.5D test;
          * the floor plane at world z = 0, which only exists below the sensor;
          * a box's top face, entered from above, which requires the descending ray to
            land inside that box's footprint when it reaches the top height.

        Without the last two, a downward-looking sensor returns nothing at all: the
        real L1 on a Go2 points mostly at the floor.
        """
        tan_e = math.tan(elev)
        best = float("inf")

        # Floor plane. Height zero, so the distance is fixed per elevation.
        if tan_e < -1e-9:
            d_floor = (0.0 - sensor_z) / tan_e
            if 0.0 < d_floor <= max_range:
                best = d_floor

        for dist, z0, z1, box in hits:
            if dist >= best:
                break
            # Vertical face: does the ray's height fall inside this box's span?
            height = sensor_z + dist * tan_e
            if z0 <= height <= z1:
                best = dist
                continue
            if abs(tan_e) < 1e-9:
                continue
            # Top face, approached from above.
            if sensor_z > z1:
                d_top = (z1 - sensor_z) / tan_e
                if 0.0 < d_top < best and d_top <= max_range:
                    px, py = ox + d_top * dx, oy + d_top * dy
                    if box.contains_xy(px, py):
                        best = d_top

        return None if best == float("inf") else best

    def _moved(self, pose: Pose) -> bool:
        """自上一帧以来，机器人是否移动得足够多，从而算作新的发现？"""
        if self._last_pose is None:
            self._last_pose = Pose(pose.x, pose.y, pose.yaw)
            return True
        dx = pose.x - self._last_pose.x
        dy = pose.y - self._last_pose.y
        dyaw = abs(((pose.yaw - self._last_pose.yaw + math.pi)
                    % (2 * math.pi)) - math.pi)
        if math.hypot(dx, dy) > MOVE_EPS_M or dyaw > TURN_EPS_RAD:
            self._last_pose = Pose(pose.x, pose.y, pose.yaw)
            return True
        return False

    # -- 读取地图 --------------------------------------------------

    def points_world(self) -> np.ndarray:
        """地图，按存储原样。按设计，这里不应用任何变换。"""
        if not self._voxels:
            return np.zeros((0, 3))
        return np.array(list(self._voxels.keys()), dtype=float) * self._voxel

    def points_body(self, odom_pose: Pose) -> np.ndarray:
        """同一张地图，在机体坐标系中表示。

        这是对地图提出的问题，而不是对地图的更改：存储的单元保持不变。安全防护
        和雷达控件需要机体坐标，因为那是机器人进行推理所用的坐标系。
        """
        world = self.points_world()
        if not len(world):
            return world
        c, s = math.cos(-odom_pose.yaw), math.sin(-odom_pose.yaw)
        dx = world[:, 0] - odom_pose.x
        dy = world[:, 1] - odom_pose.y
        return np.stack([dx * c - dy * s,
                         dx * s + dy * c,
                         world[:, 2] - FLOOR_Z_IN_BODY], axis=1)

    def body_frame_sectors(self, odom_pose: Pose, z_lo: float = -0.02,
                           z_hi: float = 0.60,
                           max_range: float = 6.0) -> dict[str, Optional[float]]:
        """机体坐标系中每个 45 度扇区内的最近障碍物。

        有意从点云而不是从世界推导：真实机器人上的安全层看到的是点云，包括
        盲区。
        """
        # Counter-clockwise from +x, matching go2_agent/lidar/obstacles.py:
        # +45 deg is FRONT-LEFT and +90 deg is LEFT. The old order put
        # front_right at +45, so left/right were mirrored for every consumer.
        names = ["front", "front_left", "left", "back_left",
                 "back", "back_right", "right", "front_right"]
        points = self.points_body(odom_pose)
        out: dict[str, Optional[float]] = {name: None for name in names}
        if not len(points):
            return out

        band = points[(points[:, 2] >= z_lo) & (points[:, 2] <= z_hi)]
        if not len(band):
            return out

        radius = np.hypot(band[:, 0], band[:, 1])
        bearing = (np.degrees(np.arctan2(band[:, 1], band[:, 0])) + 360.0) % 360.0
        keep = radius <= max_range
        radius, bearing = radius[keep], bearing[keep]

        for i, name in enumerate(names):
            centre = i * 45.0
            lo = (centre - 22.5) % 360.0
            hi = (centre + 22.5) % 360.0
            inside = ((bearing >= lo) & (bearing < hi)) if lo < hi else (
                (bearing >= lo) | (bearing < hi))
            if inside.any():
                out[name] = float(radius[inside].min())
        return out

    def _note_pose(self, pose: Pose) -> None:
        """Remember where the sweep happened (map frame = odom pose)."""
        if self._pose_history:
            lx, ly = self._pose_history[-1]
            if math.hypot(pose.x - lx, pose.y - ly) < self._pose_min_spacing:
                return
        self._pose_history.append((float(pose.x), float(pose.y)))
        if len(self._pose_history) > self._pose_history_max:
            del self._pose_history[: len(self._pose_history) // 4]

    def coverage_bbox(self) -> Optional[tuple[float, float, float, float]]:
        """World bbox of everything the lidar could have seen.

        A disc of `max_range_m` around every pose, as one bbox: the planning grid's
        known area uses this so a swept-but-sparse patch is not called "unknown".
        """
        if not self._pose_history:
            return None
        r = float(getattr(self.params, "max_range_m", 6.0))
        xs = [p[0] for p in self._pose_history]
        ys = [p[1] for p in self._pose_history]
        return (min(xs) - r, max(xs) + r, min(ys) - r, max(ys) + r)

    def status(self) -> dict[str, Any]:
        bbox = self.coverage_bbox()
        return {"voxels": len(self._voxels), "frames": self.frames,
                "voxel_m": self._voxel, "decay_s": self.params.decay_s,
                "last_points": self.last_points,
                "max_range_m": float(getattr(self.params, "max_range_m", 6.0)),
                "poses": len(self._pose_history),
                "scan_bbox": ([round(v, 2) for v in bbox] if bbox else None)}


def _to_world(body: tuple[float, float, float], pose: Pose
              ) -> tuple[float, float, float]:
    """p_world = (x, y) + R(theta) * p_body。

    只在一个地方写一次，因为这一行就是整个建图模型：测量值相对于机器人，
    位姿把它放置到位，之后这个点就不再移动。
    """
    x, y, z = body
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    # R(theta) 就是 [[c, -s], [s, c]]：先把机体偏移旋转到世界朝向，
    # 再加上机器人的位置。三个分量缺一不可 —— x、y 丢了整张图会塌成一个点。
    return (pose.x + x * c - y * s,
            pose.y + x * s + y * c,
            z + FLOOR_Z_IN_BODY)