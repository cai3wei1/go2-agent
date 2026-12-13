# 激光雷达（lidar）

用 L2 雷达做**真实测距**。这是判断"能不能过去"的正确工具——相机方案（`vision`）
只能看见 YOLO 认识的类别，纸箱、机械臂、人形机器人它都看不见。

```
go2_agent/lidar/
├── decoder.py     解出点云（不再自己展开位图，库有现成的）
├── frame.py       odom 世界系 → 机体系（点云**不是**机器人相对的）
├── obstacles.py   点云 → 八方向最近距离 → 能否通行
├── lidar.py       Go2Lidar：订阅、新鲜度、查询接口
└── raw_hook.py    备用：在库解码前劫持原始缓冲区（当前用不到）
```

## 实测数据

```
话题        rt/utlidar/voxel_map_compressed
频率        8 Hz
每帧点数    约 39,000
分辨率      0.05 m
覆盖        x[-1.3, 5.1]  y[-4.3, 2.0]  z[-0.6, 1.2] m
传感器      固件 1.0.0.38，丢包率 0%，error_state 0
```

## 最重要的两条：必须做对的三件事

### 1. 必须把解码器切成 `native`（这一条最坑）

`WebRTCDataChannel.__init__` 里写死了：

```python
self.set_decoder(decoder_type = 'libvoxel')     # ← 默认值
```

而 **`libvoxel` 解码器返回的不是点云，是一堆 mujoco 网格数据**：

```python
{"point_count": 32252, "face_count": 47538,
 "positions": <570456 字节>, "uvs": ..., "indices": ...}
```

那几个 `positions` **不是坐标**——按 float32 解读得到 `NaN`、`0.0`、`2.0e+38`；
库自己按 `face_count * 12` 字节切片却当成 `point_count` 个顶点用，两个数还对不上
（32252 vs 47538 vs 142614 个 float）。**看起来像数据，其实是网格。**

而 `native` 解码器返回真正的点云：`{"points": ndarray (N,3) 米}`。

所以订阅前**必须**：

```python
dc.set_decoder("native")
```

漏掉这一行的后果是：回调里拿到网格、找不到 `points`、然后你会以为是数据格式问题，
花几个小时去猜缓冲区的字节布局——我们就是这么过来的。官方示例里也是这么调的。

### 2. 点云在 odom 世界系，必须做坐标变换

`rt/utlidar/robot_pose` 的 `frame_id` 是 **`"odom"`**，不是机体。证据：一帧点云的
范围是 x[-1.125, 5.225]，而机器人此时站在 (2.06, -1.24)——**机器人在点云范围内的
一角，而不是原点**。机体系的点云永远以机器人为原点。

变换：`p_body = R(yaw)^T @ (p_odom - t_robot)`，位置来自 `robot_pose`（或遥测的
`position` 字段，两者一致）。

**只用 yaw，不用完整四元数**：机器人在地上走，用完整姿态会让"前方"跟着步态的俯仰
摇摆，障碍会随身体晃动忽隐忽现。

### 3. 必须排除地板，否则永远"四面被围"

点云是**累积的地形图**，绝大多数的点是**地板**。地板在每个方向都存在，所以
"每个方向最近的点"永远是地板——**而且永远正好等于你的过滤半径**，因为过滤半径
决定了从多远开始算。

实测：地板在机体系里占据 **z ≤ -0.02**，`z > +0.05` 一个点都没有。

| 高度带下限 | 结果 |
|---|---|
| -0.35 | 全方向 0.20-0.55 m（地板） |
| -0.05 | 全方向 0.25-0.34 m（地板） |
| **-0.02** | **正前 1.88、左 2.84、右 1.83 m（真实环境）** |

**另有一个自回波环**：最近的 15 个点在 `z = -0.075`、距离 0.06-0.16 m、覆盖所有
方向——那是雷达看到自己的安装座。所以 `DEFAULT_ROBOT_RADIUS_M = 0.20`。

**曾经把过滤半径设成 0.60 米，那是错的**：它把地板（0.35-0.6 m）也一起切掉了，
于是每个方向都报 0.60 米，看起来像"四面被围"。过滤半径不是越大越好。

## 接口

```python
from go2_agent.lidar import Go2Lidar

lidar = Go2Lidar(controller)
await lidar.start()          # 内部会 set_decoder("native")
await asyncio.sleep(3)       # 雷达需要几秒转起来

lidar.status()               # 是否在出数据、解码是否成功
lidar.clearance("front")     # 单方向净空
lidar.path_blocked()         # 能否前进
lidar.report()               # 八方向完整报告
```

驱动暴露的 HTTP 端点（agent 后端通过它们访问）：

| 端点 | 作用 |
|---|---|
| `GET /lidar/status` | 雷达状态、解码统计、来源 |
| `GET /lidar/obstacles` | 八方向距离 + 通行判断 |
| `GET /lidar/clearance?direction=front` | 单方向 |
| `GET /lidar/points?limit=4000` | 点云抽样（机体坐标系，调试/可视化用） |

Agent 工具：`lidar_check(direction)`、`lidar_path_clear(min_clearance_m)`、`lidar_status()`

## 语义约定（重要）

- **`None` / `null` 表示"未测量"，不是"通畅"。** 某方向没有回波说明那里没测到，
  把未知当成安全，正是机器人撞上唯一看不见的东西的方式。
- `touching=true` 表示机体半径内有回波，即"贴上了"。
- 所有查询都带时间戳；点云超过 `max_age_s`（默认 2 秒）就不返回结果，而是报"已过期"，
  避免把旧数据当成当前状态。

## 已知限制

- **点云是累积地图，不是单帧扫描。** 狗走过的地方会留在图里，所以
  "最近障碍"可能包含它曾经站过的地方。要彻底解决需要只消费单帧。
- 当前自身过滤靠半径 + 高度带两个阈值，都是**实测标定**的（0.20 m / -0.02 m）。
  换了雷达安装位置或地面材质，可能要重新标。
- 还没做点云可视化界面；`/lidar/points` 可以拿数据自己画。
