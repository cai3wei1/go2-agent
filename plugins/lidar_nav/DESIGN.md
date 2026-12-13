# 激光雷达点云语义感知与导航插件 — 第一阶段：勘察与设计

> **状态：只有设计与实测勘察，没有实现代码。** 本阶段不包含 `perception.py` / `planner.py` 等实现，只包含本文件与 `probe/` 下的探查脚本及其输出。
>
> **数据来源：仅仿真器（端口 8800，`--sim` 模式），未在真机验证。** 文中每个数字都注明由哪个脚本、在哪份输入上跑出；没测的写"未测量"。
>
> 写入范围：仅 `plugins/lidar_nav/`。没有修改仓库其他任何文件，没有重启/停止 8800、8000、5173，没有 git 提交。

---

## 0. 一页结论（TL;DR）

### 0.1 坐标系疑点（最重要）

`/lidar/points` 的 `frame="body"` **没有错**，但它的含义不是"一帧扫描"，而是：

> **整个累积点云地图，在查询那一刻、以机器人当前"相信的位姿"为原点，重新表达的机体坐标系。**

因此"点超出房间"有两层原因，都不是坐标变换 bug：

1. **机体坐标系的包围盒看起来超出房间，是当前位姿 + 房间旋转的几何必然。**
   房间是 9 m×6 m，机器人当前朝向相对世界约 96°；一个旋转后的矩形，其轴对齐包围盒的最大跨度可以接近房间对角线 10.82 m。用实测位姿做解析预测，机体 x 范围预测 `[-5.034, 2.082]`，实测 `[-5.038, 2.086]`——**相差 4 mm**。换成一帧全新干净扫描、同一真位姿，机体 y 范围 `[-5.267, 4.228]`，与实测 `[-5.327, 4.240]` 只差 6 cm。也就是说这个外扩**与累积无关**，单帧就长这样。
2. **在世界坐标系里确实有 13.2% 的点落在墙外（最大 0.94 m），原因是建图时用了带偏航误差的里程计位姿。**
   建图公式是 `p_world = (x, y) + R(θ_odom) · p_body`（`apps/sim/lidar.py:196-203`、`_to_world` 在 `:374-387`），而 `θ_odom` 相对真实朝向有误差；本会话已跑 33,641 帧（≈56 min @10 Hz），当前偏航误差 **+14.79°**（`/sim/god` 的 true 与 odom 之差；后来一次测得 15.38°），每次建图都把点绕当时机器人位置旋转了 `-ε(t)`，而地图 `decay_s=0` 永不过期，于是墙体被一层层"抹"出多个角度的副本。用 14.79° 做因果实验，复现出 **23.4% 越界、最大 0.94 m**，与实测的 0.94 m 完全一致。
   Hough 变换在累积地图上找出的墙线角度是 0.0°、−2.4°、−8.7°、−9.1°、−15.0° 等 21 条 ≥1.2 m 的线，而真实房间只有 5 面墙（4 面外墙 + 1 面隔断）——这正是"同一面墙被不同历史朝向各建了一次"的直接证据。

**推论（后续所有几何算法必须遵守）：**
- 插件收到的点云**不是**"当前视野"，把它当成单帧做"近处物体检测"会重复检测、且包含 56 分钟前站在别处看到的点。
- 地图是**刚性的**：用 `p_world = t + R(θ) p_body` 反投影（`θ`、`t` 与服务器 `points_body` 用的是同一个 odom 位姿）可以精确复原服务器存储的世界系地图，实测 body→world 与 `/sim/god` 的 world 点云包围盒逐位一致。所以插件应**先反投影到固定世界系，再在自己维护的语义地图里融合**，而不是在机体系里逐帧聚类。
- 地图系相对真实世界是**转过的**（本例约 15°），后续对真值算指标时必须先估计/消除这个旋转（或使用"新会话、低漂移地图"评估），否则所有物体中心/朝向误差都会被这个角度污染。这是本阶段发现的第二个关键坑。

### 0.2 关键实测数字

| 项目 | 实测值 | 来源 |
|---|---|---|
| `/lidar/points` 返回点数 | 41,355（`total` = 全部地图） | probe 01 |
| 同一时刻 `/sim/god` 世界点云 | 41,355（两套坐标可互逆） | probe 01 |
| 单帧扫描产生的体素 | **1,186–1,409**（与位姿有关） | probe 02 E1 |
| 累积/单帧比值 | ≈ 35× | probe 01/02 |
| 已有扫描帧数 | 33,641（≈56 min @10 Hz） | probe 01 |
| 体素边长 / 是否衰减 | 0.05 m / `decay_s=0`（永不衰减） | `/sim/params` |
| 单帧定位噪声（到真值表面） | **100% 在 0.05 m 内**，p90 0.04 m，max 0.0414 m | probe 08 |
| 现场累积地图保真度 | 63.6% 点在真值表面 0.10 m 内；p90 0.39 m；**5.9% 超过 0.50 m**；max 1.04 m | probe 03 |
| 世界系越界点比例 | 13.2% 在墙外包围盒之外，最大 0.94 m | probe 01 |
| 墙外点的因果复现 | 里程计偏航误差 14.79° → 23.4% 越界、最大 0.94 m | probe 02 E3 |
| 单帧射线数 | 360（1° 方位）× 8（仰角 −7°..52°）= **2,880 条/帧** | `/sim/params` + probe 10 |
| 距 4 m 处采样间距 | 水平 0.07 m、垂直 **0.588 m**（仿真 8 线近似） | probe 10 |
| 单帧覆盖物体数 | 7–8 / 11（每个物体 3–112 个点） | probe 10 |
| 160 帧巡游后覆盖 | 10 / 11 个有几何的物体，每个 72–804 点 | probe 09 |
| 现场地图已观测物体 | 8 / 10 个有几何的物体（冰箱、纸箱从未进入视野） | probe 03 |
| 房间尺寸 | 内表面 x±4.44、y±2.94，墙高 2.6 m，墙厚 0.12 m | `apps/sim/seed.py:36-48` |
| 被测物体数 | 种子 11 个；**只有 10 个有几何**（关门无几何，见 §9.4） | probe 04 |
| 端点延迟 / 负载 | 全量 `/lidar/points` 25 ms / 0.83 MB；`/status` 1 ms | probe 06 |
| 干净地图规划（A*） | 膨胀 0.40–0.48 m 时 5/5 目标可达；0.50 m 时 0/5 | probe 08 |

### 0.3 推荐技术路线

**体素地图反投影到固定系 → 去地面 → 提取并剔除墙线（必须） → 2D DBSCAN → `cv2.minAreaRect` 有向包围盒 → 按真实家具尺寸规则分类 → 语义地图多帧融合/去重 → 语义物体 + 墙体生成 0.10 m 占据栅格、按 0.45 m 膨胀、8 邻域 A\* → 闭环跟踪与重规划。**

选它的依据是实测的：不去墙时 DBSCAN 把 39,074 个点里的 28,696 个连成**一簇**（probe 04），因为累积漂移让墙和贴墙物体全部连通；去墙线后同一份数据能分出 17–21 簇、匹配到 7 个物体（probe 05）。OBB 用 `minAreaRect` 而不是 PCA：在有真值辅助的同一批点上，minAreaRect 的朝向误差 0.0–5.2°，PCA 是 2.3–42.3°（probe 04/05）。

### 0.4 最大风险

**地图是漂移过的累积地图，不是干净的单帧地图。** 现场这份 56 分钟的地图里 36.4% 的点离任何真实表面超过 0.10 m，13.2% 在房间外，还形成了"幻影墙"：在 0.405 m 膨胀下，本可通行的 5 个目标里有 2 个被堵死（probe 06），而同样的规划器在干净地图上 5/5 可达（probe 07）。所以第二阶段的指标必须区分"干净地图"和"现场脏地图"两种输入，并且算法必须按"地图可能脏"来设计（去墙、多帧确认、语义物体建图而非原始点建图）。

---

## 1. 数据来源、复现方式与证据索引

### 1.1 环境（已验证，直接使用）

- 项目根：`/home/student/go2-agent`（Windows 侧 `\\wsl.localhost\Ubuntu\home\student\go2-agent`）。
- Python：`/home/student/go2-agent/myenv/bin/python`（numpy/scipy/scikit-learn/cv2 均已装）。
- 运行中的服务（**本阶段只读，未重启、未停止**）：驱动 8800（`--sim`，无真机）、Agent 8000、前端 5173。
- 点云：`GET http://127.0.0.1:8800/lidar/points?limit=N[&z_min=][&z_max=]`，返回 `{ok,total,in_band,returned,frame,points}`；另有 `/lidar/status`、`/lidar/obstacles`、`/status`、`/sim/god`（仅仿真）、`/sim/world`、`/sim/params`。

### 1.2 探查脚本与输出（全部可重跑）

所有脚本都在 `plugins/lidar_nav/probe/`，只读或纯离线（不写服务、不改房间、不发运动命令）。输出在 `plugins/lidar_nav/probe/out/`。

| 脚本 | 干什么 | 输出 |
|---|---|---|
| `01_live_probe.py` | 在线测量端点语义、位姿、累积性、body/world 互逆、房间越界 | `out/01_live_probe.{txt,json}` |
| `02_offline_scan.py` | 离线（同一 `LidarSim` 代码）单帧点数、静止累积、偏航误差因果实验、8 位姿巡游覆盖 | `out/02_offline_scan.{txt,json}` |
| `03_live_map_vs_truth.py` | 现场地图 vs 仿真真值：保真度、每物体点数/尺寸/朝向、位姿来源 | `out/03_live_map_vs_truth.{txt,json}` |
| `04_clustering_feasibility.py` | DBSCAN 参数扫描、贴墙间隙、PCA vs minAreaRect | `out/04_clustering_feasibility.{txt,json}` |
| `05_wall_removal_then_clustering.py` | Hough 墙线检测/剔除 + 再聚类 + OBB | `out/05_wall_removal_then_clustering.{txt,json}` |
| `06_planning_feasibility.py` | 端点延迟、现场地图栅格/膨胀/A\* | `out/06_planning_feasibility.{txt,json}` |
| `07_planning_clean_map.py` | 干净地图上同样参数的 A\* | `out/07_planning_clean_map.{txt,json}` |
| `08_inflation_sweep_and_scan_noise.py` | 膨胀半径细扫描 + 单帧噪声地板 | `out/08_inflation_sweep_and_scan_noise.{txt,json}` |
| `09_clean_tour_object_coverage.py` | 160 帧干净巡游地图的逐物体覆盖 | `out/09_clean_tour_object_coverage.{txt,json}` |
| `10_single_scan_object_coverage.py` | 单帧逐物体覆盖 + 仿真角分辨率 | `out/10_single_scan_object_coverage.{txt,json}` |

> **关于数字的时效性**：在线脚本每次运行都会覆盖 `out/` 里的同名文件，而 8800 上的地图每秒都在增长（机器人静止时也会因丢包/量化边界缓慢加厚）。本文件引用的数字来自 2026-12-13 14:42–14:49 这一轮运行。为核对可复现性，probe 01 在 14:52 又跑了一次：点云 43,720 点、墙外 14.4%（首轮 13.2%）、机体 x 预测 (−5.137, 2.253) 对实测 (−5.140, 2.255)（差 3 mm，首轮 4 mm）——**机制与结论不变，绝对值会随会话状态变化**。离线脚本（02/07/08/09/10 的确定性部分）用固定 RNG seed，同参数重跑结果一致。

重跑方式（示例）：

```bash
cd /home/student/go2-agent
myenv/bin/python plugins/lidar_nav/probe/01_live_probe.py
myenv/bin/python plugins/lidar_nav/probe/02_offline_scan.py
# …… 09/10 同理；离线脚本不依赖服务，在线脚本要求 8800 在跑
```

### 1.3 读过的现有代码（避免重复造轮子）

- 雷达/点云：`go2_agent/lidar/{decoder,frame,obstacles,lidar}.py`、`go2_agent/lidar/README.md`。
- 仿真雷达与建图：`apps/sim/lidar.py`、`apps/sim/lidar_adapter.py`、`apps/sim/controller.py`、`apps/sim/params.py`、`apps/sim/world.py`、`apps/sim/seed.py`、`apps/sim/catalog.py`、`apps/sim/api.py`。
- 驱动路由：`apps/driver/robot_driver.py` 的 `/lidar/*`、`/status`。
- 标定/机身：`go2_agent/calibration.py`（`BODY_DIAGONAL_M=0.405`、`TURN_CLEARANCE_M=0.50`、`WALK_CLEARANCE_M=0.28`）。
- Agent 侧：`apps/agent/robot_tools.py`、`apps/agent/agent_graph.py`（工具体系）、`apps/agent/spatial.py`、`apps/agent/SPATIAL.md`。
- 文献：`plugins/references/lin_zhijian_2024.txt`（见 §10）。

### 1.4 一个必须知道的工程坑（本阶段踩到并绕过）

导入本项目模块会触发 `go2_agent.logging_setup.configure_logging()`，它**故意把 fd 1/2 指向 `/dev/null`**，之后 `print` 会消失。所以本阶段所有脚本把结论**写文件**，不依赖 stdout。命令行本身也走 `wsl -e bash -c '...'` 并把结果重定向到 `/tmp/*.log`，再读文件。

---

## 2. 点云数据的真实情况（实测）

### 2.1 端点语义：`/lidar/points` 不是一帧扫描，是整张累积地图

代码链路（全部为实测后核对）：

1. 仿真控制器以 10 Hz 调 `LidarSim.scan(true_pose, odom_pose, now)`（`apps/sim/controller.py:143-154`，`:151`）。**射线用真实位姿投射，点用相信的位姿写入地图**（`apps/sim/lidar.py:196-203`）。
2. 地图是去重的 5 cm 体素集合，`decay_s=0` 时**永不过期**（`apps/sim/params.py:48,51`；`apps/sim/lidar.py:206-231`）。
3. 适配层 `_last_body` 每次被访问都执行 `self.ctl.lidar.points_body(self.ctl.odom_pose())`（`apps/sim/lidar_adapter.py:43-50`）——**把整张世界系地图按当前 odom 位姿重投影到机体系**（`points_body`，`apps/sim/lidar.py:318-332`）。
4. `/lidar/points` 返回的就是 `_last_body`（`apps/driver/robot_driver.py:620-656`，`:631`），然后可选按 z 过滤、再**等步长抽样**（`:638-653`）。

实测一致：`/lidar/points` 的 `total` 是 41,355，同一时刻 `/sim/god` 的 `cloud_total` 也是 41,355，两边点集互逆。而单帧扫描只产生 1,186–1,409 个体素（probe 02 E1）。**比值约 35×**，说明端点在把"地图"当"帧"发。

> 由此得到一条使用约定：**`limit` 必须 ≥ `total`（建议 60,000）才能拿到全部点**；默认 `limit=400` 是等步长抽样，会系统性地丢失小物体（`arr[::step][:limit]`，`robot_driver.py:652-653`）。全量请求实测 25 ms / 0.83 MB（probe 06），本地可接受。

### 2.2 坐标系到底是什么

- **机体（body）系**：+x 前、+y 左、+z 上，原点在机身中心；`z_body = z_world − 0.30`，因为雷达装在离地 0.42 m（机身原点离地 0.30 m + 雷达再高 0.12 m；`apps/sim/world.py:36-40`，`apps/sim/lidar.py:85`）。实测 body z 范围 `[-0.30, 2.35]`：地板正好在 −0.30，墙顶 2.60 m → 2.30。
- **世界/odom 系**：仿真器固定系，x 东、y 北、z 上，地面 z=0（`apps/sim/world.py` 模块注释）。地图点永远存在这个系里，之后不再移动。
- **位姿来源**：`GET /status` → `telemetry.position`（x,y,z）与 `telemetry.rpy`（yaw）实测可用（probe 03）。仿真里 `odom_pose()` 返回**真实 x,y**，但 yaw 是"真实 yaw − 上电偏置 − 漂移"（`apps/sim/controller.py:134-139`）；当前实测真实 yaw 456.38°，odom yaw 441.59°，误差 **+14.79°**，漂移速率设计值 0.2°/min（`apps/sim/params.py:139`）。
- 真机上同一件事：`rt/utlidar/robot_pose` 的 `frame_id="odom"`，机体系必须自己做 `p_body = R(yaw)^T (p_odom − t)`（`go2_agent/lidar/frame.py:81-101`），只用 yaw 不用完整四元数（`:104-126` 的说明）。

### 2.3 点数、密度

| 量 | 实测 |
|---|---|
| 地图总点数（现场） | 41,355 → 之后继续缓慢增长到 42,000+（会话仍在跑） |
| 单帧点数 | spawn 位姿 1,409；现场真位姿 1,186 |
| 单帧射线上限 | 2,880 条/帧（360 方位 × 8 仰角） |
| 仿真角分辨率 | 方位 1°；仰角 8 条，步长 8.43°（−7, 1.43, 9.86, 18.29, 26.71, 35.14, 43.57, 52） |
| 4 m 处采样间距 | 水平 0.07 m；**垂直 0.588 m** |
| 体素边长 | 0.05 m（世界坐标恒为 0.05 的整数倍；实测全图唯一 z 值 54 层） |
| 障碍高度带内点数（body −0.02..0.60） | 8,587（20.8%） |
| body z > 0.60 的点（主要是墙） | 29,968（72.5%） |
| body z < −0.28（地板层） | 509（1.2%） |
| 2D 距离 | min 0.106、p1 0.653、median 3.749、p99 5.722、max **5.912 m** |
| 6 m 外点 | 0 |

**密度结论**：仿真单帧在 4 m 处的垂直点距接近 0.6 m，一个 0.9 m 高的椅子在一个视角下只拿到几行点；单帧逐物体点数是 3（chair-1）/6（chair-2）/19（sofa）/61（table）/26（person）——**单帧远远不够拟合包围盒**。包围盒只能靠多帧/多视角在地图里累积（现场地图里被观测到的物体有 91–902 个关联点）。这也是"先反投影融进自己的地图再感知"而不是"逐帧感知"的直接依据。

### 2.4 噪声

分两层，数值完全不同：

1. **传感器/体素化噪声很小。** 单帧点云到真值表面的距离：p50 = 0、p90 = 0.04 m、max = 0.0414 m，**100% 落在 0.05 m 内**（probe 08）。范围噪声 σ=0.015 m（`params.py:57`）小于半个体素，坐标误差全部来自 5 cm 量化。
2. **累积地图的"噪声"很大，但那不是传感器噪声，是位姿误差造成的拖影。** 现场地图（去掉地板后 40,769 点）到最近真值表面：p50 0.09 m，63.6% 在 0.10 m 内，79.9% 在 0.20 m 内，**94.1% 在 0.50 m 内，5.9% 超过 0.50 m**，最大 1.04 m（probe 03）。
3. **静止时地图仍会缓慢变厚。** 同一位置连续 120 帧：体素 1,409 → 2,221（+57.6%，probe 02 E2）。原因是每帧 6% 丢包 + 1.5 cm 距离噪声使量化边界随机翻转，`IDLE_KEEP=2%`（`apps/sim/lidar.py:31`）仍会让边缘体素逐层长出来。现场 4 秒内点数从 41,355 增到 41,373（+18）。

### 2.5 每帧是否累积：是

- 地图从驱动启动起一直累积（本会话 33,641 帧）；`decay_s=0` 表示不衰减（`/sim/params` 实测与 `params.py:51` 默认一致）。
- 机器人移动后，旧点位仍然留在世界里：本会话已移动 **2.413 m**、转过 **456.4°**、碰撞 4 次（`/sim/god` 的 `stats`，probe 01）。
- 所以插件拿到的点云同时包含"当前可见区域"和"历史上站在别处看到的东西"，并且全部按**当前**位姿重新表达。不能假设"离机器人近的点就是现在看到的"。

### 2.6 物体覆盖：够不够拟合包围盒

| 输入 | 相物体数 | 每个物体点数 | 结论 |
|---|---|---|---|
| 单帧（spawn / 现场真位姿） | 7/11、8/11 | 0–112 | **不够**，只够做"那里有东西" |
| 现场累积地图（8 个被看到） | 8/10（有几何的） | 91–902 | 点数够，但被漂移污染 |
| 干净巡游 160 帧 /16 位姿 | **10/10**（有几何的） | 72–804；z 层 5–35 | **够**，是阶段 2 的目标输入 |

干净巡游逐物体（probe 09）：sofa 654 点/z 0.80 m/14 层（真值 0.82/16）、table 804/0.80/17（真值 0.76/15）、chair-1 190/0.90/18、chair-2 255/0.90/19、cabinet 684/1.85/35（真值 1.84/37）、fridge 527/1.85/29、box 72/0.25/5、plant 272/1.30/19、trash 131/0.55/10、person 558/1.75/35（真值 1.72/34）。

现场地图：fridge 与 box 的点数是 **0**——机器人整个会话始终在西侧，东侧从未进入视野。这不是感知算法问题，是**探索覆盖**问题；插件的语义地图应把"已观测"和"未观测"分开，不能把没看见当成没有。

### 2.7 高度分布与地板

- 地板在世界系是**精确的 z=0 平面**（体素中心 z=0，对应 body z=−0.30）；实测 body z<−0.28 只有 509 个点。
- 墙（z 0..2.6）占了地图的大部分：body z>0.60 的点占 72.5%。
- 物体底面也在 z=0，所以**不能用"z 低就是地板"来区分物体底座**；只用 `z_world ≥ 0.05` 去掉地板那一层即可，物体底座点丢掉无妨（每个物体上面都有点）。

---

## 3. 坐标系疑点的结论与证据（本条决定后续全部几何是否正确）

### 3.1 结论（三句话）

1. `frame="body"` 的声明**正确**：返回的点确实以机器人为原点；但它不是一帧扫描，而是**整张累积地图按当前相信位姿重投影**（`apps/sim/lidar_adapter.py:43-50` → `apps/sim/lidar.py:318-332`）。
2. 机体系范围"超出房间"是**位姿 + 旋转的几何必然**，不是坐标变换错误，也不是雷达量程：用当前位姿解析预测的机体包围盒 x 与实测差 4 mm；单帧干净扫描在同一真位姿下就复现同样的 y 范围。
3. 世界系里确实有 13.2% 的点在墙外，机制是**建图时的里程计偏航误差被永久烙进地图**（`decay_s=0`），与本会话 56 分钟、当前 14.79° 的偏航误差及"墙线角度 0°..−15° 的多重副本"一致。

### 3.2 证据 A：机体包围盒 = 旋转后的房间，与累积无关

- 房间内表面矩形 x∈[−4.44, 4.44]、y∈[−2.94, 2.94]；矩形外接于 9 m×6 m 的墙线。
- 用实测位姿 `t=(−0.704, 1.596)`、`θ_odom=441.59°` 把房间内矩形的四个角点变换到机体系，解析包围盒为：
  - predicted body x = **(−5.034, 2.082)**，y = (−5.752, 3.892)
- 实测 `/lidar/points` 机体包围盒：
  - observed body x = **(−5.038, 2.086)**，y = (−5.327, 4.240)
- x 方向**差 4 mm**；y 方向跨度 9.57 m 对预测 9.64 m，整体平移约 0.4 m——平移量来自证据 B 里的世界系越界点（拖影把包围盒往一侧拉）。
- 交叉验证：**单帧**全新干净扫描、同一真位姿，机体 y 范围 = (−5.267, 4.228)，与实测累积地图的 (−5.327, 4.240) 只差 6 cm。也就是说即使不累积，机体 y 范围也已经在 −5.3..4.2 这个量级。
- 直觉解释：房间长 9 m；以 96° 朝向看它，机体 y 轴几乎沿着房间的长边，于是机体 y 方向的跨度约等于房间长边 9 m，而不是房间宽度 6 m。**"超出 x∈[−4.5,4.5]、y∈[−3,3]"是把世界系的房间边界误用到了机体系上。**

### 3.3 证据 B：世界系越界点来自建图时的偏航误差

- 用与服务器完全相同的逆变换（`p_world = t + R(θ) p_body`，`z_world = z_body + 0.30`）反投影后，`/lidar/points` 与 `/sim/god` 的 world 点云包围盒逐位一致（两者都 x[−5.50, 4.65]、y[−3.40, 3.85]、z[0, 2.65]），证明变换本身无错。
- 世界系真实房间外包围盒是 x[−4.56, 4.56]、y[−3.06, 3.06]。地图 **13.21% 的点（5,463/41,355）在它之外，最大 0.94 m**；最远标本如 (−5.50, −1.85, 0.55)、(−5.45, −1.70, 2.30)，正是西墙被"推"出去的样子。
- 机制（代码级）：每次 scan 用 `odom_pose` 写点（`apps/sim/lidar.py:196-203`），而 `odom_pose()` 的 yaw = 真 yaw − 偏置 − 漂移（`apps/sim/controller.py:134-139`）。于是写进地图的点 = 真实点绕**当时**机器人位置旋转 `−(真−odom)`。距离 d 处的点位移约 `d·sin(ε)`；6 m 处 14.79° 对应 1.53 m。地图永不衰减，这些错误副本永久保留。
- **因果实验**（probe 02 E3，同一房间、同一真位姿、只改写入用 odom 的偏航误差）：

| 注入偏航误差 ε | 墙外点比例 | 最大越界 | 6 m 处几何预测位移 |
|---|---|---|---|
| 0.0° | 0.0% | （无越界） | 0 |
| 0.5° | 0.0% | （无越界） | 0.052 m |
| 2.0° | 0.5% | 0.04 m | 0.209 m |
| 5.0° | 8.1% | 0.29 m | 0.523 m |
| 10.0° | 18.6% | 0.64 m | 1.042 m |
| **14.79°** | **23.4%** | **0.94 m** | 1.532 m |

  实测现场地图是 13.2% / 最大 0.94 m。**最大越界 0.94 m 与 14.79° 的注入结果完全一致**；比例低于 23.4%，因为本会话的偏航误差是逐渐长起来的（部分点是在误差更小时写入的），且机器人位置也在变。量级与趋势完全对上。

- **Hough 直接证据**（probe 05）：在 z∈[0.8, 2.4] 的高点带上做 HoughLinesP（0.05 m 栅格，threshold=40，minLineLength=1.2 m，maxLineGap=0.12 m），44 段合并成 21 条 ≥1.2 m 的线，角度包括 0.0°、−2.4°、−8.7°、−9.1°、−15.0°、88/90/85.8° 等；真实房间只有 5 面墙。**同一面墙以多个历史朝向各留下一份副本**——这就是"抹墙"的直接影像。

### 3.4 证据 C：排除的其他解释

| 假设 | 实测是否成立 | 依据 |
|---|---|---|
| 雷达量程截断/远点噪声 | **否** | `max_range_m=20`；现场点到机器人 2D 距离最大 5.912 m，6 m 外 0 个点；越界点都在 0.2–1 m 量级，且都在墙附近 |
| 坐标变换写错（方向/符号） | **否** | body→world 与 `/sim/god` world 点云逐位一致；预测/实测机体 x 包围盒差 4 mm；固定 z 偏移 0.30 与代码常量一致 |
| 单帧旋转畸变 | **否** | 仿真单帧是同一时刻的理想射线，没有运动畸变；干净单帧同样出现机体 y 范围 −5.3..4.2 |
| 只是"房间外有噪声点" | **否** | 越界点最多 0.94 m 且与墙面同高度分布；注入偏航误差能定量复现 |
| 地图没有去重/重复计数 | **部分**：去重了，但**同一点在不同时间以不同误差写入后不会再合并成一条**，形成多层壳 |

### 3.5 对后续设计的硬约束

1. 所有感知/建图必须在**固定帧**（服务器 odom 世界系）里做：先用当次 `/status` 位姿反投影 `p_world = t + R(yaw) p_body`、`z+0.30`，再融合。**不要**在机体系里跨帧聚类。
2. 地图系相对真实世界有一个缓慢增长的旋转误差（本现场 ≈15°）。对仿真真值算指标时，要么用新会话/短会话的低误差地图（规划/评估夹具里用离线 `LidarSim` 生成，帧对齐），要么先从墙线拟合出地图→真值的刚性变换再比较。**不能直接把地图坐标和 `SimObject.x/y` 相减当误差**——那会把 15° 旋转误记成定位误差。
3. 导航必须使用与地图同一帧的位姿（`/status` 的 odom 位姿），这样"在地图里规划、按 odom 执行"自洽；不要在插件里另起一套真值/世界系。
4. 地图可能含幻影墙（拖影副本），感知与规划都要有"去墙 + 多帧确认 + 未知不等于自由"的机制（见 §4.3、§6.1）。
5. 每个点的年龄未知（端点不提供逐点时间戳），因此无法按点老化；只能对"插件自己跟踪到的语义物体"维护 `first_seen/last_seen/seen_count`。

---

## 4. 算法选型与参数（含依据）

### 4.1 输入与反投影

- 采样：`GET /lidar/points?limit=60000` 拿全量；`/status` 拿位姿。两者实测 25 ms / 1 ms（probe 06）。建议感知循环 2–5 Hz，按需触发，不做 10 Hz 全量聚类（单次 DBSCAN + Hough 在本机是亚秒级，未做严格基准，见 §9.3）。
- 反投影：`geometry.body_to_world(points, pose)`，与 `LidarSim.points_body` 严格互逆；`FLOOR_Z_IN_BODY=0.30`。
- 去重：世界系 5 cm 体素 key 去重（输入本来就是这个分辨率；客户端去重用于跨周期融合）。
- **不做进一步体素降采样**：输入已经是 5 cm 体素；再降到 10 cm 会丢失 4 cm 椅腿（`catalog.py:57-62` 专门用 4 cm 腿模拟"腿会消失"），反而降低可分辨性。若需提速，用 2D 投影（xy）而不是 3D 降采样。

### 4.2 预处理

1. 去地板：保留 `z_world ≥ 0.05`（地板精确在 z=0，实测 509 点；0.05 层保留墙体/物体底部）。
2. 去顶部：保留 `z_world ≤ 2.45`（墙高 2.6，超过 2.45 的点是墙顶量化或噪声）。
3. 2D 化：后续聚类/包围盒都在 xy 上做，高度单独用 z 的 p2–p98 估计；物体都是竖直棱柱（仿真 2.5D 世界，`apps/sim/__init__.py` 的说明）。

### 4.3 墙面处理（**必须做，不能省**）

实测：不做墙面处理，直接在 39,074 个点上跑 DBSCAN，**28,696 个点连成一簇**；各种 eps/min_samples 组合下最多只匹配到 6 个物体、且最大簇始终是 2.8 万点（probe 04）。原因是漂移拖影让墙与所有贴墙物体连通。贴墙间隙（按真值算，probe 04）：

| 物体 | 到最近墙面的间隙 |
|---|---|
| fridge | **−0.010 m（与墙相交）** |
| plant | 0.040 m |
| cabinet | 0.105 m |
| sofa | 0.215 m |
| person | 0.460 m |
| 其余 | 0.71–1.81 m |

方案（probe 05 已实测跑通）：在高点带 `z_world ∈ [0.8, 2.4]` 上把点栅格化成 0.05 m 二值图，用 `cv2.HoughLinesP` 找长直线并合并共线/邻近段（角度差 <5°、端点垂距 <0.10 m），得到墙线；把 `z_world ∈ [0.05, 2.45]` 中**距任一线 < 0.12 m** 的点判为墙/结构并删除。实测在现场地图上：

- 44 段原始线 → 21 条合并后 ≥1.2 m 的线（含 5 面真墙 + 拖影副本）；
- 删除 31,474 / 39,200 点（80.3%），保留 7,726 点；
- 逐物体剩余：cabinet 747→328、plant 384→126，其余贴墙不近的物体点一个不掉（sofa 655、table 1042、chair-1 367、chair-2 169、trash 211、person 1031、fridge 5、box 0）；
- 之后 DBSCAN 在 eps 0.08–0.15 下得到 17–21 个 ≥20 点的簇，匹配到 7 个物体（现场脏地图的上限）。

**风险**：fridge/plant/cabinet 贴墙，去墙会吃掉它们一部分点（fridge 只剩 5 点，实际上会被漏检）。阶段 2 必须对"贴墙物体"做专项测试，并在去墙时尝试"保留与墙线垂直方向的凸起"或"墙线只删到 0.08 m"等变体（作为参数敏感性实验）。

### 4.4 聚类：2D DBSCAN，eps=0.12 m，min_samples=5

依据：

- 体素 0.05 m，平面最近邻间距实测 p10=p50=p90=0.05 m（probe 03），即相邻格点距离 0.05；**eps 必须 > 0.05√2 ≈ 0.071** 才能把对角相邻的体素连起来。取 0.12 留出 1 个体素的容错（去墙/噪声后物体边缘参差）。
- 取 0.10 与 0.12 的簇数几乎相同；0.15 开始把相邻物体并簇（probe 05）。
- `min_samples=5`：滤掉拖影/单线噪声；单帧 3 个点的椅子腿噪声不会成簇。
- 选 DBSCAN 而不是 K-means：**簇数未知**，且必须能标出噪声（拖影）。文献里"按雷达参数动态设 K-means 簇数 c=h/(s_l·tan15°)"（§10）依赖已知基线高度与障碍间距先验，我们的场景没有这个先验，且现场有大量非物体点，K-means 会把噪声强行分簇。

> 注：probe 05 在现场脏地图上去墙后 BBOX 仍不干净——trash 的簇混进 1,347 个点、cabinet 中心误差 0.72 m、table 长度误差 +0.69 m。这是**脏地图**的限制；干净地图（probe 07/09）上没有同样的簇污染。阶段 2 必须在干净地图上重算指标，并用现场地图做"降级"对照。

### 4.5 有向包围盒：`cv2.minAreaRect`，不用 PCA

在同一批"真值关联"点上对比两种方法（probe 04，eps=0.12/min_samples=5 的设定）：

| 物体 | 点数 | PCA 朝向误差 | PCA L/W 误差 | minAreaRect 朝向误差 | minAreaRect L/W 误差 |
|---|---|---|---|---|---|
| sofa | 1144 | −6.3° | +0.33/+0.13 | 0.0° | +0.35/+0.35 |
| table | 1149 | −2.3° | +0.14/+0.05 | −0.7° | +0.30/+0.22 |
| chair-1 | 430 | **42.3°** | +0.21/+0.15 | 0.1° | +0.34/+0.19 |
| chair-2 | 288 | 14.6° | +0.26/+0.17 | −0.0° | +0.34/+0.19 |
| cabinet | 993 | −26.5° | +0.32/+0.25 | −5.2° | +0.45/+0.27 |
| plant | 878 | 35.9° | +0.50/+0.20 | 0.0° | +0.40/+0.39 |
| trash | 327 | 32.4° | +0.29/+0.27 | 0.0° | +0.35/+0.38 |
| person | 1072 | 12.8° | +0.28/−0.31 | 0.1° | +0.46/−0.21 |

PCA 在近似方形/部分可见的物体上朝向不可靠（椅子 42°），`minAreaRect` 全部 ≤5.2°。注意 L/W 普遍**偏大** 0.2–0.45 m：因为关联点集把拖影和邻近结构也包进来了（关联容差 ±0.20 m + 地图拖影）。所以阶段 2 的尺寸误差要在"干净地图 + 真聚类"上重测，这里只能得出"方法选择"结论：**minAreaRect 为主，PCA 只作为兜底（点数少时）或初值**。

具体拟合规则：
- 输入：簇在 xy 上的点。
- 先 `cv2.convexHull` 再 `cv2.minAreaRect`，降低拖影点对矩形的拉扯；尺寸取投影坐标的 p5–p95 而不是 min/max（去离群拖影）。
- 朝向：矩形长轴方向，**按 90° 取模**归一化（椅/桌/箱接近方形，朝向本身存在 180°/90° 歧义）。对外报告 `yaw_deg` 时附 `yaw_ambiguity_deg=90`。
- 高度：`z0 = p2(z) − 0.025`，`z1 = p98(z) + 0.025`（补半个体素量化）；`H = z1−z0`；另报 `z_layers = 观测到的 5 cm 层数 / 真值高度/0.05`，作为高度置信度。
- 立方体/箱体在地图里可能是"上表面 + 两个侧面"，minAreaRect 会把上表面当足迹——这是可接受的（上表面 = 足迹）。

### 4.6 分类规则（cube / chair / table / other + 子类）

用 `apps/sim/catalog.py` 的真实尺寸（`catalog.summary()` 的 width/depth/height）作为原型。默认房间里 10 个有几何物体的真值（probe 04 实测）：

| kind | 足迹 L×W (m) | 高 (m) |
|---|---|---|
| box | 0.42×0.43 | 0.35 |
| chair | 0.46×0.46 | 0.90 |
| table | 1.21×0.81 | 0.76 |
| sofa | 1.90×0.85 | 0.82 |
| cabinet | 0.92×0.47 | 1.84 |
| fridge | 0.70×0.75 | 1.85 |
| plant | 0.60×0.56 | 1.30 |
| trash | 0.35×0.32 | 0.56 |
| person | 0.24×0.56 | 1.72 |
| door（无几何） | — | — |

规则（`L ≥ W` 为足迹长短边，`H` 为高度）：

1. **cube（纸箱）**：`L ≤ 0.55` 且 `W ≤ 0.55` 且 `H ≤ 0.60`。
2. **chair（椅子）**：`L ≤ 0.65` 且 `W ≤ 0.65` 且 `0.65 ≤ H ≤ 1.05`。
3. **table（桌子）**：`L ≥ 0.95` 且 `W ≥ 0.55` 且 `0.60 ≤ H ≤ 0.90`。
4. **other**：其余；再用 `H` 与足迹给子标签：
   - `H ≥ 1.4`：`person`（W 0.2–0.7 且 L/W 细长）或 `tall_furniture`（cabinet/fridge，足迹较大）；
   - `L ≥ 1.5 且 H ≤ 1.0`：`sofa`/`bed`（长条低矮）；
   - `H ≤ 0.6`：`low_item`（trash/step）；
   - 其余：`unknown_furniture`。
   任务只要求 cube/chair/table/other，所以 **other 是兜底且必须带子标签与置信度**，不要为了凑四类硬分。

置信度（0–1，全部可解释）：
`conf = 0.45·s_proto + 0.20·s_points + 0.20·s_height + 0.15·s_views`
- `s_proto`：尺寸到最近原型的归一化距离的指数衰减（L/W/H 各自按原型尺寸归一）；
- `s_points = min(1, n_points/50)`；
- `s_height`：观测 z 层数 / 期望层数（`H/0.05`），上限 1；
- `s_views = min(1, seen_count/3)`，鼓励多帧确认。
输出里同时给 `reasons: list[str]`（例如"L/W 符合 box 原型；高度 0.25 m 偏低；仅 1 次观测"），agent 能看到不确定性来源。

> 诚实的限制：默认房间每类只有 1 个实例，混淆矩阵只能当"逐物体核对"，统计意义有限（见 §8.3、§9.3）。

### 4.7 参数总表（值 + 依据）

| 参数 | 取值 | 依据 |
|---|---|---|
| 点云采样 limit | 60,000（≥ total） | 全量 41k，25 ms/0.83 MB（probe 06）；默认 400 是抽样 |
| 坐标变换 | `p_w = t + R(yaw)p_b`，`z_w += 0.30` | 与 `points_body`/`_to_world` 严格互逆（probe 01） |
| 位姿来源 | `GET /status` → `telemetry.position[:2]`、`rpy[2]` | 实测存在且 1 ms（probe 03/06） |
| 地板过滤 | `z_world ≥ 0.05` | 地板精确 z=0；单帧 100% 在真值 5 cm 内（probe 08） |
| 顶部过滤 | `z_world ≤ 2.45` | 墙高 2.6 m（`seed.py:36`） |
| 墙检测带 | `z_world ∈ [0.8, 2.4]` | 只有高结构是长直线；家具最高 1.85 m |
| Hough | res 0.05 m，threshold 40，minLineLength 1.2 m，maxLineGap 0.12 m | probe 05 实测出 21 条线，覆盖 5 面墙+拖影 |
| 线段合并 | 角度差 <5°，端点垂距 <0.10 m | probe 05 |
| 去墙阈值 | 距线 < 0.12 m | probe 05：删 80.3%，cabinet/plant 仍有 328/126 点 |
| 聚类 | 2D DBSCAN，eps=0.12 m，min_samples=5 | 体素间距 0.05；eps 需 >0.071（probe 03/05） |
| OBB | `convexHull + minAreaRect`；尺寸 p5–p95；z p2–p98 | PCA 朝向差最高 42°（probe 04） |
| 分类 | §4.6 规则 + 置信度 | `catalog.summary()` 真实尺寸 |
| 语义地图关联门限 | 中心 ≤ max(0.30, 0.5·L)，朝向 mod 90 ≤15°，尺寸比 0.7–1.4 | 待阶段 3 敏感性实验；当前为设计值 |
| 栅格分辨率 | 0.10 m | 0.05/0.10 成功率/路径几乎相同（probe 07），0.10 省 4× 内存 |
| 规划膨胀 | 0.45 m 默认；0.28 m 窄道；0.50 m 仅用于原地转向检查 | 见 §6.2 |
| A\* | 8 邻域，代价 1/√2，禁切角 | probe 06/07 实现并跑通 |

---

## 5. 语义地图：数据结构、融合与去重

### 5.1 内存对象

```python
@dataclass
class SemanticObject:
    id: str                     # 稳定 id，如 "obj-0007"
    kind: str                   # "cube" | "chair" | "table" | "other"
    subkind: str                # "box"/"trash"/"person"/... 仅 other 时有用
    center: tuple[float,float,float]   # 世界系 (x, y, z_center)
    size: tuple[float,float,float]     # (L, W, H)，L≥W
    yaw_rad: float              # 世界系朝向，按 90° 取模有效
    confidence: float           # 0..1
    seen_count: int
    first_seen: float           # time.time()
    last_seen: float
    n_points: int               # 最近一次关联的点数
    status: str                 # "confirmed" | "candidate" | "stale"
    last_pose: tuple[float,float,float]  # 观测时的 odom 位姿 (x,y,yaw)
    hits: int = 0               # 连续匹配次数，用于 candidate→confirmed
    reasons: list[str] = field(default_factory=list)
```

```python
@dataclass
class SemanticMap:
    frame: str = "odom"
    objects: dict[str, SemanticObject]
    walls: list[WallLine]       # 供规划用；不是"物体"
    created_at: float
    updated_at: float
    _grid: dict[tuple[int,int], set[str]]   # 0.50 m 空间哈希，供关联查询
```

### 5.2 关联与融合（去重）

每个感知周期 `detections: list[Detection]`（世界系 OBB + 类别 + 置信度）与已有物体关联：

1. **候选筛选**：用 0.50 m 空间哈希查邻近已有物体；过滤 `status=="stale"` 的物体（只允许低频匹配复活）。
2. **几何门限**：
   - 中心距离 ≤ `max(0.30, 0.5·max(L_old, L_new))`；
   - 朝向差（mod 90°）≤ 15°；
   - 尺寸比在 0.7–1.4；
   - 高度差 ≤ `max(0.15, 0.25·H)`；
   - 类别相同，或至少一方是 `other`。
3. **一对一匹配**：按综合门限距离（中心距/门限 + 朝向差/15° + 尺寸比偏差）贪心匹配；一个检测最多配一个物体，一个物体最多配一个检测。
4. **融合更新**（指数滑动平均，α 随 `seen_count` 衰减）：
   - `center ← (1−α)·center + α·obs`，`α = max(0.15, 0.5/seen_count)`；
   - 尺寸同理，但 `H` 取"观测最大 z1 − 最小 z0"与 EMA 的较大者（高度只会因多视角变全，不应被单次遮挡拉低）；
   - 朝向用 mod-90 圆平均（`yaw ← yaw + α·wrap90(obs−yaw)`）；
   - `seen_count += 1`，`last_seen = now`，`n_points = obs.n_points`；
   - `confidence ← 0.7·confidence + 0.3·obs.confidence`，并随 `seen_count` 提升上限：`min(0.98, conf + 0.05)`。
5. **新物体**：未能匹配的检测先建 `status="candidate"` 的条目；**连续 2 个周期**（或累计 `hits≥2`）匹配后才升为 `confirmed` 并进入规划栅格。这能压掉拖影/瞬时噪声造成的幽灵物体。
6. **同一周期内的重复**：同一物体被分成两簇（split）时，若两检测中心距 < 0.4 m 且类别/尺寸一致，先合并再关联。
7. **物体移动/消失**：
   - 已知物体连续 `T_miss=120 s` 没被观测到 → `status="stale"`（不立刻删；地图里仍有历史位置，供 agent 查询"上次看到在哪"）；
   - `stale` 超过 `T_forget=600 s` 可选删除（配置项，默认保留并只降置信度）；
   - 若在旧位置 0.5 m 外出现同类新观测、且旧位置持续未被观测 → 视为"移动过"，新建物体并给旧物体 `moved_to` 标记，置信度减半。
8. **全局去重**：规划前对 `confirmed` 物体再做一次两两检查（中心距 < 0.25 m 且类别相同 → 合并），防御历史遗留重复。

### 5.3 落盘（可选，JSON）

- 路径：`plugins/lidar_nav/state/semantic_map.json`（可用配置覆盖；只在本插件目录内，不碰仓库其他文件）。
- 原子写：写 `*.tmp` 再 `os.replace`；`encoding="utf-8"`。
- Schema：

```json
{
  "schema": 1,
  "frame": "odom",
  "units": "metres, radians",
  "created_at": 1765613000.0,
  "updated_at": 1765613600.0,
  "objects": [
    {
      "id": "obj-0001", "kind": "table", "subkind": null,
      "center": [-1.42, 1.01, 0.38], "size": [1.21, 0.81, 0.76],
      "yaw_rad": 0.2, "confidence": 0.86, "seen_count": 7,
      "first_seen": 1765613000.0, "last_seen": 1765613590.0,
      "n_points": 902, "status": "confirmed",
      "last_pose": [-0.70, 1.60, 7.70]
    }
  ],
  "walls": [
    {"a": [-4.50, 2.95], "b": [4.50, 2.85], "angle_deg": 0.0, "length_m": 9.0}
  ]
}
```

- 加载：容错（缺字段用默认值、未知字段忽略、类名不认识归 `other`）；加载后重建空间哈希。
- 落盘时机：每 N 个周期（默认 20）或退出时；不阻塞感知循环（可后台线程，阶段 3 决定）。

### 5.4 查询接口（给 agent/适配层）

- `query(kind=None, near=(x,y), radius=5.0) -> list[SemanticObject]`：按类别/距离过滤。
- `nearest(kind=None, max_distance=8.0) -> SemanticObject | None`：最近物体。
- `describe_region(center, radius) -> str`：一句话中文摘要，例如
  `"前方 2.3 m 有一张桌子（1.2×0.8×0.76 m，朝向 11°），左侧 1.8 m 有椅子；冰箱未观测过"`。
- `summary()`：计数、每类数量、未观测类别（诚实区分"没看到"与"没有"）。
- 所有查询带 `last_seen_age_s`；超过 `T_stale` 的物体在摘要里标注"可能已移动/最后一次看到在 X 秒前"。

---

## 6. 路径规划与闭环重规划

### 6.1 占据栅格

- **来源**：`confirmed` 语义物体的 OBB 足迹 + 墙线（墙线两侧按 0.05 m 填充）+ 可选"原始点带内、连续 2 周期都占据的体素"（补漏检）。**不直接用原始点建栅格**：现场脏地图的幻影会把可通行区域堵死（probe 06 实测 0.405 m 膨胀下 2/5 目标不可达，而干净地图 5/5；probe 07/08）。
- **分辨率**：0.10 m。依据：0.05 与 0.10 在干净地图上 5/5 可达、路径长度差 ≤0.07 m（probe 07）；0.10 m 的栅格是 0.05 的 1/4 内存，A\* 扩展数也约 1/4。0.20 m 时路径变粗、目标吸附 0.07 m（可接受但无必要）。
- **范围**：地图点包围盒外扩 1.0 m；未知单元默认**不可通行**（`unknown ≠ free`，与 `go2_agent/lidar/obstacles.py:27-29` 的安全语义一致）。若希望更激进，提供 `allow_unknown=True` 配置，但默认关闭。
- **物体膨胀**：每个 OBB 先按 `inflation` 做 Minkowski 膨胀（等价于对占用图做距离变换后按半径屏蔽）。物体本身 + 膨胀由 §6.2 的半径决定。

### 6.2 膨胀半径（有实测依据的取舍）

`go2_agent/calibration.py`：`BODY_DIAGONAL_M = hypot(0.73/2, 0.35/2) = 0.405`（`:74-85`），`TURN_CLEARANCE_M = 0.50`（机身半对角线 + 0.10，`:87-89`），`WALK_CLEARANCE_M = 0.28`（半宽 + 0.10，`:91-93`）。任务书要求"膨胀半径用 BODY_DIAGONAL_M + 余量"。实测：

| 膨胀半径 | 干净地图（probe 07/08） | 现场脏地图（probe 06） |
|---|---|---|
| 0.28 m | 5/5 目标 | 5/5 目标 |
| 0.405 m | **5/5** | **3/5**（2 个东侧目标被拖影堵死） |
| 0.40–0.48 m | **5/5**（0.50 m 除外） | — |
| 0.50 m | **0/5**（res 0.05；res 0.10 时 4/5） | 3/5 |

0.50 m 失败的原因不是房间窄，而是**机器人当前站的位置离桌子腿只有 0.22 m**（仿真允许），起点的膨胀区被完全覆盖 → 无可用起点。这是"过度保守导致自己把自己锁死"的真实失败案例。

**设计取舍**：
- **规划膨胀默认 0.45 m**（= 0.405 半对角线 + 0.045 余量），在干净地图上 5/5 可达；
- **原地转向/狭窄段执行检查用 0.50 m**（沿用驱动的 `TURN_CLEARANCE_M`，只检查不规划）；
- **窄道模式**：当全局规划失败且目标是必经窄道时，允许降到 `WALK_CLEARANCE_M=0.28` 重新规划，但执行时必须逐段用 `/lidar/obstacles` 的净空复核（未知当阻塞处理）。
- 这三种半径的最终选择待阶段 4 用更多起终点对（≥20 组）复核；当前只有 5 组，样本小，属"设计默认值"。

### 6.3 搜索与路径后处理

- **A\***：8 邻域，直角代价 1、对角 √2（× 栅格边长）；启发式用 octile 距离；**禁止切角**（对角移动要求两个正交邻格都可通过）。
- 后处理：栅格路径 → 视线简化（用栅格上的 Bresenham + 净空复核把能直连的点连起来）→ 按 0.40 m 重采样给控制器。
- 实测路径长度/直线距离比（干净地图，probe 07）：1.03、1.06/1.10、1.20/1.23、1.10/1.11、1.28/1.36（5 组目标，res 0.05/0.10），绕行主要来自隔断墙（x=1.8，y∈[−3,0.8]）和桌/沙发。
- 单次规划耗时未做严格基准（栅格 110×76，A\* 在 Python 里是毫秒级；阶段 4 补测）。

### 6.4 闭环跟踪与重规划触发条件（阶段 5 设计）

执行循环（`Navigator.follow(path)`）：每 0.2–0.5 s 读 `/status` 位姿 + `/lidar/obstacles`，按段执行 `walk_forward / turn`。

重规划触发（任一满足）：

1. **横向/朝向偏差**：到当前段直线的横向偏差 > 0.30 m，或朝向偏差 > 15°。
2. **前方受阻**：`/lidar/obstacles` 的 `path.clearance_m`（±25°）< 0.35 m 或 `blocked=true`（未知也触发减速/停止，不当自由）。
3. **地图更新**：新确认物体（`seen_count` 达标）的 OBB 与当前路径走廊（路径按 0.45 m 膨胀）相交；或目标物体 `last_seen` 更新且中心移动 > 0.30 m。
4. **无进展/受困**：连续 2 s 实际位移 < 命令距离的 40%，或 3 s 内位置变化 < 0.05 m；或驱动返回 `sim_dropped=true`/动作失败。
5. **目标变化**：用户/agent 新目标、目标物体失效（`stale`）。
6. **周期兜底**：动态环境每 2 s 主动重规划一次（可配置）。

约束：同一原因 5 s 内最多重规划 1 次；连续 3 次失败 → 停止并回报"无法到达 + 原因 + 已尝试路径"（诚实失败，不硬闯）。

---

## 7. 对外接口草案（函数签名级）

### 7.1 计划中的文件布局（阶段 2–6 逐步实现，本阶段不写）

```
plugins/lidar_nav/
├── DESIGN.md                  # 本文件（已完成）
├── probe/                     # 本阶段探查脚本与实测输出（已完成）
│   └── out/
├── lidar_nav/                 # 阶段 2–6 的实现包（尚未创建）
│   ├── __init__.py
│   ├── client.py              # HTTP 读取 + 位姿（阶段 2）
│   ├── geometry.py            # 坐标变换/体素/墙线（阶段 2）
│   ├── perception.py          # 点云 → 检测（阶段 2）
│   ├── semantic_map.py        # 融合/去重/查询/落盘（阶段 3）
│   ├── planner.py             # 占据栅格 + A*（阶段 4）
│   ├── controller.py          # 闭环跟踪与重规划（阶段 5）
│   └── agent_adapter.py       # agent 适配层（阶段 6）
├── tests/                     # 可重跑指标脚本（阶段 2–6）
└── state/                     # 可选 JSON 落盘（运行期生成）
```

### 7.2 核心签名

```python
# ---------- client.py ----------
@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float
    age_s: float = 0.0

def fetch_pose(base_url: str = "http://127.0.0.1:8800", timeout: float = 2.0) -> Pose
def fetch_cloud(base_url: str = "http://127.0.0.1:8800", *, limit: int = 60000,
                z_body: tuple[float, float] | None = None,
                timeout: float = 10.0) -> np.ndarray   # (N,3) float, body frame
def fetch_status(base_url: str, timeout: float = 2.0) -> dict

# ---------- geometry.py ----------
FLOOR_Z_IN_BODY = 0.30
def body_to_world(points: np.ndarray, pose: Pose) -> np.ndarray
def world_to_body(points: np.ndarray, pose: Pose) -> np.ndarray
def crop_height(points_world: np.ndarray, z_min: float = 0.05,
                z_max: float = 2.45) -> np.ndarray
def voxel_dedupe(points: np.ndarray, res: float = 0.05) -> np.ndarray
@dataclass(frozen=True)
class WallLine:
    a: tuple[float, float]; b: tuple[float, float]
    angle_deg: float; length_m: float
def extract_wall_lines(points_world: np.ndarray, *, res: float = 0.05,
                       band: tuple[float, float] = (0.8, 2.4),
                       threshold: int = 40, min_len_m: float = 1.2,
                       max_gap_m: float = 0.12) -> list[WallLine]
def remove_walls(points_world: np.ndarray, lines: list[WallLine],
                 thresh_m: float = 0.12) -> tuple[np.ndarray, np.ndarray]  # kept, wall

# ---------- perception.py ----------
@dataclass
class OrientedBox:
    center: tuple[float, float, float]   # x, y, z_center
    size: tuple[float, float, float]     # L, W, H
    yaw_rad: float
    z0: float
    z1: float

@dataclass
class Detection:
    box: OrientedBox
    kind: str                    # cube | chair | table | other
    subkind: str | None
    confidence: float
    n_points: int
    reasons: list[str]

@dataclass
class PerceptionConfig:
    z_min: float = 0.05
    z_max: float = 2.45
    wall_band: tuple[float, float] = (0.8, 2.4)
    wall_thresh_m: float = 0.12
    eps: float = 0.12
    min_samples: int = 5
    min_cluster_points: int = 20
    size_trim: tuple[float, float] = (5.0, 95.0)     # percentile

def perceive(points_body: np.ndarray, pose: Pose,
             cfg: PerceptionConfig = PerceptionConfig()
             ) -> tuple[list[Detection], dict]      # (detections, diagnostics)
def cluster_objects(points_world: np.ndarray, cfg) -> list[np.ndarray]
def fit_obb(cluster_world: np.ndarray, cfg) -> OrientedBox
def classify_box(box: OrientedBox, n_points: int) -> tuple[str, str | None, float, list[str]]

# ---------- semantic_map.py ----------
class SemanticMap:
    def __init__(self, frame: str = "odom") -> None: ...
    def update(self, detections: list[Detection], pose: Pose,
               now: float | None = None) -> list[str]
    def query(self, kind: str | None = None,
              near: tuple[float, float] | None = None,
              radius: float | None = None) -> list[SemanticObject]
    def nearest(self, kind: str | None = None,
                max_distance: float = 8.0) -> SemanticObject | None
    def get(self, object_id: str) -> SemanticObject | None
    def summary(self) -> dict
    def save(self, path: str | Path) -> None
    @classmethod
    def load(cls, path: str | Path) -> "SemanticMap"

# ---------- planner.py ----------
@dataclass
class OccupancyGrid:
    origin: tuple[float, float]
    res: float
    blocked: np.ndarray        # bool HxW
    inflate_m: float
def build_occupancy(smap: SemanticMap, walls: list[WallLine], *,
                     res: float = 0.10, inflate_m: float = 0.45,
                     bounds: tuple[float, float, float, float] | None = None
                     ) -> OccupancyGrid
def plan(grid: OccupancyGrid, start_xy: tuple[float, float],
         goal_xy: tuple[float, float], *,
         allow_unknown: bool = False) -> list[tuple[float, float]] | None
def simplify_path(path: list[tuple[float, float]], grid: OccupancyGrid,
                  clearance_m: float | None = None) -> list[tuple[float, float]]

# ---------- controller.py（阶段 5） ----------
class Navigator:
    def goto_xy(self, x: float, y: float, *, stop_at_m: float = 0.35,
                speed: float = 0.25) -> dict
    def goto_object(self, object_id: str, *, stop_at_m: float = 0.60) -> dict
    def follow(self, path: list[tuple[float, float]]) -> dict
    # 返回：{"ok", "reached", "final_xy", "replans", "reason", "legs":[...]}
```

### 7.3 agent 适配层（不改动 `apps/agent` 现有代码）

现状：agent 的工具是 `AgentGraph._build_tools()` 里用 `@tool` 定义的嵌套函数，注册到 `self._tool_map`（`apps/agent/agent_graph.py:1679-1701`），再由 `_build_graph()` 绑定（`:1714-1718`）。因此**不可能**在不改任何现有文件的前提下让 agent"自动发现"新工具；可行的最小侵入方案有两种：

**方案 A（推荐）：`agent_adapter.py` 提供 `install(agent_graph)`**

```python
# plugins/lidar_nav/lidar_nav/agent_adapter.py
def install(agent_graph) -> None:
    """把 lidar_nav 工具注册进已构建的 AgentGraph 实例。

    只追加到 agent_graph._tool_map，然后重建绑定；不 patch 现有函数。
    import 放在函数内，保证 agent 进程没装 numpy/scipy 时也不影响现有功能。
    """
```
- 工具集：`lidar_scene_summary(radius_m=5.0)`、`lidar_find_objects(kind=None, radius_m=None)`、`lidar_locate(kind)`、`lidar_plan_to(x, y)`、`lidar_goto_object(kind)`、`lidar_nav_status()`。
- 每个工具返回**事实型 JSON 字符串**（含 `ok`、数值、`uncertainty`/`reason`），与现有工具风格一致（`robot_tools.py` 的 `ToolResult.as_text()` 风格）。
- 代价：需要在 agent 启动时调用一次 `install(graph)`。`main.py` 里一行（**不在我的写入范围**），需 lead 决定由谁加、或者由阶段 6 的集成负责人做。

**方案 B（零改动但更重）：插件自带一个 HTTP 服务/CLI**，agent 通过已有的"workspace/脚本"能力调用。缺点是多一个进程、多一层序列化，且与项目"工具即唯一接口"的约定不一致。除非 lead 明确要求"完全不碰 apps/agent"，否则不推荐。

适配层不依赖大模型：所有函数是纯几何/HTTP，返回值可直接被任何调用方使用；`LIDAR_NAV_TOOL_SCHEMAS` 只是给 agent 的 OpenAI 风格函数描述，单独放常量，方便阶段 6 用。

---

## 8. 阶段 2–6 的指标计划（本阶段未测/未实现）

> 本阶段**没有**实现感知、地图、规划、跟踪，只给出"用什么输入、算什么指标、怎么保证可复现"。以下都是计划，不是结果。

### 8.1 阶段 2（点云感知）必测

- 输入两种，分开报告，**不能混**：
  - **干净地图**：离线用 `apps.sim.lidar.LidarSim` 按固定巡游轨迹生成（同 `probe/07`），此时 odom≈真值、地图帧≈真值帧，可直接算误差；
  - **现场地图**：从 8800 实时取（本次这份），先用墙线拟合估计地图→真值的刚性变换（或用新会话），再算误差；并标注"地图已运行 56 min、偏航误差 ~15°"。
- 指标：聚类数 vs 真值几何数（10，不是 11，见 §9.4）；每个真值物体是否被检出；中心误差（m）；尺寸误差（L/W/H，m）；朝向误差（mod 90°，deg）；分类混淆矩阵（cube/chair/table/other，每类只有 1 个实例 → 同时给逐物体核对表）；运行时间；失败案例（贴墙/遮挡/漏检）。
- 判定"检出"的规则：检测 OBB 中心落在真值足迹外扩 0.30 m 内，且该真值物体被唯一匹配（一对一贪心）。

### 8.2 阶段 3（语义地图）

- 重复率（同一物体被建成 2 个以上 id 的比例）；`seen_count` 分布；两次观测中心漂移；JSON 落盘→加载→查询一致性（round-trip 单测）；物体移动/消失场景的行为。

### 8.3 阶段 4（规划）

- 起点×终点网格（≥20 组，包含窄道、门口、贴墙目标）的成功率；路径长度/直线距离比；与"已知真值栅格"的对照；0.28/0.405/0.45/0.50 膨胀的敏感性表（本阶段已测 5 组，样本小）。

### 8.4 阶段 5（闭环）

- 重规划次数/原因分布；最终位置误差与朝向误差；仿真 `stats.collisions` 的增量（真值是碰撞计数）；受困检测的误报/漏报；成功到达率。

### 8.5 阶段 6（集成）

- 适配层工具被 mock LLM 调用的端到端回放；README 写清方法、参数、实测结果、失败案例、适用范围（仅仿真）。

### 8.6 本阶段已知但未测的项目（诚实列出）

- 单次感知循环的实际耗时（仅测了 HTTP 延迟）。
- 贴墙物体的检出率（只测了"去墙后剩余点数"）。
- 分类混淆矩阵（未实现分类器）。
- 真机上的任何指标（无真机）。
- 雷达真实固件 voxel map 与仿真地图的差异（如 `dirty_percentage`、丢包率、运动畸变）。

---

## 9. 风险清单

### 9.1 会失败的地方（按影响排序）

1. **累积地图拖影导致幻影障碍/错误包围盒。** 现场实测：36.4% 的点离真值表面 >0.10 m，5.9% >0.50 m；0.405 m 膨胀下 2/5 目标被幻影堵死。缓解：去墙、语义物体而非原始点建图、多帧确认、未知不等于自由；评估区分干净/脏地图。
2. **物体贴墙/相交导致被漏检或尺寸偏大。** fridge 与墙相交（间隙 −0.01 m）、plant 0.04 m、cabinet 0.105 m；去墙后 fridge 只剩 5 点。缓解：去墙阈值调优、对贴墙物体做"垂直墙面的凸起检测"或在阶段 2 明确标注"贴墙目标不可靠"。
3. **遮挡/视野覆盖不足。** 单帧 7–8/11；现场地图因机器人一直在西侧，fridge/box 从未被看到；干净 16 位姿巡游才 10/10。缓解：语义地图记录"未观测"，导航/搜索策略需要主动探索（阶段 4/5 的 goto 前置条件）。
4. **地图帧旋转污染指标。** 若直接拿地图坐标减真值，会把 15° 旋转记成物体定位误差（probe 03 里 sofa 中心误差 0.48 m、cabinet 0.72 m 有相当部分是这个）。缓解：评估前对齐帧（墙线拟合/ICP）或用干净地图。
5. **OBB 尺寸系统偏大。** 关联点集含拖影/邻近结构时，minAreaRect 的 L/W 比真值大 0.2–0.45 m（probe 04/05 已见）。缓解：p5–p95 裁剪、凸包、多帧融合后再拟合、尺寸置信度。
6. **分类不可靠。** 桌子/椅子/纸箱在部分视野下尺寸会缩水（单帧 table zspan 0.55–0.60 对真值 0.76），且默认房间每类只有 1 个实例。缓解：多帧累积后再分类、用高度层数/置信度表达不确定性、other 兜底。
7. **底座/贴地物体与地板混淆。** 物体底面也在 z=0；只靠 z 阈值分不开。缓解：地板只删 z=0 那一层，物体底座点丢失不影响（上有面点）。

### 9.2 仿真与真机的差异（本设计只在仿真成立，未在真机验证）

- 仿真是 **2.5D 竖直棱柱世界 + 理想射线**：无运动畸变、无多路径、无反射率、无雨雾；真实 Mid-360 是非重复扫描，点云分布、噪声、量程（仿真 20 m）都不同。
- 仿真角分辨率：方位 1°、仰角 8 条（8.43° 步长）；真实雷达非重复扫描，垂直覆盖更密。**仿真里"单帧垂直点距 0.588 m @4 m"不能外推到真机**。
- 仿真雷达直接产出世界系点 + 固定 5 cm 体素；真机拿到的是固件压缩的累积体素图（`rt/utlidar/voxel_map_compressed`，约 8 Hz、~23k 点/帧，`go2_agent/lidar/README.md`），需 lz4 解码，`dirty_percentage`≈25、丢包/自回波/位姿来源都不同。
- 真机位姿来自 `robot_pose`/sport-state，yaw 误差、更新率与仿真不同；仿真里 odom x,y 恰好等于真值，真机不会。
- 真机的贴地/台阶/斜坡、低矮障碍（<0.05 m）都可能与仿真不同；仿真里 `step` 类物体不在默认房间。
- 因此：**本阶段所有数字都只代表 `apps/sim`，不得写成真机结论。**

### 9.3 可能测不出来的指标

- **分类混淆矩阵**：默认房间每类 1 个实例（10 个物体、4 个目标类），统计上只能当逐物体核对；要更有意义的矩阵需要批量随机场景（可用 `SceneStore`/`/sim/world` 生成，但会改运行中世界，需 lead 决定）。
- **真实成功率**：仿真无随机光照/材质/动态障碍；成功率只对"本房间 + 本轨迹"有效。
- **感知时延**：本阶段只测了 HTTP 延迟；聚类/OBB 的实际耗时未测，不能给 FPS 承诺。
- **漂移的影响**：可以在离线仿真里注入偏航误差来测（已做），但真机漂移模型不同，仿真结论只能说明"方向"。

### 9.4 已经观测到的失败/异常案例（要写进 README）

1. **关门没有几何**：`apps/sim/world.py:173-186` 的 `SimObject.boxes()` 先 `entry = catalog.get(self.kind)`，`catalog.get("door")` 返回 `None` 后直接 `return []`，导致下面的 `if self.kind == "door":` 永远走不到；`catalog.py:272-279` 的 `_ENTRIES` 里也确实没有 `door`。所以 seed 里 11 个物体中 **`door-north` 没有碰撞/可被雷达看到的几何**，实际可测物体是 10 个。这是现有仿真代码的缺口，不在我的写入范围，需 lead 决定是否修（会影响碰撞与"关门应被发现"的场景）。
2. **现场地图东侧未覆盖**：fridge、box 点数为 0，因为机器人整个会话没去过东侧。
3. **0.50 m 膨胀把起点自己锁死**：干净地图上 0/5 目标可达（res 0.05），因为机器人站得离桌子腿只有 0.22 m。
4. **PCA 朝向在椅子上差 42.3°**、在 trash 上差 32.4°（部分可见/近似方形）。
5. **DBSCAN 不先去墙完全不可用**：28,696/39,074 点一簇（probe 04）。

---

## 10. 与文献（林志健等，2024）的关系

读了 `plugins/references/lin_zhijian_2024.txt`，借鉴与不借鉴分开写：

**借鉴的（并说明为什么适合本项目）：**

1. **0.05 m 体素**（该文 §3.1 参数表"体素尺寸 0.05 m×0.05 m×0.05 m"）：与本项目仿真地图的分辨率一致，也是"椅腿会消失"的物理原因（4 cm 腿 < 5 cm 体素）。本项目直接沿用，不再另设。
2. **地面/非地面分割**（该文 §2.2 式 8–10：把点投影到二维栅格，用地面的高度方差 σ² 与高度梯度 ∇ 区分地面和障碍）：本项目数据已经是 5 cm 体素地图、地面精确为 z=0 平面，所以**简化为 z 阈值**（`z_world ≥ 0.05`）即可，不必算方差/梯度；但保留了"先分地面再聚类"的顺序思想，并额外要求"按高度带选出墙"。
3. **多帧融合 + 最近邻匹配校准包围框**（式 6–7：历史帧变换到当前系，欧式聚类后按最近邻把历史簇平移到当前簇中心）：对应本设计的语义地图融合/去重（§5.2 的关联门限 + EMA）；但本项目没有逐帧原始点（端点给的是已融合的累积地图），所以"帧间配准"这一步不适用，改为"同一固定世界系下的多观测关联"。
4. **欧式聚类 + 栅格占据图 + 通行成本约束下的路径搜索**（式 11–15）：对应 DBSCAN + 语义物体栅格 + A\*。A\* 的目标函数比该文的蝙蝠算法简单得多，但本项目房间只有 9 m×6 m、栅格 110×76，A\* 足够且可解释。

**明确不借鉴的（及原因）：**

1. **畸变因子/运动失真补偿**（式 2）：需要单帧内逐点时间戳和原始扫描；本项目输入是固件/仿真已融合的体素地图，没有帧内时间信息，无法做，也不应该假装做了。
2. **曲率特征 + HuberLoss/Ceres 高精度配准**（式 3–6）：面向多雷达/多帧点云的精细配准，本项目单雷达、地图已固定在世界系，没有第二份点云可配准；引入 Ceres 只会增加依赖与失败面。
3. **动态 K-means 簇数**（式 12：c = h/(s_l·tan15°)）：需要已知雷达基线高度 h 与障碍间距 s_l 的先验，本场景没有，且现场地图有大量拖影/噪声点，K-means 会强行把噪声分簇；DBSCAN 的"簇数未知 + 可标噪声"更适合本项目。
4. **蝙蝠算法**（式 15）：与 A\* 相比多 3 个超参（种群、迭代、权重），在 100×70 的栅格上收益不明；本阶段选择可复现、可解释的 A\*。
5. **该文的实验数字（覆盖率 97.85%、重复率 0.32%、路径 125.42 m 等）**：那是 VLP-16 多雷达、室外变电站、8 Hz、10 Hz 运动数据集上的结果，**不能搬进本项目当自己的指标**。本项目所有数字必须来自 `probe/` 的实测。

---

## 11. 需要 lead 先决定的问题

1. **阶段 2 的评估输入用哪张地图？** 现状：8800 的现场地图已累积 56 min、偏航误差 ~15°、13.2% 点在墙外，用它算出的中心/尺寸/朝向误差会被地图拖影严重污染（并且与实际新会话的表现不符）。可选：
   - (a) 主要用**离线确定性地图**（`apps.sim.LidarSim` + 固定巡游轨迹，真值帧对齐，可复现、无需动服务）；
   - (b) 允许我在阶段 2 评估开始时调用一次 `POST /sim/reset`（清空累积地图 + 把机器人放回已知位姿；不重启服务）建立干净起点；
   - (c) 重启 8800（本阶段禁止，且会影响其他 agent）。
   我推荐 (a) 为主 + (b) 作为现场对照；需要你确认 (b) 是否允许，以及 `/sim/reset` 会不会影响其他正在使用 8800 的 agent。
2. **真值物体数按 10 还是 11？** `seed.py` 有 11 个 `SimObject`，但关门 `door-north` 在当前仿真代码里没有几何（`world.py:173-186` 的提前 return，`catalog.py` 没有 `door` 条目），雷达永远看不到。建议指标按 **10 个有几何物体**算，并在文档里明确记录这个缺口；是否要修 `world.py`（不在我的写入范围）请你定。
3. **膨胀半径按哪个口径？** 任务书写"BODY_DIAGONAL_M=0.405 + 余量"，但实测 0.50 m 会在当前站位下 0/5 可达（起点离桌腿 0.22 m），0.45 m 干净地图 5/5。我建议规划默认 **0.45 m**、转向检查用 0.50 m、窄道降级 0.28 m 并逐段复核；请确认这个偏离是否接受。
4. **agent 适配层的接入方式？** 不改 `apps/agent` 代码就无法自动注册工具；我的方案是 `agent_adapter.install(agent_graph)`，需要在 agent 启动处加一行调用（不在我的写入范围）。请确认：(a) 阶段 6 由谁加这一行；(b) 是否接受这种"一行 hook"的最小侵入，还是要求零改动（零改动只能走方案 B：插件自带 HTTP/CLI，agent 通过 workspace 脚本调用）。

---

## 附录 A：实测数据总表（便于写论文时引用）

> 全部来自 `probe/out/` 的 txt/json；"仅仿真"。

**A1 会话与地图（probe 01，2026-12-13 14:42 首轮；14:52 复核见 §1.2 注）**

- 帧数 33,641（≈56 min @10 Hz）；体素 41,356；`voxel_m=0.05`，`decay_s=0`。
- `/lidar/points total=41,355`、`frame="body"`；`/sim/god cloud_total=41,355`、`frame="world"`。
- true pose (−0.704, 1.596, 456.38°)；odom (−0.704, 1.596, 441.59°)；yaw error 14.79°。
- stats：移动 2.413 m、转过 456.38°、碰撞 4、命令 13。
- 机体范围 x[−5.038, 2.086]、y[−5.327, 4.240]、z[−0.30, 2.35]。
- 世界范围 x[−5.50, 4.65]、y[−3.40, 3.85]、z[0, 2.65]。
- 世界系墙外点 5,463（13.21%），最大越界 0.94 m。
- 解析预测机体 x(−5.034, 2.082)。
- 4 s 后：点数 41,355→41,373，帧 33,641→33,672（地图仍在长）。

**A2 单帧/累积/漂移（probe 02，离线同代码）**

- 单帧：spawn 1,409；现场真位姿 1,186。
- 静止 120 帧：1,409→2,221（+57.6%）。
- 偏航误差→墙外比例/最大越界：0°→0/—；0.5°→0/—；2°→0.5%/0.04 m；5°→8.1%/0.29 m；10°→18.6%/0.64 m；14.79°→23.4%/0.94 m。
- 干净 8 位姿×5 帧巡游：14,581 体素；墙外 0.01%。

**A3 现场地图保真度（probe 03）**

- 42,032 点；高于地板 40,769；到真值表面 p50 0.09 m、p90 0.39 m、p99 0.79 m、max 1.04 m；≤0.05 47.4%、≤0.10 63.6%、≤0.20 79.9%、≤0.50 94.1%、>0.50 5.9%。
- 逐物体真值关联点数：sofa 661、table 902、chair-1 281、chair-2 91、cabinet 518、fridge 0、box 0、plant 117、trash 101、person 883。

**A4 DBSCAN/贴墙（probe 04）**

- 39,074 点直接聚类：28,696 点一簇；最多匹配 6 个物体。
- 贴墙间隙：fridge −0.010、plant 0.040、cabinet 0.105、sofa 0.215、person 0.460 m。
- PCA vs minAreaRect 朝向误差（真值关联点，°）：sofa −6.3/0.0、table −2.3/−0.7、chair-1 42.3/0.1、chair-2 14.6/−0.0、cabinet −26.5/−5.2、plant 35.9/0.0、trash 32.4/0.0、person 12.8/0.1。

**A5 去墙+聚类（probe 05）**

- Hough：44 段 → 21 条 ≥1.2 m；墙线角度含 0.0/−2.4/−8.7/−9.1/−15.0/85.8/88.1/88.3/90.0°。
- 去墙 0.12 m：删 31,474/39,200（80.3%），留 7,726。
- 剩余逐物体：cabinet 328、plant 126、fridge 5、box 0，其余不丢。
- 再 DBSCAN（eps 0.08–0.15）：17–21 簇；匹配 7 个物体；最大簇 1,241–1,456。

**A6 规划（probe 06/07/08）**

- 端点：`/lidar/points` 全量 25 ms/0.83 MB；`limit=400` 11 ms/0.01 MB；`/lidar/status`、`/status` 1 ms；`/sim/god` 79 ms/0.70 MB。
- 现场地图：碰撞带 8,566 点；0.05/0.10/0.20 m 栅格自由率 88.6%/79.4%/73.8%；膨胀 0.28→5/5、0.405→3/5、0.50→3/5。
- 干净地图：32,072 体素；碰撞带 7,258 点；自由率 94.7%（0.05）/90.8%（0.10）；膨胀 0.28→5/5、0.405→5/5、0.50→0/5（0.05 栅格）/4/5（0.10）；0.40–0.48 均 5/5。
- 干净地图路径/直线比：1.03、1.06–1.10、1.20–1.23、1.08–1.11、1.28–1.36。

**A7 单帧噪声与角分辨率（probe 08/10）**

- 单帧 1,394 体素；到真值表面 100% ≤0.05 m、p90 0.04 m、max 0.0414 m；唯一 z 50 层。
- 方位 1°、仰角 8 条（−7..52，步长 8.43°）、2,880 射线/帧；4 m 处水平 0.07 m、垂直 0.588 m。

**A8 覆盖（probe 09/10）**

- 单帧 spawn：见过 7/11，逐物体 sofa 19、table 61、chair-1 3、chair-2 6、plant 12、trash 12、person 26，其余 0。
- 单帧现场位姿：见过 8/11，sofa 27、table 112、chair-1 50、chair-2 6、cabinet 18、plant 3、trash 6、person 98，其余 0。
- 干净巡游 160 帧：10/10（有几何的）≥30 点；sofa 654、table 804、chair-1 190、chair-2 255、cabinet 684、fridge 527、box 72、plant 272、trash 131、person 558。

## 附录 B：坐标关系推导（供代码审查用）

- 服务器建图：`p_world = (t_true) + R(θ_odom)·p_body`，其中 `p_body = R(−θ_true)(p_true − t_true)`（`apps/sim/lidar.py:192-203, 374-387`）。
- 所以存储点与真实点关系：`p_world = t_true + R(−ε)(p_true − t_true)`，`ε = θ_true − θ_odom`；即**地图 = 真实世界绕当时机器人位置旋转 −ε**。
- 查询回机体：`p_body_query = R(−θ_odom_now)(p_world − t_now)`（`points_body`，`:318-332`）。对"当前刚写入的点"有 `p_body_query ≈ p_body_true`；对历史点，因为 `p_world` 里带着旧 ε，所以会出现在机体系的"不该在的位置"（拖影）。
- 插件反投影：`p_world_recovered = t_now + R(θ_odom_now)·p_body_query`，是 `points_body` 的严格逆，**能精确复原服务器地图**（probe 01 已验证包围盒逐位一致）。这一步只是"取回地图"，不消除历史 ε。
- z：`z_world = z_body + 0.30`（`FLOOR_Z_IN_BODY`，`apps/sim/world.py:36`）。

---

*本文件由第一阶段勘察整理；所有结论对应的脚本与原始输出均在 `probe/`，可重跑复核。仅仿真，未在真机验证。*
