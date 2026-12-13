# METRICS — 视觉消失点 → 墙面夹角插件：可引用的实测数字

**用途**：论文/文档里每一个数字都必须能在这里找到"脚本名 + 运行命令 + 输入 + 数值"。
本文件只记录**跑过脚本得到**的数；没跑过的写"未测量"。
后续环节（真实照片线段提取、评测、真机）继续往本文件追加，不删旧条目。

**数据来源标注**（硬性纪律，DECISIONS.md）：
* `P` = 20 张图库照片（`/mnt/c/.../视觉robot/`，无真值角度、无 EXIF、焦距自标定）
* `S` = 合成几何（本插件 `selfcheck.py` 生成的已知 ψ/f/pitch 输入，无图像）
* `R` = 仿真器精确投影（只用来验证公式，**不是**性能评测；D7）
* `-` = 常数/推导（来源写在备注里）

**环境**：WSL Ubuntu，`/home/student/go2-agent/myenv/bin/python`（Python + numpy + cv2）。
**复现约定**：以下命令都从 `/home/student/go2-agent` 下执行；每条命令自包含、可重跑、无网络。

---

## A. 阶段 1：图库照片的可测性（数据源 P）

脚本：`probe/00_photo_inventory.py` … `probe/05_reference_behavior.py`

| # | 指标 | 数值 | 脚本 | 运行命令 | 输入 / 条件 |
|---|---|---|---|---|---|
| A1 | 带 EXIF 焦距的图 | **0 / 20** | `00_photo_inventory.py` | `myenv/bin/python plugins/visual_angle/probe/00_photo_inventory.py` | 20 张 PNG/JPG |
| A2 | 图像尺寸范围 | 474×315 … 1706×1279 px | 同上 | 同上 | 同上；内部统一缩放到长边 ≤1200 px |
| A3 | 每图 LSD 线段数（中位 / 最小 / 最大） | **1294 / 369 / 2665** | `02_real_photo_probe.py` | `myenv/bin/python plugins/visual_angle/probe/02_real_photo_probe.py` | 20 张，长边 ≤1200 px，LSD std |
| A4 | 长度 ≥5% 对角线的结构线数（中位 / 最小 / 最大） | **132 / 65 / 258** | 同上 | 同上 | 同上 |
| A5 | 长度 ≥8% 对角线的结构线数（中位 / 最小 / 最大） | **58 / 29 / 121** | 同上 | 同上 | 同上 |
| A6 | 基准帧解出"两个正交墙面方向"的图 | **19 / 20**（失败：`image.png`） | 同上 | 同上 | 判据：两族各 ≥3 内点、f∈[0.30W,5W]、σf/W≤0.5、σψ≤2°、覆盖率≥0.25、\|v1−v2\|≤0.04H |
| A7 | 通过全部"可用"判据的图 | **6 / 20**（30%） | 同上 | 同上 | 同上（严格判据） |
| A8 | 基准 + 8 种扰动共 160 次中解出两族 | **146 / 160（91.2%）** | `04_sensitivity_and_summary.py` | `myenv/bin/python plugins/visual_angle/probe/04_sensitivity_and_summary.py` | 读 `02` 的 variants |
| A9 | 基准与 8 扰动全部解出、且 ψ 圆标准差 ≤3° 的图 | **12 / 20** | 同上 | 同上 | 同上 |
| A10 | 自标定焦距 f/W（中位 / 最小 / 最大） | **0.416 / 0.314 / 1.100** | `02_real_photo_probe.py` | 同 A3 | 正交约束 (v1−c)·(v2−c)=−f²，主点取图像中心 |
| A11 | ψ 稳定性（9 次扰动，模 90° 圆标准差；中位 / 最大） | **1.56° / 20.76°** | 同上 | 同上 | 扰动：JPEG q60/q85、噪声 σ=2/5、模糊 σ=0.8/1.6、0.7×缩放、5% 裁剪 |
| A12 | f/W 稳定性（标准差；中位 / 最大） | **0.029 / 0.323** | 同上 | 同上 | 同上 |
| A13 | pitch 稳定性（标准差；中位 / 最大） | **1.41° / 28.15°** | 同上 | 同上 | pitch 由两水平 VP 的行偏移估计 |
| A14 | 单图处理耗时（LSD + 两族搜索 + 细化） | **≈48 ms/帧**（180 次分析共 8.55 s） | 同上 | 同上 | 长边 ≤1200 px，WSL/CPU，无 GPU |
| A15 | 参考实现（外部，6 张图）保留长线数 | 40–60 条（上限 60） | `05_reference_behavior.py` | `myenv/bin/python plugins/visual_angle/probe/05_reference_behavior.py` | 6 张：image 1/4/(1)/(2)/(5)/test_pic |
| A16 | 参考实现特征提取 / VP 搜索耗时 | 55–193 ms / 10–24 ms | 同上 | 同上 | 同上 |

**A 组不能证明**：绝对角度精度（无真值、无 EXIF 焦距）。见第 D 组与 `DESIGN.md` 开头的声明。

---

## B. 阶段 1：合成偏航 GT（数据源 P + 合成标签）

脚本：`probe/03_homography_gt.py`（生成）、`probe/04_sensitivity_and_summary.py`（统计）

```bash
myenv/bin/python plugins/visual_angle/probe/03_homography_gt.py
myenv/bin/python plugins/visual_angle/probe/04_sensitivity_and_summary.py
```

构造：对每张已解出两族的照片，用自标定 f̂ 构造纯偏航单应 `H = K R(世界竖直, θ) K⁻¹`，
θ ∈ {−30,−20,−10,0,10,20,30}°，把照片/线段变换后重跑同一估计器；GT 是 `H·v` 的解析方位。
**GT 只相对于 f̂ 成立**，不能证明对真实房间的绝对精度。

| # | 指标 | 数值 | 输入 / 条件 |
|---|---|---|---|
| B1 | θ=0（恒等档）误差 | 中位 **0.001°**，最大 0.005°（n=19） | **恒等变换，图像未变，误差必为 0**（D20） |
| B2 | 段域（segment-domain）池化：中位 / p90 / 最大 \|误差\| | **1.053° / 32.453° / 44.275°**（n=122） | 含 θ=0 |
| B3 | 段域池化：≤2° / ≤5° / >15°（翻族） | **57.4% / 65.6% / 31.1%** | 含 θ=0 |
| B4 | 段域池化**剔除 θ=0**（D20）：中位 / p90 / 最大 | **2.004° / 33.464° / 44.275°**（n=103） | 不含 θ=0 |
| B5 | 段域池化**剔除 θ=0**：≤2° / ≤5° / >15° | **49.5% / 59.2% / 36.9%** | 不含 θ=0；与 lead 复算一致 |
| B6 | 图域（warp + 重新检测 + 重跑）池化：中位 / p90 / 最大 | 2.693° / 34.115° / 42.070°（n=121） | 含 θ=0 |
| B7 | 图域池化：≤2° / ≤5° / >15° | 47.1% / 58.7% / 34.7% | 含 θ=0 |
| B8 | 图域池化剔除 θ=0：中位 / p90 / 最大 | 4.716° / 35.063° / 42.070°（n=102） | 不含 θ=0 |
| B9 | 图域池化剔除 θ=0：≤2° / ≤5° / >15° | 37.3% / 51.0% / 41.2% | 不含 θ=0 |
| B10 | 逐图中位误差 ≤2° / ≤5° 的图占比 | **63.2% / 73.7%**（逐图中位数的中位 0.729°） | 段域，n=19 |
| B11 | 有效像素比例（图域 warp：仍在画面内的输出像素） | θ=0: **1.000**；±10°: **0.822/0.823**；±20°: **0.701/0.702**；±30°: **0.615/0.616**（中位） | 1280 px 长边处理图；同一批照片 |

**B 组为什么必须单列 θ=0（D20）**：θ=0 的单应矩阵是恒等矩阵，图像一个像素都没变，
误差按定义只能是 0（实测 0.001° 只是数值舍入）。把这一档混进池化会让"≤2°"虚高
（57.4% vs 剔除后 49.5%），让">15° 翻族率"虚低（31.1% vs 36.9%）。

---

## C. 阶段 1：敏感度与不确定度（数据源 P）

脚本：`probe/04_sensitivity_and_summary.py`；公式见 `DESIGN.md` 3.8 节。

| # | 指标 | 数值 | 输入 / 条件 |
|---|---|---|---|
| C1 | f 偏差 ±10% 的角度变化 \|Δψ\|（中位 / 最大） | **2.959° / 3.017°（×0.90）**、**2.640° / 2.729°（×1.10）**；解析式 2.597°/2.861° | 19 张已解出图，VP 固定只缩放 f |
| C2 | f 偏差 ±5% 的角度变化（中位 / 最大） | **1.433°/1.469°（×0.95）**、**1.347°/1.398°（×1.05）** | 同上 |
| C3 | 主点 cx 偏 1% 图宽的角度变化（中位 / 最大） | **0.653° / 0.820°**（+1%）、**0.648° / 0.824°**（−1%） | 同上，f 随中心平移重新自标定 |
| C4 | 主点 cx 偏 2% / 5% 图宽的角度变化（中位 / 最大） | **1.305°/1.668°**、**1.286°/1.652°**；**3.258°/4.693°**、**3.146°/4.165°** | 同上 |
| C5 | 主点 cy 偏 1/2/5% 图高的角度变化 | **≤0.001°**（最大 0.005°）；对 f 影响中位 ≤0.4% | 同上 |
| C6 | 线段拟合残差 σ_px（加权；中位 / 最小 / 最大） | **1.813 / 1.056 / 3.034 px**（n=19） | 内点线段，加权最小二乘 |
| C7 | 模式 A（f 已知）角度统计下界 σψ（中位 / 最小 / 最大） | **0.007° / 0.003° / 0.014°** | 只含 VP 协方差 → 角度雅可比；**是噪声下界，不是总误差** |
| C8 | 模式 B（f 自标定）σψ（中位 / 最大） | **1.459° / 9.245°** | 含 σf（备选 VP 对的 f 散布） |
| C9 | 单帧得分 margin 是否能预测翻族 | **不能**：低 margin 组 GT 最大误差中位 **31.773°**，高 margin 组 **27.825°**（按中位 1.268 分组，各 n=9） | 负结果；D18 因此需要外部先验 |

**C 组不能证明**：真机上的绝对角度误差。C7 是统计下界（未含畸变/主点/安装角系统误差）。

---

## D. 阶段 2：几何自检（数据源 S）

脚本：`selfcheck.py`（**一条命令可复现**，固定种子 `20260101`）

```bash
cd /home/student/go2-agent
myenv/bin/python plugins/visual_angle/selfcheck.py     # 退出码 0 = 全部通过
```

输出：`plugins/visual_angle/out/selfcheck_report.{json,txt}`；耗时 ≈0.7 s；共 7 组测试（T1–T7，T7 = D24 三段式）。

| # | 测试 | 输入 | 结果 |
|---|---|---|---|
| D1 | T1 往返 ψ→VP→ψ（D17） | ψ∈[−89,89] 步长 1°（4600 例）+ 近零括号 ±0.001/±0.01/±0.1°（150 例）；pitch = 0/±10/±20°；f = 300/450/583.07/800/1200 px | **全部通过**；最大 \|误差\| = **2.842e-14°**（要求 <1e-6°） |
| D2 | T1 ψ=0 的奇异分支 | f=583.070，pitch=0 | ψ=0 ⇒ VP 在无穷远（\|u\|>1e12 px）；`psi_from_vp` 返回 `available=False, reason="vp_at_infinity"`，**psi_deg=None** ✅ |
| D3 | T2 符号约定 | f=583.070，pitch=0；ψ=−20/−10/−5/+5/+10/+20/+90/−89° | ψ<0 ⇒ VP 在右（u=+1601.97/+3306.76/+6664.52/+10.18 px）；ψ>0 ⇒ VP 在左（u=−6664.52…−1601.97 px）；ψ=+90 ⇒ VP 在主轴（u=0.0）✅ |
| D4 | T2 与 D17 公式 `atan2(n×h,n·h)` 的交叉校验 | 4 组具体墙-机器人几何（h=+30/−40°，墙在左/右） | 最大差异 **2.8e-14°** ✅ |
| D5 | T3 f 自标定 vs VP 噪声：精确恢复 | 两正交 VP，f_true=400/583.07/800，pitch=0/10° | 无噪声时 f 恢复误差 **<1e-9 px**（实际≈1e-13）✅ |
| D6 | T3 噪声敏感性（示例） | f_true=583.070，pitch=0，N=2000 | σ_vp=0.5 px：相对误差中位 7.950e-4、p95 2.395e-3、最大 4.237e-3；1 px：1.620e-3 / 4.672e-3 / 7.834e-3；2 px：3.307e-3 / 9.149e-3 / 1.556e-2；5 px：8.087e-3 / 2.311e-2 / 4.633e-2 |
| D7 | T3 解析 σf 与蒙特卡洛经验 σf 的一致性 | 24 组配置（f=400/583.07/800 × pitch=0/10° × σ_vp=0.5/1/2/5 px） | 比值（解析/经验）范围 **0.978–1.032**（要求 ∈[0.5,2]）；例如 f=583.07, pitch=0, σ=1 px：经验 1.3822 px vs 解析 1.3857 px |
| D8 | T3 失败次数 | 24 组 × 2000 次 | **0 次** `vps_not_orthogonal` 失败（σ≤5 px 时两 VP 仍在正确半球） |
| D9 | T4 结构化不可用（11 例） | inf/nan/1e12 的 VP、单族、同侧 VP、sitting/stand_down/prostrate、roll=10°、f=0、require_pitch 且 pitch=None | **11/11 通过**：reason 正确且 psi/f 字段为 None ✅ |
| D10 | T4 D21 回退路径 | pitch=None（默认） | available=True，**pitch_assumed_zero=True**，ψ=−80.268°（u=+100 px, f=583.070）✅ |
| D11 | T4 相邻合法输入 | u=+100 px, f=583.070, pitch=0, standing | available=True，ψ 有值 ✅ |
| D12 | T5 合成偏航单应的角度映射 | **78 例**：θ∈{0,±10,±20,±30}° × pitch∈{0,±10}° × ψ∈{−60,−20,20,60}°；1280×720；Go2 K | 恢复 ψ 必须等于 fold180(ψ+θ)；最大偏差 **5.684e-14°**（要求 <1e-6°）✅ |
| D13 | T5 有效像素比例 | 同 D12，1280×720 | θ=0: **1.000**；±10°: **0.824**；±20°: **0.702/0.703**；±30°: **0.608/0.609** |
| D14 | T5 符号约定 | θ>0 = 逆时针（左转）偏航 | ψ 平移 **+θ**（实测），与 D17"逆时针为正"一致 ✅ |
| D15 | T6 `estimate_angle` 编排 | 8 个用例：模式 A 单族、模式 B 单族（应不可用）、模式 B 两族、模式 A 两族、sitting、roll=10°、auto 带/不带 f | **8/8 通过**；可用例 ψ=20.000000°（输入 ψ=20°），不可用例 `psi_deg=None` ✅ |
| D16 | T7 **D24 三段式** | 单族/两族 × 模式 A/B、显式参考族 | **全部通过**：单族 → `psi_ambiguous=True, facing=None` 且 `usable_for_turning=False`；两族/模式 B → `False, "wall"` 且 `usable_for_turning=True`；参考族取 `\|ψ\|` 较小者（例：ψ=+80/−10 两族返回 −10）✅ |

**D 组能证明**：几何公式、符号/范围、不可用判据在**合成已知输入**上是正确的（解析真值，σ=0）；
解析不确定度传播与蒙特卡洛一致。
**D 组不能证明**：真实照片/真机上的绝对角度精度（无真值）；像素级检测误差对 ψ 的影响需环节 3/4 实测。

---

## E. 常数与推导（数据源 `-` / R）

| # | 指标 | 数值 | 来源 |
|---|---|---|---|
| E1 | Go2 水平视场（画面中心行，实测） | **95.33°** | `go2_agent/calibration.py::FOV_CENTER_DEG` |
| E2 | 下沿水平视场（实测，说明镜头有畸变） | **86.64°** | 同上 `FOV_BOTTOM_DEG` |
| E3 | 真机图像宽度 / 高度 | 1280×720 px | 同上 |
| E4 | 焦距 f = (W/2)/tan(FOV_H/2) | **583.070243 px**（f/W = 0.455523） | 公式 (8)；`selfcheck.py` 启动即打印；`01_geometry_check.py` 中 640 宽为 **291.535121 px** |
| E5 | 地平线行偏移 Δ = f·tan(pitch)，f_eff = √(f²+Δ²) | pitch=10° ⇒ f_eff 偏 **1.54%**；20° ⇒ **6.42%** | D21 备注（`DECISIONS.md`）复算：1/cos10°−1=0.0154，1/cos20°−1=0.0642 |
| E6 | 公式 vs 仿真器精确针孔投影（数学校验，**非**性能评测，D7） | 6 组位姿/族，**max \|Δu\| = 0.000e+00 px** | `01_geometry_check.py`：`myenv/bin/python plugins/visual_angle/probe/01_geometry_check.py` |
| E7 | 相机俯仰来源（D21） | 相机 pitch = IMU `rpy[1]`（弧度）+ 安装角 0°；非 standing 一律不可用 | `geometry.camera_pitch_deg()`；Unitree/仿真 rpy 为弧度（`apps/sim/controller.py` 写 `rpy=[0,0,yaw_rad]`） |
| E8 | roll 容忍度 | \|roll\| > **3°** ⇒ 不可用 | `geometry.ROLL_TOL_DEG`（设计选择，待真机标定） |
| E9 | "VP 在无穷远"数值阈值 | \|u−cx\| > **1e9 px** 或非有限 ⇒ `vp_at_infinity` | `geometry.VP_INFINITE_PX`（设计选择；此时 \|ψ\|<6e-8°，已无信息） |

---

## F. 未测量（不得写成结论）

1. **绝对角度精度**：图库照片无真值、无 EXIF 焦距；真机未测。
2. **真机**：镜头畸变、运动模糊、曝光/噪声谱、安装误差对 ψ 的影响——全部未测量。
3. **真实照片的线段提取**（环节 3 才做）：目前 A 组只测了"能否解出两族/稳定性/GT 误差"，
   阶段 1 的探查估计器不是最终实现。
4. **跨模态消解（D18）的效果**：接口已冻结（`geometry.disambiguate`），实现与评测未做。
5. **时序融合（D22）的效果**：设计已定（插件内 `WallAngleTracker`），实现与评测未做。
6. **`focal self-calibration` 在真实照片上的真实误差**：没有真值 f，只能给敏感度（C 组）
   与自一致性；"f̂ 与真实 f 差多少"未测量。

---

## G. 复现命令汇总（一次跑完全部）

```bash
cd /home/student/go2-agent

# 阶段 2 几何自检（秒级）
myenv/bin/python plugins/visual_angle/selfcheck.py

# 阶段 1 证据链（图库照片；约 22 s）
myenv/bin/python plugins/visual_angle/probe/00_photo_inventory.py
myenv/bin/python plugins/visual_angle/probe/01_geometry_check.py
myenv/bin/python plugins/visual_angle/probe/02_real_photo_probe.py
myenv/bin/python plugins/visual_angle/probe/03_homography_gt.py
myenv/bin/python plugins/visual_angle/probe/04_sensitivity_and_summary.py
myenv/bin/python plugins/visual_angle/probe/05_reference_behavior.py
```

所有输出在 `plugins/visual_angle/probe/out/`（阶段 1）与 `plugins/visual_angle/out/`（阶段 2），
脚本固定随机种子（`selfcheck.py`：`20260101`；`02`：`12345`）。

---

---

---

## H. 环节 3：真实照片上的线段提取与集成（数据源 P，**无绝对角度真值**）

脚本：`estimator.py`（管线）、`bench_real.py`（本表）、`selfcheck_estimator.py`（合成单测）。

```bash
cd /home/student/go2-agent
myenv/bin/python plugins/visual_angle/bench_real.py            # 本组全部指标，固定 seed=20260101
myenv/bin/python plugins/visual_angle/selfcheck_estimator.py  # 合成线图单测
```

输入：`/mnt/c/Users/Lenovo/Desktop/pytest/图像处理/视觉robot/` 下 20 张图库照片（0/20 EXIF、无真值角度）。`estimator.estimate_wall_angle(mode="B")`，处理长边 ≤1200 px。D24：`psi_deg` 为折叠值，`psi_ambiguous`/`facing` 单独输出。

### H.1 管线参数（全部集中在 `estimator.EstimatorConfig`）

| 参数 | 值 | 说明 |
|---|---|---|
| `max_side` | 1200 | 处理长边上限 |
| `min_len_ratio` | 0.028 | 结构线最短 = ratio × 图像对角线 |
| `vp_tol_ratio` | 0.004 | VP 内点距离 = ratio × 对角线 |
| `max_lines_for_vp` | 90 | 参与 VP 搜索的最长线段数 |
| `max_candidates` | 60 | 去重后候选 VP 上限 |
| `dedupe_ratio` | 0.03 | 候选 VP 去重距离 / 对角线 |
| `pair_angle_min_deg` | 2.0 | 线对夹角下限 |
| `row_match_ratio` | 0.04 | 两族 VP 共行容差 / 图像高（roll≈0） |
| `f_over_w_min / max` | 0.25 / 1.50 | 模式 B 自标定 f/W 合理区间 |
| `f_known_tol_ratio` | 0.25 | 模式 A：VP 对隐含 f 与已知 f 的容差 |
| `ransac_iters / ransac_pair_limit` | 600 / 2000 | RANSAC 采样数 / 穷举阈值 |
| `min_family_inliers / min_family_len_ratio` | 3 / 0.1 | 每族内点数 / 内点总长门槛 |
| `strict_coverage / strict_sigma_psi_deg` | 0.25 / 2.0 | 严格可用门槛 |

### H.2 每张图（`out/bench_real_report.txt` 同一数据）

| 图 | 尺寸 | LSD 线 | ≥5%对角 | 族数 | 两族内点 | ψ(deg) | ambiguous | facing | 置信度 | σψ(deg) | 覆盖率 | 严格可用 | ψ稳定sd(deg) | 耗时(ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| image 1.png | 1024x683 | 1884 | 181 | 2 | 29/26 | 42.70 | False | wall | 1.00 | 0.008 | 0.572 | True | 0.043 | 109.75 |
| image 2.png | 844x1024 | 1817 | 149 | 2 | 32/20 | -34.96 | False | wall | 1.00 | 0.015 | 0.650 | True | 0.455 | 101.2 |
| image 3.png | 1024x688 | 1395 | 139 | 2 | 20/12 | -44.19 | False | wall | 0.88 | 0.006 | 0.261 | True | 0.244 | 53.77 |
| image 4.png | 860x573 | 1511 | 131 | 2 | 9/8 | -44.19 | False | wall | 0.79 | 0.017 | 0.181 | False | 20.278 | 46.95 |
| image 5.png | 683x1024 | 1022 | 169 | 2 | 6/3 | -42.93 | False | wall | 0.57 | 0.003 | 0.152 | False | 42.181 | 58.14 |
| image 6.png | 860x573 | 1177 | 177 | 2 | 7/8 | 30.48 | False | wall | 0.80 | 0.036 | 0.189 | False | 0.51 | 41.5 |
| image copy 2.png | 1200x809 | 2665 | 258 | 0 | — | — | True | — | 0.00 | — | 0.000 | False | 0.518 | 80.09 |
| image copy.png | 474x315 | 541 | 109 | 2 | 8/10 | -28.63 | False | wall | 0.91 | 0.019 | 0.289 | True | 0.468 | 23.38 |
| image(1).png | 1024x727 | 1366 | 89 | 2 | 5/4 | -34.54 | False | wall | 0.63 | 0.013 | 0.148 | False | 22.816 | 62.61 |
| image(10).png | 600x450 | 449 | 65 | 2 | 20/8 | 42.79 | False | wall | 1.00 | 0.012 | 0.433 | True | 0.649 | 26.09 |
| image(2).png | 1024x636 | 1311 | 158 | 2 | 8/7 | 13.80 | False | wall | 0.79 | 0.017 | 0.183 | False | 10.628 | 54.12 |
| image(3).png | 1100x690 | 1276 | 133 | 2 | 8/3 | -41.32 | False | wall | 0.55 | 0.009 | 0.136 | False | 0.245 | 49.54 |
| image(4).png | 1024x683 | 1355 | 78 | 2 | 10/8 | 19.14 | False | wall | 0.85 | 0.008 | 0.232 | False | 3.138 | 50.86 |
| image(5).png | 1024x683 | 1404 | 142 | 2 | 24/7 | 35.70 | False | wall | 0.99 | 0.015 | 0.391 | True | 19.694 | 56.07 |
| image(6).png | 1024x683 | 627 | 86 | 2 | 9/8 | 26.04 | False | wall | 0.84 | 0.019 | 0.221 | False | 1.119 | 51.22 |
| image(7).png | 600x450 | 535 | 75 | 2 | 4/6 | 37.73 | False | wall | 0.53 | 0.030 | 0.080 | False | 0.284 | 34.28 |
| image(8).png | 600x450 | 369 | 70 | 2 | 4/3 | 43.95 | False | wall | 0.61 | 0.007 | 0.195 | False | 11.325 | 25.24 |
| image(9).png | 600x450 | 497 | 93 | 0 | 2/2 | — | True | — | 0.00 | — | 0.000 | False | 0.652 | 26.98 |
| image.png | 800x533 | 408 | 72 | 0 | — | — | True | — | 0.00 | — | 0.000 | False | — | 28.63 |
| test_pic.jpg | 1706x1279 | 1667 | 171 | 0 | 4/2 | — | True | — | 0.00 | — | 0.000 | False | 24.474 | 63.71 |

未给出角度的图与原因码：`image copy 2.png` → `pitch_out_of_range`（pitch=49.4° 判为选错族）；`image(9).png` / `test_pic.jpg` → `family_support_low`（第二族只有 2 条内点）；`image.png` → `no_orthogonal_pair`。

### H.3 汇总（20 张真实照片，无绝对真值）

| 指标 | 数值 |
|---|---|
| 可用（返回 D24 结果） | 16/20 = 80.0% |
| 严格可用（环节 1 判据） | 6/20 = 30.0% |
| 仅可用（可用但不满足严格判据） | 10/20 = 50.0% |
| 两族确认（available 且 n_families=2） | 16 |
| psi_ambiguous=True 的结果数 | 0（全部可用结果都是两族 → D24 下 ambiguous=False） |
| facing 分布 | wall=16，away=0，None=4 |
| 两族一致性 \|\|fold180(ψ1−ψ2)\|−90\| (deg) | n=16, 中位 0.000, min 0.000, max 0.049（两族严格正交时恒成立，仅作数值自检） |
| 稳定性 ψ 圆标准差（模 180°，含基准+8 扰动） | n=19, 中位 0.652, min 0.043, max 42.181 |
| 稳定性（仅基准可用的 16 张） | n=16, 中位 0.884, min 0.043, max 42.181 |
| 扰动解出率（每图 8 种扰动） | n=20, 中位 0.875, min 0.000, max 1.000 |
| σψ 解析值 (deg) | n=16, 中位 0.014, min 0.003, max 0.036 |
| 置信度（启发式，未标定） | n=16, 中位 0.818, min 0.525, max 1.000 |
| 单帧耗时 (ms) | n=20, 中位 51.040, min 23.380, max 109.750 |
| LSD 线段数 | n=20, 中位 1293.500, min 369.000, max 2665.000 |
| ≥5% 对角线的结构线数 | n=20, 中位 132.000, min 65.000, max 258.000 |
| 与环节 1 探针的 ψ 差（族匹配后，deg） | n=16, 中位 0.043, min 0.001, max 6.687 |
| 与环节 1 探针的 f/W 差 | n=16, 中位 -0.000, min -0.049, max 0.006 |
| 模式 A 接线检查（外部 f+pitch）：可用数 | 17/19 |
| 模式 A vs 模式 B 的 ψ 差 (deg) | n=15, 中位 -0.005, min -6.663, max 0.533 |
| 模式 A f −5% 引起的 ψ 变化 (deg) | n=15, 中位 -0.838, min -2.400, max 1.467 |
| 模式 A f +5% 引起的 ψ 变化 (deg) | n=15, 中位 -1.077, min -88.806, max 4.404 |
| RANSAC 路径可用数（80 候选，强制走 RANSAC） | 16/20 |
| RANSAC 路径 vs 默认穷举的 ψ 差 (deg) | n=14, 中位 0.000, min -77.044, max 85.450 |
| bench 总耗时 (s) | 14.09 |

**怎么读这些数字（硬性限制）**：照片无真值角度、无 EXIF 焦距，`f` 由两族正交自标定。因此这里**没有绝对角度误差**；绝对精度由环节 4 的 ReplicaCAD 合成基准（D25）测，两套表不得混表。本表能证明：可用率、两族自洽性、稳定性、不确定度量级、以及同一批图上与环节 1 探针的一致性。

**与环节 1 的差异解释**：族匹配后 ψ 差中位 0.043°、p90 1.47°、最大 6.69°（`image(1).png`，该图第二族只有 4–5 条内点，属低支持度帧；不是系统偏差）。f/W 差中位 0.000、最大 0.049。

**置信度公式（启发式、未标定）**：`conf = (min(1,n_inl_min/6))^0.4 × (min(1,coverage/0.40))^0.3 × (1/(1+(σψ/2°)^2))^0.3`，见 `estimator._confidence`。**不是概率**，环节 4 用 ReplicaCAD 真值标定后才可解释。

### H.4 估计器合成单测（`selfcheck_estimator.py`，数据源 S）

合成 640×360 线图（f=291.535 px，VP 已知），验证估计器接线与 D24 路径；这是单测，不是真实照片精度证据。

| 测试 | 数值 | 结果 |
|---|---|---|
| T1_mode_A_two_families | |dpsi|=0.199 deg (tol 0.5), f/W=0.4555 | PASS |
| T1_D24_two_families | ambiguous=False facing=wall | PASS |
| T2_mode_B_two_families | |dpsi|=0.090 deg, f/W err=-0.0032 | PASS |
| T2_mode_B_D24 | ambiguous=False facing=wall | PASS |
| T3_single_family_available | |dpsi|=0.041 deg (tol 1.0) | PASS |
| T3_D24_single_family | ambiguous=True facing=None turning=False | PASS |
| T4_too_few_lines | available=False reason=too_few_lines psi=None | PASS |
| T4_posture_not_standing | available=False reason=posture_not_standing | PASS |
| T5_ransac_path_used | solver='ransac+local_exhaustive (36 sampled + 36 local pairs, best RANSAC score 12088)' | PASS |
| T5_ransac_result | |dpsi|=0.199 deg | PASS |

数值细节：T1 两族模式 A → ψ=15.544°（解析真值 15.345°，\|Δψ\|=0.199°<0.5）；T2 模式 B 自标定 f/W=0.4523（真值 0.4555），ψ=15.435°；T3 单族模式 A → ψ=−74.614°（真值 −74.655°），`psi_ambiguous=True, facing=None, usable_for_turning=False`；T5 RANSAC 路径（80 候选）ψ=15.544°，|Δψ|=0.199°。

### H.5 复现命令

```bash
cd /home/student/go2-agent
myenv/bin/python plugins/visual_angle/bench_real.py             # 20 张真实照片，约 14 s
myenv/bin/python plugins/visual_angle/selfcheck_estimator.py   # 合成单测，约 1 s
myenv/bin/python plugins/visual_angle/selfcheck.py             # D17/D24 几何自检，约 1 s
```
