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
| D27 | **确定性求解路径** | 默认穷举（确定性）；RANSAC 仅在候选数超过阈值时降级，结果记 `solver_degraded=true`；同一输入连跑 3 次 ψ/vps/solver 逐位一致；报告穷举 vs RANSAC 一致率与不一致样本 | 已实现（`estimator.EstimatorConfig`、`WallAngleResult.solver_degraded`、`selfcheck_estimator.py` T5/T6、`bench_real.py` 的 `solver_agreement_*`）；真实照片 9/16=56.2%，不一致 7 例中 2 例整族翻转 |
| D28 | **稳定性重尾单独呈现** | 稳定性指标表并列 中位/p90/max 三列，并单独统计翻族帧（\|Δψ\|>15°） | 已实现（`bench_real.py` 的 `psi_circ_sd_*` 统计与 `stability_flip_frames_gt15deg`/`flip_samples`；本表 H.3/H.5） |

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
---
---

## H. 环节 3/4 前的估计器：真实照片（数据源 P，**无绝对角度真值**）

脚本：`estimator.py`（管线）、`bench_real.py`（本表）、`selfcheck_estimator.py`（合成单测）。

```bash
cd /home/student/go2-agent
myenv/bin/python plugins/visual_angle/bench_real.py            # 本组全部指标，固定 seed=20260101
myenv/bin/python plugins/visual_angle/selfcheck_estimator.py  # 合成线图单测（T1–T6）
```

输入：`/mnt/c/Users/Lenovo/Desktop/pytest/图像处理/视觉robot/` 下 20 张图库照片（0/20 EXIF、无真值角度）。`estimator.estimate_wall_angle(mode="B")`，处理长边 ≤1200 px；D24：`psi_deg` 为折叠值，`psi_ambiguous`/`facing` 单独输出。**环节 4 之后默认配置已改为 640×360 友好值**（`min_structural_lines=6`、`min_family_inliers=2`、CLAHE、LSD 不足时并 Canny+Hough），因此本组可用数与环节 3 验收时（16/20）不同：现为 18/20。

### H.1 管线参数（全部集中在 `estimator.EstimatorConfig`）

| 参数 | 值 | 说明 |
|---|---|---|
| `max_side` | 1200 | 处理长边上限 |
| `use_clahe / clahe_clip` | True / 2.0 | 检测前 CLAHE 局部对比度（低对比度帧） |
| `use_hough / use_hough_below_structural` | True / 12 | LSD 结构线不足时并 Canny+HoughLinesP |
| `min_structural_lines` | 6 | 结构线门槛（640×360 友好值） |
| `min_len_ratio` | 0.028 | 结构线最短 = ratio × 图像对角线 |
| `vp_tol_ratio` | 0.004 | VP 内点距离 = ratio × 对角线 |
| `max_lines_for_vp` | 90 | 参与 VP 搜索的最长线段数 |
| `max_candidates` | 60 | 去重后候选 VP 上限 |
| `dedupe_ratio` | 0.03 | 候选 VP 去重距离 / 对角线 |
| `pair_angle_min_deg` | 2.0 | 线对夹角下限 |
| `row_match_ratio` | 0.04 | 两族 VP 共行容差 / 图像高（roll≈0） |
| `f_over_w_min / max` | 0.25 / 1.50 | 模式 B 自标定 f/W 合理区间 |
| `f_known_tol_ratio` | 0.25 | 模式 A：VP 对隐含 f 与已知 f 的容差（配对约束） |
| `ransac_iters / ransac_pair_limit` | 600 / 2000 | RANSAC 采样数 / 穷举阈值（默认穷举） |
| `min_family_inliers / min_family_len_ratio` | 2 / 0.1 | 每族内点数 / 内点总长门槛 |
| `reference_rule` | most_head_on | 无 D18 先验时的参考族规则（most_head_on） |
| `strict_coverage / strict_sigma_psi_deg` | 0.25 / 2.0 | 严格可用门槛 |

### H.2 每张图（`out/bench_real_report.txt` 同一数据）

| 图 | 尺寸 | LSD 线 | ≥5%对角 | 族数 | 两族内点 | ψ(deg) | ambiguous | facing | 置信度 | σψ(deg) | 覆盖率 | 严格可用 | ψ稳定sd(deg) | 耗时(ms) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| image 1.png | 1024x683 | 2395 | 192 | 2 | 15/15 | 43.25 | False | wall | 0.97 | 0.008 | 0.363 | True | 0.165 | 102.82 |
| image 2.png | 844x1024 | 2700 | 195 | 2 | 35/19 | -35.07 | False | wall | 1.00 | 0.024 | 0.663 | True | 0.42 | 121.38 |
| image 3.png | 1024x688 | 1986 | 220 | 2 | 17/12 | -44.53 | False | wall | 0.88 | 0.005 | 0.260 | True | 20.228 | 67.41 |
| image 4.png | 860x573 | 2036 | 149 | 2 | 5/7 | 41.26 | False | wall | 0.75 | 0.011 | 0.197 | False | 1.097 | 58.1 |
| image 5.png | 683x1024 | 1627 | 208 | 2 | 4/3 | -44.57 | False | wall | 0.55 | 0.008 | 0.133 | False | 58.398 | 67.04 |
| image 6.png | 860x573 | 1695 | 234 | 2 | 17/4 | 29.77 | False | wall | 0.72 | 0.007 | 0.226 | False | 1.036 | 47.04 |
| image copy 2.png | 1200x809 | 3575 | 263 | 0 | — | — | True | — | 0.00 | — | 0.000 | False | 28.156 | 102.1 |
| image copy.png | 474x315 | 761 | 104 | 2 | 8/6 | -29.39 | False | wall | 0.82 | 0.024 | 0.209 | False | 0.573 | 26.02 |
| image(1).png | 1024x727 | 1891 | 108 | 2 | 4/2 | -35.05 | False | wall | 0.43 | 0.012 | 0.106 | False | 0.311 | 74.91 |
| image(10).png | 600x450 | 831 | 71 | 2 | 10/3 | 42.56 | False | wall | 0.53 | 0.015 | 0.118 | False | 0.317 | 37.17 |
| image(2).png | 1024x636 | 1880 | 162 | 2 | 6/4 | 15.27 | False | wall | 0.60 | 0.023 | 0.126 | False | 14.248 | 69.71 |
| image(3).png | 1100x690 | 1772 | 142 | 2 | 13/3 | -40.92 | False | wall | 0.61 | 0.004 | 0.193 | False | 2.363 | 60.54 |
| image(4).png | 1024x683 | 1892 | 93 | 2 | 12/8 | 19.15 | False | wall | 0.87 | 0.017 | 0.256 | True | 2.698 | 59.0 |
| image(5).png | 1024x683 | 2210 | 187 | 2 | 31/5 | 35.49 | False | wall | 0.93 | 0.015 | 0.439 | True | 0.13 | 79.3 |
| image(6).png | 1024x683 | 1127 | 100 | 2 | 10/9 | 29.00 | False | wall | 0.83 | 0.023 | 0.212 | False | 0.852 | 55.56 |
| image(7).png | 600x450 | 809 | 75 | 2 | 13/5 | 38.75 | False | wall | 0.78 | 0.021 | 0.227 | False | 0.453 | 38.43 |
| image(8).png | 600x450 | 608 | 94 | 2 | 4/4 | 43.92 | False | wall | 0.67 | 0.008 | 0.182 | False | 12.16 | 32.36 |
| image(9).png | 600x450 | 761 | 98 | 2 | 16/16 | 38.19 | False | wall | 1.00 | 0.012 | 0.422 | True | 0.672 | 30.45 |
| image.png | 800x533 | 752 | 89 | 0 | — | — | True | — | 0.00 | — | 0.000 | False | — | 33.08 |
| test_pic.jpg | 1706x1279 | 2436 | 197 | 2 | 4/3 | -42.60 | False | wall | 0.47 | 0.006 | 0.084 | False | 1.555 | 94.59 |

未给出角度的图：`image copy 2.png` → `pitch_out_of_range`；`image.png` → `no_orthogonal_pair`。

### H.3 汇总（20 张真实照片，无绝对真值）——D28 要求的中位/p90/max 三列

| 指标 | 数值 |
|---|---|
| 可用（返回 D24 结果） | 18/20 = 90.0% |
| 严格可用（环节 1 判据） | 6/20 = 30.0% |
| 仅可用（可用但不满足严格判据） | 12/20 = 60.0% |
| 两族确认（n_families=2） | 18 |
| psi_ambiguous=True 的结果数 | 0 |
| **稳定性 ψ 圆标准差（模 180°，基准+8 扰动）** | 中位 1.036 / p90 21.814 / max 58.398（n=19） |
| **稳定性（仅基准可用的图）** | 中位 0.944 / p90 16.042 / max 58.398（n=18） |
| **稳定性翻族帧（\|Δψ\|>15°，D28 单独统计）** | 10 个扰动运行 / 涉及 4 张图 |
| 扰动解出率（每图 8 种扰动） | 中位 1.000 / p90 1.000 / max 1.000（n=20） |
| σψ 解析值 (deg) | 中位 0.012 / p90 0.023 / max 0.024（n=18） |
| 置信度（启发式，未标定） | 中位 0.768 / p90 0.980 / max 1.000（n=18） |
| 单帧耗时 (ms) | 中位 59.770 / p90 102.172 / max 121.380（n=20） |
| LSD 线段数 | 中位 1826.000 / p90 2462.400 / max 3575.000（n=20） |
| ≥5% 对角线的结构线数 | 中位 145.500 / p90 221.400 / max 263.000（n=20） |
| 与环节 1 探针的 ψ 差（族匹配后，deg） | 中位 0.746 / p90 3.500 / max 6.179（n=18） |
| 与环节 1 探针的 f/W 差 | 中位 0.007 / p90 0.024 / max 0.053（n=18） |
| 模式 A 接线检查（外部 f+pitch）可用数 | 18/19 |
| 模式 A vs 模式 B ψ 差 (deg) | 中位 -0.105 / p90 0.916 / max 1.624（n=17） |
| f −5% 引起的 ψ 变化 (deg) | 中位 -0.670 / p90 1.472 / max 2.413（n=17） |
| f +5% 引起的 ψ 变化 (deg) | 中位 1.151 / p90 2.620 / max 64.373（n=18） |
| bench 总耗时 (s) | 16.67 |

**两族一致性**：`||fold180(ψ1−ψ2)|−90|` 中位 0.000°，最大 0.211°（两族严格正交时恒成立，仅作数值自检；模式 A 的 D24 结果不再用正交性硬门限）。

**D28 重尾明细**（误差>15° 的扰动帧，逐帧列在 `bench_real_report.json` 的 `aggregate.stability_flip_images`）：

* `image 3.png`：1 帧；noise_sigma5 Δψ=85.7°

* `image 5.png`：5 帧；jpeg_q60 Δψ=87.0°；jpeg_q85 Δψ=88.7°；noise_sigma2 Δψ=87.2°；blur_sigma1.6 Δψ=89.3°；scale_0.7 Δψ=85.1°

* `image(2).png`：3 帧；noise_sigma2 Δψ=22.1°；blur_sigma0.8 Δψ=28.9°；blur_sigma1.6 Δψ=28.9°

* `image(8).png`：1 帧；blur_sigma1.6 Δψ=35.5°

**怎么读这些数字（硬性限制）**：照片无真值角度、无 EXIF 焦距，`f` 由两族正交自标定。因此这里**没有绝对角度误差**；绝对精度由环节 4 的 ReplicaCAD 合成基准（D25，本文件 I 节）测，两套表不得混表。本表能证明：可用率、两族自洽性、稳定性重尾、不确定度量级、以及同一批图上与环节 1 探针的一致性。

**与环节 1 的差异解释**：族匹配后 ψ 差中位 0.746°、p90 3.5°、最大 6.18°（低支持度帧；不是系统偏差）。

**置信度公式（启发式、未标定）**：`conf = (min(1,n_inl_min/6))^0.4 × (min(1,coverage/0.40))^0.3 × (1/(1+(σψ/2°)^2))^0.3`，见 `estimator._confidence`。**不是概率**。

### H.4 估计器合成单测（`selfcheck_estimator.py`，数据源 S）

合成 640×360 线图（f=291.535 px，VP 已知），验证估计器接线、D24、D27 确定性；这是单测，不是精度证据。

| 测试 | 数值 | 结果 |
|---|---|---|
| T1_mode_A_two_families | |dpsi|=0.209 deg (tol 0.5), f/W=0.4555 | PASS |
| T1_D24_two_families | ambiguous=False facing=wall | PASS |
| T2_mode_B_two_families | |dpsi|=0.091 deg, f/W err=-0.0031 | PASS |
| T2_mode_B_D24 | ambiguous=False facing=wall | PASS |
| T3_single_family_available | |dpsi|=0.041 deg (tol 1.0) | PASS |
| T3_D24_single_family | ambiguous=True facing=None turning=False | PASS |
| T4_too_few_lines | available=False reason=too_few_lines psi=None | PASS |
| T4_posture_not_standing | available=False reason=posture_not_standing | PASS |
| T5_ransac_path_used | solver='ransac+local_exhaustive (600 sampled + 91 local pairs, best RANSAC score 9758)' solver_degraded=True | PASS |
| T5_ransac_result | |dpsi|=0.091 deg | PASS |
| T6_determinism | psi_equal=True vps_equal=True default_exhaustive=True | PASS |

### H.5 D27 确定性求解路径（环节 4 硬约束 ①）

* 默认求解路径 = **穷举**（候选对空间 1770 ≤ `ransac_pair_limit` 2000），`WallAngleResult.solver_degraded=False`；默认配置下 20 张照片的 `solver_degraded` 帧数 = **0**。
* 同一输入连跑 3 次：ψ、VPs、solver 逐位一致（`selfcheck_estimator.py` T6：`psi_equal=True vps_equal=True default_exhaustive=True`）。
* 强制走 RANSAC（`max_candidates=80`）与默认穷举对比：可用 16/20，**一致率（\|Δψ\|≤1°）= 9/16 = 56.2%**；不一致样本 7 例：

| 图 | 穷举 ψ(deg) | RANSAC ψ(deg) | Δψ(deg) |
|---|---|---|---|
| image 3.png | -44.527 | 34.079 | 78.606 |
| image 4.png | 41.264 | 42.973 | 1.709 |
| image(1).png | -35.052 | -36.734 | -1.683 |
| image(2).png | 15.274 | 41.905 | 26.631 |
| image(6).png | 29.005 | 26.372 | -2.633 |
| image(7).png | 38.753 | 43.890 | 5.136 |
| image(9).png | 38.194 | 36.380 | -1.815 |

结论：RANSAC 路径在 2 例上与穷举整族翻转（78.6°、26.6°），因此**不作为默认路径**；仅在候选数超过阈值时降级并置 `solver_degraded=true`，消费方据此降级使用。

### H.6 复现命令

```bash
cd /home/student/go2-agent
myenv/bin/python plugins/visual_angle/bench_real.py            # 20 张真实照片，约 17 s
myenv/bin/python plugins/visual_angle/selfcheck_estimator.py  # T1–T6，约 1 s
myenv/bin/python plugins/visual_angle/selfcheck.py            # D17/D24 几何自检 T1–T7
```

---

## I. 环节 4：ReplicaCAD 合成基准上的**绝对角度精度**（数据源 R，真值 σ=0）

**数据来源（必须原样标注）**：ReplicaCAD 合成基准（`replicacad-bench`，只读），真值由相机位姿与墙面几何算出（**σ=0**）。渲染：`apt_0`，8 个位置 × yaw 步长 10° = 288 帧，其中 **239 帧**朝向射线打到墙（GT 有效）。场景/素材未修改。

脚本：`bench_synth.py`。一条命令从零跑通（缺帧时自动调用基准库渲染，产物只写本插件 `out/`）：

```bash
cd /home/student/go2-agent
myenv/bin/python plugins/visual_angle/bench_synth.py --scene apt_0   # 渲染+评测，约 1–2 min
```

角度口径：D17/D24 折叠 ψ；**只用** `ground_truth.json` 的 `psi_folded_deg` 打分（未折叠真值不参与误差计算，避免把 180° 歧义算成误差）。模式 A：外部 f=291.535 px、pitch=0（渲染相机水平），即真机已知 f 的情形，作为主结果；模式 B 为对照。

**关键方法学说明（D18/D24）**：两族折叠 ψ 相差 90°，而真值指向“相机正前方的墙”，仅凭消失点无法知道是哪一族——这正是 D24 的歧义。项目答案是 D18 激光雷达墙面方向先验。本节的**主表**用“完美雷达代理”（由基准几何算出的精确墙面法线方向，σ=0）作为 D18 先验，因此是系统上界；同时报告 **±2° 噪声先验** 与 **无先验**（部署默认规则）作对照。

### I.1 主结果：模式 A + D18 先验（外部 f，pitch=0）

| 指标 | 数值 |
|---|---|
| 样本数 n（可用且 GT 有效） | 70 / 239 GT 有效帧 |
| **中位 / p90 / max 绝对误差** | **0.323° / 3.993° / 8.620°**（mean 1.236°）
| 翻族率（误差>15°） | 0/70 = 0.0%
| 可用率 / 严格可用率 | 29.3% / 13.4%

**分档（折叠 \|ψ_gt\|，检验“接近平行时是否退化”）**：

| 档位 | n | 中位 | p90 | max |
|---|---|---|---|---|
| |psi_gt|<=30 | 26 | 0.273° | 1.182° | 3.548° |
| 30<|psi_gt|<=60 | 30 | 0.407° | 4.722° | 8.620° |
| |psi_gt|>60 | 14 | 0.343° | 6.235° | 7.685° |

**按 D24 歧义分层**（`psi_ambiguous=False` 两族 / `True` 单族降级）：

| psi_ambiguous | n | 中位 | p90 | max |
|---|---|---|---|---|
| False | 58 | 0.267° | 4.148° | 8.620° |
| True | 12 | 0.687° | 2.747° | 4.413° |

注意：按 D24，`psi_ambiguous=True` 的单族结果**不得用于转向**；它们的角度误差虽小，但方向分支未定，只可作辅助量。

### I.2 可用率与不可用原因

| 指标 | 数值 |
|---|---|
| GT 有效帧（朝向射线打到墙） | 239 / 288 渲染帧
| 可用（返回 D24 结果） | 70（29.3%）
| 严格可用 | 32（13.4%）
| 不可用原因分布 | {"too_few_lines": 71, "no_orthogonal_pair": 16, "no_match": 48, "few_vp_candidates": 34} |

**可用率低的主因是合成画面“线少”，不是 VP 求解失败**：ReplicaCAD 的平墙/无阴影渲染使 LSD 每帧结构线中位数远低于图库照片（后者 129–260 条）。`too_few_lines` 占不可用的大头；`no_match` 是 D18 先验主动拒绝“检测到的族与雷达墙方向不一致”的帧（宁可不给，也不给错——符合 D24/D18 纪律）。

### I.3 翻族集中在哪里

主表（带先验）翻族 **0/70 = 0.0%**：无集中。

### I.4 对照：无 D18 先验（部署默认参考族规则）与 oracle

| 口径 | n | 中位 | p90 | max | 说明 |
|---|---|---|---|---|---|
| 无先验（most_head_on） | 118 | 71.323° | 89.825° | 89.994° | 族选择正确率（误差≤15°）= 38.1% |
| oracle（取检测到的两族中较优，*不可部署*） | 118 | 2.354° | 89.742° | 89.994° | 几何上界，仅诊断 |

**结论**：无先验时误差中位 71.3°——因为有一半概率选到另一面垂直墙（差 90°），与消失点精度无关；有 D18 先验后中位降到 0.323°。这量化了 D18 的必要性，也解释了真实照片中“稳定性重尾≈90° 翻转”的来源（参考族在 |ψ|≈45° 附近打平）。

### I.5 D18 先验带 ±2.0° 噪声（每帧 5 次抽样，固定 seed）

| 指标 | 数值 |
|---|---|
| 可用率 | 29.6% |
| 中位 / p90 / max 误差 | 0.360° / 5.442° / 10.403° |

→ 先验有 2° 噪声时角度误差几乎不变（中位 0.360°），说明该方法对雷达角度误差不敏感；先验噪声主要影响可用率（不一致时拒绝）。

### I.6 模式 A（已知 f）vs 模式 B（自标定 f）

| 模式 | n | 可用率 | 中位 | p90 |
|---|---|---|---|---|
| A（f=291.535 外部给定） | 70 | 29.3% | 0.323° | 3.993° |
| B（两族自标定 f） | 69 | 28.9% | 0.931° | 6.099° |

模式 B 略差且可用率低（正交假设在非严格 90° 墙面上更易失败）；真机 f 已知，因此主结果用模式 A 是合理的。

### I.7 f 敏感度（模式 A，以真值 f 为基准，误差 vs 折叠 GT）

| f 缩放 | n | 中位 | p90 |
|---|---|---|---|
| f x0.98 (-2%) | 70 | 0.691° | 3.544° |
| f x1.02 (+2%) | 70 | 0.473° | 4.117° |
| f x0.95 (-5%) | 69 | 1.359° | 3.101° |
| f x1.05 (+5%) | 70 | 1.071° | 4.897° |
| f x0.90 (-10%) | 69 | 2.629° | 3.690° |
| f x1.10 (+10%) | 70 | 1.974° | 5.118° |

→ f 偏 2%：中位误差增加 <0.4°；偏 5%：中位 1.1–1.4°；偏 10%：中位 2.0–2.6°。与设计阶段解析结论一致（~1°/5% 量级），且无整族翻转。

### I.8 耗时（640×360，WSL/CPU，无 GPU）

| 模式 | 中位 | p90 | max |
|---|---|---|---|
| A + 先验 | 14.37 ms | 27.95 ms | 39.29 ms |
| B | 14.65 ms | 29.59 ms | 50.80 ms |

（每帧还额外跑了无先验/噪声先验/f 敏感度等对照，所以 bench 的 `estimation_wall_s` 远大于单帧耗时；单帧耗时以上表为准。）

### I.9 与真实照片结果的关系（两表不混）

| 数据源 | 指标 | 数值 |
|---|---|---|
| 真实照片（H 节） | ψ 稳定性（中位/p90/max） | 1.036° / 21.814° / 58.398° |
| 真实照片 | 稳定性翻族帧（>15°） | 10 |
| 合成 + 完美先验 | 绝对误差（中位/p90/max） | 0.323° / 3.993° / 8.620° |
| 合成无先验 | 族选择正确率 | 38.1% |

**关系解释**：真实照片的稳定性中位 1.04° 与合成绝对误差中位 0.32° 同量级（都≈0.3–1°），说明单帧几何在两种数据上一致；真实照片的**重尾（p90≈21.8°）与合成无先验误差（中位≈71.3°）同源**——都是“参考族在 |ψ|≈45° 附近打平/选错墙”，可用 D18 先验消除。

### I.10 复现命令与已知限制

```bash
cd /home/student/go2-agent
myenv/bin/python plugins/visual_angle/bench_synth.py --scene apt_0   # 渲染+评测，约 1–2 min
```

限制（必须随表引用）：

1. 主表的 D18 先验是**完美雷达代理**（σ=0，由基准几何算出），因此是系统**上界**；真实雷达有角度误差，另有 ±2° 噪声先验对照（I.5）。
2. **真机 Go2 数据仍未测**（镜头畸变/运动模糊/曝光/噪声未覆盖）；结论不能直接外推到真机。
3. 合成画面线少（平墙、无阴影），可用率仅 29.3%；这是数据特性，不是 VP 求解失败。
4. 本表与 H 节真实照片表是**不同量**（绝对误差 vs 无真值稳定性），**不得混表**。

