# Go2 Agent

用自然语言控制 Unitree Go2 四足机器人。感知用摄像头和激光雷达，决策用 DeepSeek，
带空间记忆，浏览器界面。

```
浏览器 → 前端(5173) → Agent(8000, Windows) → 驱动(8800, WSL) → 机器狗
             HTTP/WS            HTTP              WebRTC
```

**为什么跨两个系统**：WebRTC 库和实时视频流必须靠近 WSL；大模型和视觉推理在
Windows 更方便。代价是三层进程、两层代理，排查问题要同时看三个日志。

---

## 快速开始

### 前置条件

| 条件 | 说明 |
|---|---|
| Windows + WSL2 (Ubuntu) | 本项目在两边的文件系统上都有东西 |
| 电脑连上机器狗的 WiFi | 狗的热点 SSID 是 `47243`，狗 IP `192.168.12.1` |
| Python 3.11+ | 两边都要 |
| Node.js 18+ | 只在 Windows 侧，跑前端 |
| DeepSeek API key | 没有则自动降级到模拟模型 |

### 这个仓库不含运行环境

干净的检出**没有** venv、`.env`、模型权重和账号文件。原因是它们要么很大
（venv 6 GB、权重 19 MB），要么是密钥（`.env`、`auth.json`）。首次使用需要三步：

```bash
# 1. WSL 驱动环境（按 pyproject 的 driver extra 安装）
wsl -e bash deploy/setup_env.sh

# 2. 配置密钥和账号
cp .env.example .env                      # 填入 DEEPSEEK_API_KEY
cp auth.json.example auth.json            # 改掉 change-me，或删掉文件用匿名模式

# 3. 模型权重
curl -sSL -o models/yolo11s.pt \
  https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/yolo11s.pt
```

### 一键启动

**双击 `deploy/start_all.cmd`** —— 三个服务全部起来，最后自动打开浏览器。

仿真模式（不需要真机）：`deploy/start_sim.cmd`
全部停止：`deploy/stop_all.cmd`

详见 [deploy/START.md](deploy/START.md)。

### 手动启动（三步）

```powershell
# 1. WSL 里的机器人驱动（必须最先起，它独占 WebRTC 会话）
wsl -e bash deploy/go2_driver_start.sh

# 2. Windows 里的 Agent 后端（从仓库根目录运行）
cd \\wsl.localhost\Ubuntu\home\student\go2-agent
$env:PYTHONPATH = "$env:USERPROFILE\go2_pylibs;$PWD"   # 必须指向本地依赖副本
py -3 -u -m apps.agent.main

# 3. 前端
cd $env:USERPROFILE\go2_web ; npm.cmd run dev
```

打开 <http://127.0.0.1:5173/>

---

## 目录结构

```
go2_agent/                可复用库 —— 不启动服务，不监听端口
├── paths.py              向上找 pyproject.toml 定位项目根（不写死深度）
├── go2_core.py           协议层：连接、动作 api_id、速度发布
├── calibration.py        实测校准：距离/角度系数、机身尺寸、相机视场
├── telemetry.py          遥测字段解释（error_code 其实是状态码）
├── logging_setup.py      控制台策略：把 WebRTC 库的高频日志静音
├── actions/              33 个动作
├── media/                摄像头帧、JPEG、多路分发
├── lidar/                点云解码、坐标变换、障碍判断
└── vision/               YOLO 本地检测 + DeepSeek 多模态

apps/                     可运行程序 —— 每个都监听端口、读配置
├── agent/                Agent 8000（LangGraph 图、18 个工具、空间记忆、认证）
├── driver/robot_driver.py 驱动 8800（WSL，独占 WebRTC 会话）
├── sim/                  虚拟 Go2（替换驱动内的控制器，上层不用改）
└── sim_web/              仿真器自己的浏览器界面

web/                      前端源码（React + TS + Vite）
deploy/                   启动器、自检、环境安装
scripts/                  开发期的一次性脚本
├── dev/                  早期调试脚本（从 go2_agent/ 挪出来的）
docs/                     文档
models/                   模型权重下载位置（不入库）
```

**为什么 `go2_agent/` 和 `apps/` 要分开**：库是被 import 的，程序是被启动的。
放进 `apps/` 的东西会读 `.env`、绑端口、假定自己是唯一的；库不该知道这些。
依赖方向只有一个——`apps` → `go2_agent`，反向没有。

**注意**：`web/` 是源码，实际运行的是 `C:\Users\Student\go2_web` 的副本。
改了源码要同步（Vite 会热更新，不用重启）：

```powershell
Copy-Item -Recurse -Force "\\wsl.localhost\Ubuntu\home\student\go2-agent\web\*" "$env:USERPROFILE\go2_web\"
```

**为什么不直接从 `web/` 跑**：`node_modules` 有 4-5 万个小文件，放在 WSL 网络路径上
npm 根本跑不动。`go2_pylibs` 同理：从 `\\wsl.localhost` 加载依赖实测慢 12 倍。

**路径不写死在代码里**：`deploy/_paths.ps1` 从脚本自身位置推导项目根，
所以换目录名或换盘，启动器不用改。

---

## 依赖

按**运行位置**分开声明，因为两个系统需要的东西不一样：

| 环境 | 装什么 | 清单 |
|---|---|---|
| WSL | WebRTC 栈、lz4、numpy、fastapi | `pip install -e ".[driver]"` |
| Windows | LLM、视觉、ultralytics | `pip install -e ".[agent]"` |

**驱动不需要 torch/ultralytics，Agent 不需要 WebRTC 栈。** 之前没有依赖声明，
环境是多次手工装出来的，所以出现了 6 GB 的包散在三个地方。

一键重建：`wsl -e bash deploy/setup_env.sh`（`--check` 只检查不安装）

---

## 自检

```bash
wsl -e bash deploy/selftest_wsl.sh
```

检查目录完整、解释器可用、33 个动作注册、校准参数正确、代码能编译、
驱动器在线、电量在读数、雷达零解码失败。**改动结构前后都跑一遍，结果一致才算成功。**

没有 venv 时会退回系统 `python3` 并提示，而不是报错——环境没装和代码坏了是两件事。
用 `GO2_PY=/path/to/python` 可以指定解释器。

---

## 已知限制

**先说清楚它现在做不到什么**，避免误判：

| 限制 | 说明 |
|---|---|
| **无法边动边避障** | 驱动是串行的，`walk_forward` 执行期间雷达检查排不进去；转弯已加安全检，但前进中不能中断 |
| **走路不准** | 命令 1.15 米实际走 1 米（已用系数修正）；另有随机侧滑，靠分段闭环缓解 |
| **直线偏移未解决** | 已安排他人排查 |
| **点云是累积地图** | 不是单帧扫描，狗走过的地方留在图里 |
| **单目无深度** | 方位估计误差 40-60°，正用像素→角度换算替代（相机有畸变，边缘 ±4.3°） |
| **空间记忆不持久** | 进程内存，重启即失 |
| **电量非实时** | 每 5 分钟读一次，读数带 `age_s` |
| **无 GPU 加速** | RTX 5060 是 sm_120，当前 torch 只到 sm_90；CPU 推理 50-80 ms 够用 |
| **音频未做** | 明确延后 |

完整清单和根因分析见 [docs/RETROSPECTIVE.md](docs/RETROSPECTIVE.md)。

---

## 安全

**安全判断不交给模型。** 危险动作（翻跟头、跳跃）必须人工确认，参数钳位在
确定性守卫里执行。模型不能为物理后果负责。

**画面会发送到 DeepSeek 用于识别。** 有人的场合需要告知。

**密码是明文存储的**（`auth.json`，按用户要求）。那个文件已在 `.gitignore` 里，
不要提交、不要放进共享备份。模板见 `auth.json.example`。

**同一时间只能有一个进程连着狗**（WebRTC 会话独占）。杀进程后要等 60-130 秒
才能重连，密集重试会触发 HTTP 429。

---

## 文档

| 文档 | 内容 |
|---|---|
| [docs/RETROSPECTIVE.md](docs/RETROSPECTIVE.md) | **项目复盘**：现状、不足、经验教训、决策记录、计划 |
| [deploy/START.md](deploy/START.md) | 启动、参数、排错 |
| [docs/mcf_api_ids.md](docs/mcf_api_ids.md) | MCF 模式的 api_id 对照表（动作不生效时先查这里） |
| [go2_agent/lidar/README.md](go2_agent/lidar/README.md) | 雷达：必须做对的三件事 |
| [go2_agent/vision/README.md](go2_agent/vision/README.md) | 视觉：为什么用两个模型 |
| [apps/agent/SPATIAL.md](apps/agent/SPATIAL.md) | 空间记忆：相对方位→世界方位 |
| [docs/TEST_COMMANDS.md](docs/TEST_COMMANDS.md) | 动作测试命令表 |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | 操作说明 |
