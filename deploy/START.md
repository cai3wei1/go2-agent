# 一键启动

**双击 `start_all.cmd`** —— 三个服务全部起来，最后自动打开浏览器。

---

## 它会做什么

按顺序启动三个服务，**每个占一个独立窗口**（关掉窗口 = 停掉那个服务）：

| 顺序 | 服务 | 位置 | 端口 | 作用 |
|---|---|---|---|---|
| 1 | 机器人驱动 | WSL | 8800 | **独占** WebRTC 会话，唯一跟狗通信的进程 |
| 2 | Agent 后端 | Windows | 8000 | 大模型、视觉、雷达，代理到驱动 |
| 3 | 网页前端 | Windows | 5173 | 界面，代理到 Agent |

`start_all.ps1` 是本体的启动逻辑，`go2_driver_start.sh` 是 WSL 侧的驱动启动助手。
这两个文件被 `start_all.cmd` 自动调用，你不用管它们。

**为什么分窗口**：它们都是长期运行的服务，各有自己的日志。日志可见 = 出问题能查。
如果都塞进一个窗口，其中一个挂了你会完全不知道。

---

## 启动前的条件

启动器会**自己检查**这些，不满足会明确告诉你缺什么。手动核对的话：

| 条件 | 检查方法 |
|---|---|
| **电脑连着狗的 WiFi** | 狗的热点 SSID 是 `47243`，狗 IP 是 `192.168.12.1` |
| WSL 在运行 | 随便开一次 WSL 终端即可 |
| WSL 侧的 venv | `<仓库根>/myenv/bin/python` 存在（`deploy/setup_env.sh` 创建） |
| Windows 侧依赖 | `C:\Users\Student\go2_pylibs` 存在 |
| 前端依赖 | `C:\Users\Student\go2_web\node_modules` 存在 |
| `py` 和 `npm.cmd` 在 PATH 里 | 两个都在 |

**最常失败的一步是连 WiFi。** 开着启动器但没连狗，驱动会在 ping 阶段就报错退出，
并提示你去连 `47243`。

---

## 参数

双击的话什么参数都不用加。要定制就在命令行里跑：

```powershell
powershell -ExecutionPolicy Bypass -File .\start_all.ps1 -SkipDriver
```

| 参数 | 作用 |
|---|---|
| `-SkipDriver` | 不动 WSL（比如狗已经连上了，驱动在别处跑着） |
| `-SkipAgent` | 不启 Agent 后端 |
| `-SkipWeb` | 不启前端（只想启后端调 API 时有用） |
| `-NoBrowser` | 最后不自动打开浏览器 |
| `-Force` | 端口被占用时**不问**，直接杀掉占用进程 |

也可以给 `start_all.cmd` 传参：`start_all.cmd -SkipDriver`

---

## 端口被占用时

启动器会检测到，问你要不要停掉占用者：

```
port 8000 is already in use by agent backend (pid 12345)
stop it and continue? [y/N]
```

- 输入 `y` → 杀掉它再启动新的（**正常重新启动就走这个**）
- 输入其他 → 跳过启动，**沿用已经跑着的那个**（所以重复双击不会启两份）

想跳过询问直接杀：`-Force`

---

## 判断是否真的起来了

启动器最后会打印真实状态（**不是"我请求启动了"，而是"端口是否在听"**）：

```
  [up]   robot driver   :8800   link=connected
  [up]   agent backend  :8000   tools=18
  [up]   web UI         :5173
```

`link=connected` 才表示狗真连上了。如果是 `connecting` 或 `disconnected`，
狗可能还占着上一个会话 —— **等 60-130 秒**再重启驱动（这台狗释放会话很慢）。

还有一个提醒：如果 Agent 用的是**模拟模型**而不是真的 DeepSeek，启动器会明确警告
（`.env` 里缺 `DEEPSEEK_API_KEY` 时会自动降级）。

---

## 打开

# http://127.0.0.1:5173/

---

## 停止

**关掉对应的窗口**就行。或者：

```powershell
# 停 WSL 里的驱动
wsl -e bash -c "pkill -f apps/driver/robot_driver.py"

# 停 Windows 上的 agent 和前端
Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.CommandLine -like '*apps.agent*' } | Stop-Process
```

---

## 出问题时

| 现象 | 原因和处理 |
|---|---|
| `robot 192.168.12.1 is not reachable` | 没连狗 WiFi。连 `47243` 后重跑 |
| `driver did not come up` | 看 `wsl -e cat /tmp/robot_driver.log`。多半是狗还占着旧会话，等 1-2 分钟重试 |
| `link=connecting` 一直不变 | 同上，旧会话未释放 |
| 前端起来了但页面报错 | 看前端的窗口。多半是 Agent 没起，或 8000 被占 |
| `local dependencies missing` | `C:\Users\Student\go2_pylibs` 被删了。见项目 README 的说明重建 |
| 页面能开但对话失败 | 看 Agent 的窗口日志 |

各服务的日志：

| 服务 | 日志位置 |
|---|---|
| 驱动 | WSL 内 `/tmp/robot_driver.log` |
| Agent | 它自己的窗口（也可重定向到文件） |
| 前端 | 它自己的窗口 |

---

## 注意

**同一时间只能有一个进程连着狗。** WebRTC 会话是独占的。所以：

- 启动器占着会话时，不要另外跑 `probe_*.py`、`walk_*_test.py` 之类的脚本
- 反过来，你要自己跑那些脚本时，先停掉驱动，并且**等 60-130 秒**

**改前端源码后要同步**（Vite 会自动热重载，不用重启）：

```powershell
Copy-Item -Recurse -Force "\\wsl.localhost\Ubuntu\home\student\unitree_project\web\*" "$env:USERPROFILE\go2_web\"
```

---

# 仿真一键启动

**双击 `start_sim.cmd`** —— 四个服务全部起来，最后自动打开两个界面。

## 它和 `start_all.cmd` 的区别

`start_all.cmd` 连**真狗**，`start_sim.cmd` 跑**虚拟狗**。两者**不能同时运行**——都占 8800 端口。

启动器会**主动检查**：

| 情况 | 行为 |
|---|---|
| 8800 上没有东西 | 正常启动仿真 |
| 8800 上已经是仿真 | 复用，不重复启动 |
| 8800 上是**真机驱动** | **拒绝启动**，并告诉你怎么处理 |

拒绝是有意的。如果真驱动还在跑，仿真起不来，而你已经打开的界面会继续对着**真狗**发指令，
你却以为在仿真里。这个混淆必须从启动阶段就挡住。

要自动杀掉真驱动：`start_sim.cmd -Force`

## 四个服务

| 顺序 | 服务 | 位置 | 端口 | 作用 |
|---|---|---|---|---|
| 1 | 仿真驱动 | WSL | 8800 | `--sim`，**不碰机器人，不用 WiFi** |
| 2 | Agent 后端 | Windows | 8000 | 大模型、视觉、工具调用 |
| 3 | **仿真界面** | Windows | 5180 | 建屋子、上帝视角、参数 |
| 4 | 控制界面 | Windows | 5173 | 手柄/对话/雷达图/视频 |

每个服务**独立窗口**，日志各自可见。关掉窗口 = 停掉那个服务。

## 怎么用

1. 双击 `start_sim.cmd`，等它把四个窗口拉起来
2. **仿真界面（5180）**：画墙、摆家具、调参数，点「应用房间」
3. **控制界面（5173）**：像平时一样用手柄和对话驱动虚拟狗
4. 控制界面顶部会有一条**黄色横幅**：

   ```
   仿真模式 · 这是一台虚拟机器狗，不是真机
   ```

   **看不到这条横幅，就说明你没连仿真。**

## 常用参数

```bat
start_sim.cmd -Force        真机驱动还占着 8800 时，自动杀掉
start_sim.cmd -NoBrowser    不自动打开浏览器
start_sim.cmd -SkipAgent    不起 Agent（只调试驱动器/界面）
start_sim.cmd -SkipDriver   复用已经在跑的仿真驱动
```

## 启动前的条件

| 条件 | 检查方式 |
|---|---|
| WSL 在运行 | 随意开一次 WSL 终端 |
| WSL 侧的 venv | `myenv/bin/python` 存在 |
| Windows 侧依赖 | `C:\Users\Student\go2_pylibs` 存在 |
| 控制界面依赖 | `C:\Users\Student\go2_web\node_modules` 存在 |
| 仿真界面依赖 | `C:\Users\Student\sim_web\node_modules` 存在 |

**仿真不需要连机器狗的 WiFi。** 这是它最大的好处之一——没狗、狗没电、不在身边，都能开发。

## 界面说明

**仿真界面（5180）**
- 左栏：工具（选择/画墙/放家具）、11 种家具、显示开关、选中对象属性、场景保存
- 中间：俯视画布，画墙两点成段、家具拖动、滚轮缩放、中键平移
- 右栏：上帝视角数据（真值 vs 认知、偏航误差、碰撞、丢包）、机器狗第一视角、17 个参数滑块

**边界**：编辑是本地草稿，点「应用房间」才推给仿真。否则拖一下沙发就会在测试中途
把它从狗脚下挪走，而且每次鼠标移动都会清空累积地图。

## 出问题看哪里

| 现象 | 看哪里 |
|---|---|
| 启动器报端口占用 | 先跑 `start_all.cmd` 关掉，或用 `-Force` |
| 界面打不开 | 对应服务窗口里的报错 |
| 控制界面没有黄色横幅 | `/driver/health` 里 `sim` 不是 `true` |
| 仿真界面读不到状态 | 仿真驱动窗口的日志 `/tmp/sim_driver.log` |
| 视频黑屏 | 驱动窗口里找 `sim: video source installed` |
