# 启动与运维

## 三个服务

| 服务 | 位置 | 端口 | 启动方式 |
|---|---|---|---|
| 机器人驱动 | WSL | 8800 | `nohup ./myenv/bin/python -u server/robot_driver.py --port 8800 --fps 5 &` |
| Agent 后端 | Windows | 8000 | `py -3 -u -m agent_backend.main`（见下） |
| 前端 | Windows | 5173 | `npm.cmd run dev` |

**驱动必须最先起**，因为它独占唯一的 WebRTC 会话。

## 踩过的坑（都会静默失败，记下来省时间）

### 1. `cd` 不能进 UNC 路径

```cmd
cd /d \\wsl.localhost\Ubuntu\home\student\unitree_project   ← 失败
```

报错后 **cmd 会静默退到 `C:\Windows`**，然后 `py -3 -m agent_backend.main`
在错误目录下找不到模块：

```
CMD.EXE was started with the above path as the current directory.
UNC paths are not supported.  Defaulting to Windows directory.
```

`pushd` 也不行——它在当前 cmd 里映射临时盘符，但 `start` 启动**新进程**时那个
映射不会被继承。**用 PowerShell 的 `Start-Process -WorkingDirectory`**，它接受
UNC 路径：

```powershell
$proj = "\\wsl.localhost\Ubuntu\home\student\unitree_project"
$env:PYTHONPATH = "$env:USERPROFILE\go2_pylibs;$proj"   # 必须指向本地副本
$env:YOLO_CONFIG_DIR = "$env:TEMP\Ultralytics"
Start-Process -FilePath (Get-Command py).Source `
  -ArgumentList '-3','-u','-m','agent_backend.main' `
  -WorkingDirectory $proj `
  -RedirectStandardOutput "$env:TEMP\go2_agent.log" `
  -RedirectStandardError  "$env:TEMP\go2_agent.log.err" `
  -WindowStyle Hidden
```

### 2. `PYTHONPATH` 必须指向 `C:\Users\<你>\go2_pylibs`，不是 WSL 里的 `.pylibs`

实测差 7 倍：

| 操作 | 从 WSL 网络路径 | 从 Windows 本地 |
|---|---|---|
| `import ultralytics` | 26.2 s | 3.9 s |
| 首次推理 | 27.3 s | 2.6 s |

走错路径的话，**53 秒的启动开销会落在用户的第一个请求上**（实测第一次视觉请求
耗时 82.77 秒）。

### 3. 端口 8000 的 `10048` 会被误读成"进程被杀"

重复启动时 uvicorn 报：

```
ERROR: [Errno 10048] error while attempting to bind on address ('127.0.0.1', 8000)
```

进程**立刻退出**，日志停在 "agent ready" 附近、没有别的错误——**看起来像被杀，
其实是绑定失败**。启动前先确认端口空闲，或者接受"已经有一个在跑"。

### 4. 别连续快速重启驱动

短时间内反复重启驱动，狗会还占着上一个会话，结果是：

- 连接成功，`lidar_state`（雷达自状态）正常到达
- **但一条 `voxel_map_compressed` 点云都不下发**
- `frames=0`，`failures=0`（回调压根没被调用，不是解码失败）

**停驱动后等 30 秒再起**，雷达就正常了。

## 健康检查

```powershell
# 三个端口
foreach ($p in 8000,5173,8800) {
  $c = Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue
  if ($c) { "$p listening (PID $($c.OwningProcess))" } else { "$p 未监听" }
}

# 全链路
Invoke-RestMethod http://127.0.0.1:8000/health       # agent + driver
Invoke-RestMethod http://127.0.0.1:8800/lidar/status # 雷达
Invoke-RestMethod http://127.0.0.1:8800/lidar/obstacles
```

注意 `Get-NetTCPConnection` 偶尔会在进程刚绑定完的竞态窗口里返回空，
**以 HTTP 请求的结果为准**。

## 日志位置

| 服务 | 日志 |
|---|---|
| 驱动（WSL） | `/tmp/robot_driver.log` |
| Agent | `%TEMP%\go2_agent.log`（错误在 `.log.err`） |
| 前端 | `%TEMP%\go2_web.log` |

Agent 的日志会记录每次请求和**每次模型调用的消息序列**（`S H A[id] T[id]` 简写），
排查消息配对问题靠它。另有 `GET /debug/history?session_id=web` 可看会话原始消息。

**`MemorySaver` 是内存检查点 —— Agent 一重启，对话历史和空间记忆全丢。**
