# Go2 控制台（React + TypeScript + Vite）

四宫格界面：左上视频流、左下机器狗参数、右上操作手柄、右下对话框。

```
┌──────────────────────┬──────────────────────┐
│  视频流               │  操作手柄             │
├──────────────────────┼──────────────────────┤
│  机器狗参数           │  对话框               │
└──────────────────────┴──────────────────────┘
```

## 它连到谁

浏览器只跟本前端说话，前端把请求转发给两个后端：

| 前端路径 | 转发到 | 作用 |
|---|---|---|
| `/api/*` | `http://127.0.0.1:8000` | Agent 后端（对话、遥测、动作、急停） |
| `/ws/*` | `ws://127.0.0.1:8000` | 视频帧（二进制 JPEG） |
| `/driver/*` | `http://127.0.0.1:8800` | WSL 里的机器人驱动（开关摄像头） |

转发规则写在 `vite.config.ts`。这样浏览器只需要知道一个来源，也避免了
WebSocket 的跨域问题（WS 握手不受 CORS 头约束）。

完整链路：

```
浏览器 → 前端(5173) → Agent 后端(8000, Windows) → 机器人驱动(8800, WSL) → 机器狗
```

## 为什么前端跑在本地 Windows 目录，而不是 WSL 里

`node_modules` 通常有 4~5 万个小文件，放在 WSL 的 9P 网络路径
（`\\wsl.localhost\...`）上会让 `npm install` 慢到不可用；实测直接在 UNC
路径上执行还会因为工作目录解析失败而报 `EPERM`（npm 跑去写
`C:\Windows\package-lock.json`）。

所以：

* **源码存放在** `unitree_project/web/`（跟后端放一起，便于版本管理）
* **运行副本放在** `C:\Users\Student\go2_web`

改代码后同步一次即可：

```powershell
Copy-Item -Recurse -Force "\\wsl.localhost\Ubuntu\home\student\unitree_project\web\*" "$env:USERPROFILE\go2_web\"
```

## 启动

先确保两个后端在跑（顺序无所谓）：

```bash
# WSL：机器人驱动
cd /home/student/unitree_project
nohup ./myenv/bin/python -u server/robot_driver.py --port 8800 --fps 5 > /tmp/robot_driver.log 2>&1 &
```

```powershell
# Windows：Agent 后端
$proj = "\\wsl.localhost\Ubuntu\home\student\unitree_project"
$env:PYTHONPATH = "$proj\go2_pylibs;$proj"
Set-Location $proj
py -3 -u -m agent_backend.main
```

然后启动前端：

```powershell
Set-Location "$env:USERPROFILE\go2_web"
npm.cmd install        # 首次
npm.cmd run dev
```

打开 <http://127.0.0.1:5173/>

> Windows PowerShell 默认禁止运行 `npm.ps1`，所以上面用 `npm.cmd`。

## 界面上的几个设计决定

**摄像头不会自动打开。** 这台机器狗的视频流和运动指令共用同一个事件循环，
取流是要花 CPU 的。所以默认关闭，点「开摄像头」才开，并且面板会明确显示
当前状态（`连接中 / 直播中 / 已停止更新 / 已断开`）。

**画面停止更新时会明说。** 机器人摄像头如果卡住，最后一帧看起来和"机器人
静止不动"完全一样。后端在无帧时会发 `stall` 控制消息，界面据此提示，而不是
把过期画面当直播展示。

**未上报的字段单独显示。** `battery`、`power_v` 本固件不在 sport-state
消息里发送。界面上它们显示为「未上报」并附原因，而不是显示 0 或空白，避免
让人以为"读取失败"。

**状态码不是错误码。** 上游字段名叫 `error_code`，实际装的是运行状态
（100 = 正常站立，1001 = 阻尼趴下，1013 = 正在调整机体高度）。界面按状态
渲染，不会把"正在站立"报成故障。

**操作手柄不经过大模型。** 手柄按钮直接调 `/robot/action`：按"前进"就是要
它走，不是要讨论走。但安全限制仍然生效（参数钳位在驱动侧执行）。

**对话里会显示工具调用过程。** 用户能看到调用了哪个工具、返回了什么。这是
区分"狗说它走了"和"狗实测走了 0.34 米"的唯一办法。

**危险动作在面板里确认。** 后端返回 `needs_confirmation` 标志，用户在对话框
里确认后，同一条请求带 `confirm_dangerous: true` 重发。确认只对那一次请求
生效，不会被记住。

**朗读是可选的，用浏览器自带 TTS。** 勾选「朗读回复」才启用，纯前端实现，
不需要额外安装任何东西。

## 排查问题

Agent 后端的日志会打印每次请求和**每次模型调用的消息序列**，序列用简写表示
配对关系：

```
chat[web] <- '往前走 0.3 米' (confirm_dangerous=False)
model call: 4 messages | S H A[call_00_] T[call_00_]
chat[web] -> 100 chars, 4 steps, 3.6s
```

* `S` system · `H` human · `A[id]` 带 tool_call 的 assistant · `T[id]` 工具结果
* 括号里是 tool_call id 的前 8 位，`A[x] T[x]` 表示配对成功

如果模型调用失败，日志会 dump 出完整的消息序列（角色、tool_call id、内容开头），
用来定位是哪一个 tool_call 没有配对。

**查看某个会话存的原始消息：**

```
GET http://127.0.0.1:8000/debug/history?session_id=web
```

**关于会话历史的一个重要事实：** `MemorySaver` 是**内存**检查点，Agent 后端一
重启，所有对话历史就清空了。这既是缺点（重启丢上下文）也是优点（重启能清掉
坏状态）。需要持久化的话，换成 `langgraph-checkpoint-sqlite` 即可。

## 已知的坑（都已修复，记录以免重犯）

**工具轮次上限踩过两次坑，值得完整记录。**

第一次：上限触发时图直接结束，最后一条 assistant 消息的 `tool_calls` 永远等不到
结果，DeepSeek 以 400 拒绝整个对话；因为状态被检查点保存，**这个会话之后每次
请求都失败**。修法是 `_repair_history`：发送前补齐缺失的结果。

第二次（更隐蔽）：上限的计数方式是**整个会话累积**的，而不是每轮。后果是会话里
累计到 7 次工具调用后，**之后每一轮都被判超限，模型再也无法调用任何工具**——
不会报错，只是变成哑巴。现在 `_tool_rounds_this_turn()` 只统计最后一条用户消息
之后的调用，上限才真正表示"单次请求内不要打转"。

**不要包装 `ToolNode`。** 我试过把 `ToolNode` 包进自定义函数里以便顺带累加计数，
结果 `tool_node.ainvoke(state)` 报 `Missing required config key 'N/A'`：LangGraph
通过节点签名注入运行时 config，手动 `ainvoke` 没有 config 可传。直接把
`ToolNode` 挂成节点，计数从消息里推导即可。

