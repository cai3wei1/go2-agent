# 视觉（vision）

机器狗怎么"看见"周围。两条互补的路径，**按需选择**，不是二选一。

```
go2_agent/vision/
├── detector.py         本地 YOLO11s，~50-80 ms/帧，离线、免费
├── deepseek_vision.py  DeepSeek 多模态，~1 s，能理解场景/读文字/回答空间问题
└── vision.py           Go2Vision：先本地，认不出才升级到多模态
```

## 为什么是两个模型而不是一个

实测（同一帧画面，实验室里有两台人形机器人和一台机械臂）：

| | 本地 YOLO | DeepSeek 多模态 |
|---|---|---|
| 耗时 | 46-80 ms | 0.9-1.5 s |
| 成本 | 0 | 消耗 token，需联网 |
| 那次实测结果 | **0 个检测**（conf>0.25） | 准确描述出机械臂、纸箱、人形机器人、距离、地面情况 |
| 原因 | COCO 只有 80 类，人形机器人/机械臂/纸箱/货架/白板都不在其中 | 开放词汇，能理解任意场景 |

**所以分工是**：

- `detect_objects` —— 回答"前面有没有人/椅子/车"。快、免费、离线，可以频繁调。
- `describe_scene(question)` —— 回答"那是什么""左边能不能过""牌子上写的什么"。慢、花钱，但能理解 YOLO 认不出的东西。
- `check_path_clear` —— 判断能否通过。**本地先跑，认不出时自动用多模态确认**，避免把"没认出来"误报成"前方通畅"。
- `read_text_in_view` —— 读画面里的文字。

**关键设计**：`YOLO 没检测到` 不等于 `前方为空`。这是这个系统最危险的失效模式，所以：
1. 升级机制默认开启（`VISION_ESCALATE_WHEN_EMPTY=true`）
2. 工具的返回文本里**明确写着这个局限**，模型会转述给用户（实测它确实会主动提醒）
3. `check_path_clear` 在无法确定时返回 `blocked: null`，**而不是 false**——null 不等于安全

## 实测的 DeepSeek 多模态事实

不要把这几条当猜测，都是打接口验过的：

- 该 key 可见的模型：`deepseek-flash`、`deepseek-v4-pro`
- **`deepseek-chat` 接受图片输入**，会路由到 `deepseek-flash`
- **`deepseek-vl` / `deepseek-vl2` 在这个 API 上不存在**，调用返回 HTTP 400
- `deepseek-reasoner` 收图但 `content` 为空（正文落在 `reasoning_content`），不适合做视觉回答

## 性能：权重和依赖**必须**放在 Windows 本地

这一条是踩出来的，很重要。Agent 跑在 Windows，但项目在 `\\wsl.localhost\...`：

| 操作 | 从 WSL 网络路径 | 从 Windows 本地 |
|---|---|---|
| `import ultralytics` | 26.2 s | 3.9 s |
| 首次推理 | 27.3 s | 2.6 s |
| 之后每次推理 | 0.03 s | 0.05 s |

原因是 9P 文件系统逐文件读取的开销。**53 秒的启动成本会落在用户的第一个问题上**（实测第一次视觉请求耗时 82.77 秒）。

所以：

- **YOLO 权重**放 `C:\Users\<你>\go2_models\yolo11s.pt`（`VISION_WEIGHTS` 指过去）
- **Python 依赖**放 `C:\Users\<你>\go2_pylibs`（启动脚本里 `PYTHONPATH` 指向它）
- Agent 启动时会**后台预热模型**，不占用用户请求（日志会打 `vision detector warmed in 4.9s`）

用 `start_agent.cmd` 启动就不会配错。

## 关于 GPU

**故意不用 GPU。** 本机是 RTX 5060（Blackwell，compute capability **sm_120**），而当前装的 `torch` 只支持到 sm_90，任何 CUDA 运算都会报：

```
CUDA error: no kernel image is available for execution on the device
```

CPU 推理只要 50-80 ms，按需调用完全够用。想用 GPU 的话需要升级到支持 sm_120 的 torch 构建（cu128 及以上）。

## 避障说明（重要）

**当前的避障不是真正的避障。** `check_path_clear` 是像素占位判断：看画面下部中央有没有大块检测框。它的根本缺陷是**只能看见能分类的物体**——而实验室里最挡路的东西（机械臂、纸箱、人形机器人）恰好都不在 COCO 里。

**正确方案是激光雷达**（L2 雷达，库里有纯 numpy 解码器可用），能给出真实测距且不依赖物体类别。这项工作还没做。

在接入雷达之前，`check_path_clear` 的返回**不应该**被当成安全保证，工具的文案里已经写明这一点。

## 用法

```python
from go2_agent.vision import Go2Vision

vision = Go2Vision(weights=r"C:\Users\Student\go2_models\yolo11s.pt",
                   api_key="...", model="deepseek-chat")
vision.load()                     # ~6 s，或让 agent 后台预热

report = vision.look(frame)                       # 检测，认不出自动升级
report = vision.look(frame, question="左边能过吗？")
verdict = vision.path_blocked(frame)              # {"blocked": bool|None, ...}
det = vision.detect_only(frame)                   # 纯本地，不联网
```

## 依赖

`ultralytics`（含 `torch` CPU 版、`opencv`）、`numpy`。WSL 和 Windows 两侧都要装——WSL 侧给独立脚本用，Windows 侧给 agent 用。
