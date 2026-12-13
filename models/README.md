# models/

模型权重不放进版本库。这个目录保存**下载下来的文件**，`.gitignore` 已排除
`*.pt` / `*.onnx` / `*.pth` / `*.bin` / `*.safetensors`。

## 需要什么

| 文件 | 用途 | 大小 | 谁在用 |
|---|---|---|---|
| `yolo11s.pt` | 本地目标检测（`go2_agent/vision/detector.py`） | 约 19 MB | Agent（Windows 侧） |

## 怎么拿

```bash
# 镜像可用时（国内直连 huggingface.co 通常不通）
curl -sSL -o models/yolo11s.pt \
  https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/yolo11s.pt
```

校验：文件应当是约 19 MB，且前 4 个字节是 `PK\x03\x04`（zip 魔数，PyTorch 权重
是 zip 格式）：

```bash
stat -c %s models/yolo11s.pt        # 约 19313732
head -c 4 models/yolo11s.pt | xxd   # 504b 0304
```

## 放在哪运行

**权重不要直接从这里加载。** 实测过：从 `\\wsl.localhost\...` 读这 19 MB 要
**29.7 秒**（9P 文件系统），从 Windows 本地读只要 0.1 秒。而模型在 Agent 启动时
加载一次，那 30 秒会落在第一个请求上。

所以实际部署时：

- **源码**里的这个目录：只作为"下载到这里"的约定位置
- **运行**时：把权重复制到 Windows 本地，用 `VISION_WEIGHTS` 指过去

```powershell
Copy-Item models\yolo11s.pt "$env:USERPROFILE\go2_models\yolo11s.pt"
# 然后 .env 里：VISION_WEIGHTS=C:\Users\<你>\go2_models\yolo11s.pt
```

`agent_backend/config.py` 的默认值指向 `<项目根>/models/yolo11s.pt`，所以**不设
环境变量也能跑**，只是慢。生产部署建议设。

## 为什么不用 GPU

本机是 RTX 5060（Blackwell，compute capability **sm_120**），而锁定的 torch
构建只支持到 **sm_90**，任何 CUDA 运算都会失败：

```
CUDA error: no kernel image is available for execution on the device
```

CPU 推理实测 50-80 ms/帧，按需调用完全够用。详见 `docs/RETROSPECTIVE.md`。
