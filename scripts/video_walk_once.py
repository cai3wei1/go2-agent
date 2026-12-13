#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
video_walk_once.py  （在 WSL 里运行）

一次连接，同时完成：
  1) 诊断视频轨到底有没有帧；
  2) 把视频帧推给 Windows 的 OpenCV 播放器；
  3) 发送"向前走 2 米"指令。

关键：attempts=1 —— 只连一次，失败立即退出，不重试。反复重试会触发狗的
信令限流（HTTP 429 "Too many requests from your IP"），越试越连不上。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import socket
import struct
import sys
import time
from typing import Any, Optional

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from go2_agent.go2_core import Go2Controller, Go2Target, configure_logging  # noqa: E402
from unitree_webrtc_connect.webrtc_video import WebRTCVideoChannel          # noqa: E402

log = configure_logging(name="go2.vw")
LINES: list[str] = []


def out(msg: str) -> None:
    LINES.append(str(msg))
    print(f"  {msg}", flush=True)


def _write() -> None:
    with open("/tmp/vw.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")


# --------------------------------------------------------------------------

class Sender:
    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = host, port
        self.sock: Optional[socket.socket] = None
        self.frames = 0
        self.bytes_sent = 0

    def connect(self, timeout: float = 10.0) -> None:
        self.sock = socket.create_connection((self.host, self.port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def send(self, jpeg: bytes) -> bool:
        if self.sock is None:
            return False
        try:
            self.sock.sendall(struct.pack(">I", len(jpeg)) + jpeg)
            self.frames += 1
            self.bytes_sent += len(jpeg)
            return True
        except Exception:  # noqa: BLE001
            return False

    def close(self) -> None:
        if self.sock is None:
            return
        with contextlib.suppress(Exception):
            self.sock.sendall(struct.pack(">I", 0))
            self.sock.shutdown(socket.SHUT_WR)
            self.sock.close()
        self.sock = None


async def pump(track: Any, sender: Sender, fps: float, stop: asyncio.Event) -> dict:
    import cv2

    stats = {"raw": 0, "converted": 0, "send_fail": 0, "first_frame_s": None,
             "max_gap": 0.0, "format": None, "size": None}
    interval = 1.0 / max(0.1, fps)
    t_start = time.monotonic()
    last = 0.0

    while not stop.is_set():
        try:
            frame = await asyncio.wait_for(track.recv(), timeout=3.0)
        except asyncio.TimeoutError:
            continue
        except Exception as exc:  # noqa: BLE001
            out(f"video track ended: {type(exc).__name__}: {exc}")
            break

        now = time.monotonic()
        stats["raw"] += 1
        if stats["first_frame_s"] is None:
            stats["first_frame_s"] = now - t_start
            stats["format"] = getattr(frame, "format", None)
            stats["size"] = f"{getattr(frame, 'width', '?')}x{getattr(frame, 'height', '?')}"
            out(f"★ 第一帧到达！耗时 {stats['first_frame_s']:.2f}s，"
                f"格式 {stats['format']}，尺寸 {stats['size']}")
        if last:
            stats["max_gap"] = max(stats["max_gap"], now - last)
        last = now

        try:
            rgb = frame.reformat(width=frame.width, height=frame.height, format="rgb24")
            arr = rgb.to_ndarray(format="rgb24")
        except Exception as exc:  # noqa: BLE001
            out(f"帧转换失败: {exc}")
            continue

        bgr = arr[:, :, ::-1]
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            continue
        stats["converted"] += 1
        if not sender.send(buf.tobytes()):
            stats["send_fail"] += 1
            break

        elapsed = time.monotonic() - now
        await asyncio.sleep(max(0.0, interval - elapsed))

    return stats


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=55900)
    ap.add_argument("--distance", type=float, default=2.0)
    ap.add_argument("--speed", type=float, default=0.3)
    ap.add_argument("--fps", type=float, default=3.0)
    ap.add_argument("--no-walk", action="store_true")
    ap.add_argument("--backward", action="store_true",
                    help="向后退而不是前进（前方空间不足时用）")
    args = ap.parse_args()

    sender = Sender(args.host, args.port)
    ctl = Go2Controller(Go2Target(mode="ap"))

    # 拿到 track 的钩子：补丁会把视频轨交给我们；on_video_track 提供消费者
    track_box: dict[str, Any] = {}
    track_ready = asyncio.Event()

    def on_track(track: Any) -> None:
        track_box["track"] = track
        out("★ 收到视频轨，开始取帧")
        track_ready.set()

    ctl.on_video_track(on_track)

    out(f"连接 Windows 播放器 {args.host}:{args.port} ...")
    try:
        sender.connect()
        out("播放器已连接")
    except Exception as exc:  # noqa: BLE001
        out(f"连不上播放器: {exc}（可加 --no-walk 跳过播放，仅诊断）")
        _write()
        return 2

    stop = asyncio.Event()
    task: Optional[asyncio.Task] = None
    stats: dict = {}
    connected = False

    try:
        out("连接机器狗（只连一次，不重试）...")
        t0 = time.monotonic()
        try:
            await ctl.connect(timeout=25.0, attempts=1)
            connected = True
        except Exception as exc:  # noqa: BLE001
            out(f"✗ 连接失败: {type(exc).__name__}: {exc}")
            out("  如果提到 429 / Too many requests，说明狗在限流，必须等它冷却。")
            _write()
            return 3

        out(f"✓ 已连接（{time.monotonic() - t0:.1f}s）")
        mode, _ = await ctl.get_motion_mode()
        out(f"运动模式 {mode!r}，body_height={ctl.telemetry.get('body_height')}")

        # 关键怀疑点：视频通道可能是默认关闭的，需要显式打开。
        # 库提供了 datachannel.switchVideoChannel(True)，它往数据通道发一条
        # type="vid" 的 "on"。先打开再等帧，否则等多久都是 0 帧。
        with contextlib.suppress(Exception):
            ctl.conn.datachannel.switchVideoChannel(True)
            out("已发送 switchVideoChannel(True)（打开视频通道）")
        await asyncio.sleep(1.0)

        # 等视频轨。补丁在轨道到达时调用 on_track；库的驱动在 setRemoteDescription
        # 期间就会取第一帧，所以这里必须等（而不是假设立刻就有）。
        out("等待视频轨 ...")
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(track_ready.wait(), timeout=10.0)

        if "track" not in track_box:
            # 兜底：直接从 peer connection 的 receiver 上找
            pc = getattr(ctl.conn, "pc", None)
            for r in list(getattr(pc, "getReceivers", lambda: [])()):
                t = getattr(r, "track", None)
                if getattr(t, "kind", None) == "video":
                    track_box["track"] = t
                    out("从 receiver 兜底找到视频轨")
                    break

        if "track" not in track_box:
            out("✗ 没有视频轨 —— 狗没有推视频流，跳过")
        else:
            out("启动取帧 + 推流任务 ...")
            task = asyncio.create_task(
                pump(track_box["track"], sender, args.fps, stop))

            out("先推 6 秒画面 ...")
            await asyncio.sleep(6.0)
            out(f"已推送 {sender.frames} 帧到 Windows")

            if sender.frames == 0:
                out("⚠ 6 秒内一帧都没推出去 —— 视频流里没有数据")

            if not args.no_walk and sender.frames > 0:
                move_word = "后退" if args.backward else "前进"
                out(f">>> 发送指令：向{move_word} {args.distance} 米")
                t1 = time.monotonic()
                seconds = args.distance / max(0.05, args.speed)
                if args.backward:
                    await ctl.backward(speed=args.speed, seconds=seconds)
                else:
                    await ctl.forward(speed=args.speed, seconds=seconds)
                await ctl.stop_move()
                out(f"指令完成，用时 {time.monotonic() - t1:.1f}s；"
                    f"期间累计推送 {sender.frames} 帧")
                out("继续推流 5 秒 ...")
                await asyncio.sleep(5.0)
            elif not args.no_walk:
                out("（没有帧，不发动作指令）")

    finally:
        stop.set()
        if task is not None:
            with contextlib.suppress(Exception):
                stats = await asyncio.wait_for(task, timeout=5.0)
        with contextlib.suppress(Exception):
            await ctl.stop_move(quiet=True)
        if connected:
            with contextlib.suppress(Exception):
                await ctl.disconnect()
            out("已断开（会话已释放）")
        sender.close()

    out("")
    out(f"结果：推送给 Windows 的帧数 = {sender.frames}，"
        f"{sender.bytes_sent / 1024:.1f} KB")
    if stats:
        out(f"从狗取到原始帧 = {stats.get('raw')}，转成 JPEG = {stats.get('converted')}，"
            f"首帧耗时 = {stats.get('first_frame_s')}s，"
            f"最长帧间隔 = {stats.get('max_gap', 0):.2f}s")
        out(f"画面格式 = {stats.get('format')}，尺寸 = {stats.get('size')}")
    _write()
    return 0 if sender.frames else 1


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        sys.exit(asyncio.run(main()))
