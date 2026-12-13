#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
video_sender.py  （在 WSL 里运行）

一次性验证两件事：
  1) 电脑能不能同时【接收机器狗视频流】和【向机器狗发送指令】；
  2) 视频帧能不能真的解码成画面。

做法：连上狗（WebRTC 会话只能在 WSL）、把视频轨的帧解码成 RGB、编码成 JPEG，
通过 TCP 推给 Windows 侧的 win_video_player.py 用 OpenCV 显示；与此同时发出
"向前走 2 米"的指令。两条路径互不阻塞：视频推送在后台任务里跑，指令在主流程
发，这正是要验证的"同时"。

用法：
    # Windows 先启动播放器
    py -3 win_video_player.py --port 8765
    # 再在 WSL 里跑这个
    ./myenv/bin/python video_sender.py --distance 2.0

注意：狗只允许一个 WebRTC 会话，所以本脚本结束时一定要干净断开（已用 finally
保证），否则后续连接会被狗拒绝约一分钟。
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

import numpy as np

from go2_agent.go2_core import AP_ROBOT_IP, Go2Controller, Go2Target, configure_logging
from go2_agent.logging_setup import console_print, messages

log = configure_logging(name="go2.video")
say = messages(log)


# --------------------------------------------------------------------------
# 帧格式转换
# --------------------------------------------------------------------------

def frame_to_rgb(frame: Any) -> Optional[np.ndarray]:
    """把 aiortc 的 VideoFrame 转成 HxWx3 的 RGB uint8 数组。

    狗的编码是 H.264，aiortc 解码后通常是 yuv420p；但格式可能随固件变化，
    所以这里不假设，统一用 PyAV 的 reformat 归一到 rgb24 —— 对 yuv420p /
    nv12 / rgba 都成立，比手写三种分支更稳。
    """
    try:
        rgb = frame.reformat(width=frame.width, height=frame.height, format="rgb24")
        return rgb.to_ndarray(format="rgb24")
    except Exception as exc:  # noqa: BLE001
        log.debug("reformat to rgb24 failed (%s), trying direct to_ndarray", exc)
        try:
            return frame.to_ndarray(format="rgb24")
        except Exception as exc2:  # noqa: BLE001
            log.warning("cannot convert video frame: %s", exc2)
            return None


# --------------------------------------------------------------------------
# TCP 推帧
# --------------------------------------------------------------------------

class FrameSender:
    """把 JPEG 帧按 [4 字节长度][数据] 的协议推给 Windows。"""

    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self.sock: Optional[socket.socket] = None
        self.sent = 0
        self.bytes_sent = 0
        self.dropped = 0
        self.first_frame_at: Optional[float] = None
        self.parse_errors = 0

    def connect(self, timeout: float = 20.0) -> None:
        self.sock = socket.create_connection((self.host, self.port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        console_print(f"  已连上 Windows 播放器 {self.host}:{self.port}")

    def send_jpeg(self, jpeg: bytes) -> bool:
        if self.sock is None:
            return False
        try:
            self.sock.sendall(struct.pack(">I", len(jpeg)) + jpeg)
            self.sent += 1
            self.bytes_sent += len(jpeg)
            if self.first_frame_at is None:
                self.first_frame_at = time.monotonic()
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("sending frame failed: %s", exc)
            return False

    def close(self) -> None:
        if self.sock is None:
            return
        with contextlib.suppress(Exception):
            self.sock.sendall(struct.pack(">I", 0))   # 结束标记
            self.sock.shutdown(socket.SHUT_WR)
        with contextlib.suppress(Exception):
            self.sock.close()
        self.sock = None


# --------------------------------------------------------------------------
# 视频取帧
# --------------------------------------------------------------------------

async def video_pump(track: Any, sender: FrameSender, fps: float,
                     stop: asyncio.Event, encode: bool = True) -> dict:
    """持续从视频轨取帧并推送，直到 stop 被设置。

    限帧率的意义：狗推的帧率可能高于我们需要的。全速解码会占满事件循环，
    进而拖慢指令发送（已实测指令频率对狗很关键），所以这里主动丢弃多余帧。
    """
    import cv2

    interval = 1.0 / max(0.1, fps)
    stats = {"frames": 0, "converted": 0, "send_fail": 0, "last_gap": 0.0}
    next_at = time.monotonic()
    last_frame_at = 0.0

    while not stop.is_set():
        remaining = next_at - time.monotonic()
        if remaining > 0:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=remaining)
            if stop.is_set():
                break
        else:
            next_at = time.monotonic()

        try:
            frame = await asyncio.wait_for(track.recv(), timeout=2.0)
        except asyncio.TimeoutError:
            log.debug("no video frame within 2s")
            continue
        except Exception as exc:  # noqa: BLE001
            log.info("video track ended: %s: %s", type(exc).__name__, exc)
            break

        stats["frames"] += 1
        now = time.monotonic()
        if last_frame_at:
            stats["last_gap"] = max(stats["last_gap"], now - last_frame_at)
        last_frame_at = now

        if encode:
            rgb = frame_to_rgb(frame)
            if rgb is None:
                continue
            bgr = rgb[:, :, ::-1]                 # OpenCV 要 BGR
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                continue
            stats["converted"] += 1
            if not sender.send_jpeg(buf.tobytes()):
                stats["send_fail"] += 1
                break

        next_at += interval

    return stats


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------

async def main() -> int:
    ap = argparse.ArgumentParser(description="Go2 视频推送 + 同时发指令验证")
    ap.add_argument("--host", default="127.0.0.1", help="Windows 侧地址")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--distance", type=float, default=2.0, help="前进距离（米）")
    ap.add_argument("--speed", type=float, default=0.3, help="前进速度（米/秒）")
    ap.add_argument("--fps", type=float, default=3.0, help="推送给 Windows 的帧率")
    ap.add_argument("--tail", type=float, default=5.0, help="动作结束后继续看几秒")
    ap.add_argument("--no-walk", action="store_true", help="只推视频，不发动作")
    ap.add_argument("--mode", choices=["ap", "sta"], default="ap")
    ap.add_argument("--ip", default=AP_ROBOT_IP)
    args = ap.parse_args()

    sender = FrameSender(args.host, args.port)
    go2 = Go2Controller(Go2Target(mode=args.mode,
                                  ip=args.ip if args.mode == "sta" else AP_ROBOT_IP))

    say.banner("Go2 视频推送 + 指令并发送测试")
    say.bullet(f"视频推送目标 : {args.host}:{args.port}  帧率 {args.fps} fps  质量 80")
    if args.no_walk:
        say.bullet("动作         : 不发（--no-walk）")
    else:
        say.bullet(f"动作         : 向前走 {args.distance} 米（{args.speed} m/s）")

    stop = asyncio.Event()
    video_task: Optional[asyncio.Task] = None
    send_stats: dict = {}
    connected = False

    # Windows 播放器可能还没起来，等一下再连
    for attempt in range(1, 11):
        try:
            sender.connect(timeout=5.0)
            break
        except Exception as exc:  # noqa: BLE001
            if attempt == 10:
                console_print(f"  ✗ 连不上 Windows 播放器：{exc}")
                console_print("    请先在 Windows 里执行：")
                console_print(f"      py -3 win_video_player.py --port {args.port}")
                return 2
            console_print(f"  等 Windows 播放器（{attempt}/10）...")
            await asyncio.sleep(2.0)

    try:
        # 1) 注册视频回调：必须在 connect() 之前，抢在库消费掉帧之前拿到
        console_print("")
        console_print("  连接机器狗 ...")
        video_track_holder: dict[str, Any] = {}
        track_ready = asyncio.Event()

        def _on_video_track(track: Any) -> None:
            video_track_holder["track"] = track
            console_print(f"  ✓ 收到视频轨：{getattr(track, 'width', '?')}x"
                          f"{getattr(track, 'height', '?')}")
            track_ready.set()

        # 必须在 connect() 之前注册，否则库的默认处理会拿走轨道并丢弃所有帧
        go2.on_video_track(_on_video_track)

        await go2.connect(timeout=25.0, attempts=2, delay=8.0)
        connected = True
        mode_name, _ = await go2.get_motion_mode()
        console_print(f"  已连接（运动模式 {mode_name!r}，"
                      f"body_height={go2.telemetry.get('body_height')}）")

        # on_track 在握手过程中就注册了，但轨道可能稍后才到，等一下
        if not track_ready.is_set():
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(track_ready.wait(), timeout=10.0)

        track = video_track_holder.get("track")
        if track is None:
            console_print("  ✗ 没有拿到视频轨 —— 狗可能没推流。")
            return 3
        console_print("  ✓ 已取得视频轨，开始推帧")

        # 2) 后台推帧 + 主流程发指令 —— 这就是"同时"的验证
        video_task = asyncio.create_task(
            video_pump(track, sender, args.fps, stop))

        # 给播放器几秒钟画面，确认视频通路正常，再让狗走
        console_print("  先推送 3 秒画面，确认视频通路 ...")
        await asyncio.sleep(3.0)
        console_print(f"  已推送 {sender.sent} 帧到 Windows")

        if not args.no_walk and sender.sent > 0:
            say.step(f"发送指令：向前走 {args.distance} 米")
            t0 = time.monotonic()
            await go2.forward(speed=args.speed,
                              seconds=args.distance / max(0.05, args.speed))
            await go2.stop_move()
            walk_elapsed = time.monotonic() - t0
            console_print(f"  指令完成，用时 {walk_elapsed:.1f}s；"
                          f"期间累计推送 {sender.sent} 帧")

        if args.tail > 0:
            console_print(f"  动作结束，继续推流 {args.tail} 秒 ...")
            await asyncio.sleep(args.tail)

    finally:
        stop.set()
        if video_task is not None:
            try:
                send_stats = await asyncio.wait_for(video_task, timeout=5.0)
            except Exception as exc:  # noqa: BLE001
                log.warning("video pump did not finish cleanly: %s", exc)
        with contextlib.suppress(Exception):
            await go2.stop_move(quiet=True)
        if connected:
            with contextlib.suppress(Exception):
                await go2.disconnect()
        sender.close()

    say.banner("结果")
    say.bullet(f"推送给 Windows 的帧数 : {sender.sent}")
    say.bullet(f"发送字节数           : {sender.bytes_sent / 1024:.1f} KB")
    if send_stats:
        say.bullet(f"从狗收到的原始帧      : {send_stats.get('frames')}")
        say.bullet(f"成功转成 JPEG 的帧    : {send_stats.get('converted')}")
        say.bullet(f"发送失败次数          : {send_stats.get('send_fail')}")
        say.bullet(f"两帧之间最长间隔      : {send_stats.get('last_gap', 0):.2f}s")
    say.line("")
    if sender.sent > 0:
        say.bullet("结论：视频通路可用，且与指令发送同时进行成功。")
    else:
        say.bullet("结论：没有帧成功送到 Windows —— 见上方警告。")
    return 0 if sender.sent > 0 else 1


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        console_print("")
        console_print("  用户中断。")
        sys.exit(130)
