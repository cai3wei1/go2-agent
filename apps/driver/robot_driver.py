#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
robot_driver.py  （跑在 WSL 里）

常驻的机器狗驱动服务：独占 WebRTC 会话，对外提供 HTTP/WebSocket 接口。
Agent（跑在 Windows）和网页都通过它跟狗打交道，谁都不直接碰 WebRTC ——
因为狗只允许一条会话。

接口
----
  GET  /health                 服务与机器人的整体状态
  GET  /status                 遥测（电量/姿态/速度/位置/障碍距离）+ 视频状态
  GET  /actions                可用动作清单（带参数）
  POST /action                 执行动作  {"name": "...", "params": {...}}
  POST /stop                   急停（StopMove）
  POST /camera/start           打开摄像头
  POST /camera/stop            关闭摄像头
  GET  /camera/frame           取一帧 JPEG（单张，便于调试）
  WS   /ws/video               持续推 JPEG 帧（网页用这个）
  WS   /ws/status              持续推遥测
  GET  /                       浏览器测试页（看视频 + 基本状态）

设计要点（都是踩过的坑）
------------------------
1. 连接只建立一次并常驻，解决"跑一次脚本连一次、几秒就断"的问题。
2. 连不上时不做密集重试：狗的信令服务有速率限制，会回 HTTP 429。这里用长退避。
3. 视频必须在 connect() 之前注册消费者（media.register），否则库会丢帧。
4. 摄像头默认不开，收到 /camera/start 才开，避免白烧 CPU 影响指令下发。
5. 退出时释放会话，否则狗会占着会话位，导致之后所有连接失败约一分钟。

用法
----
    cd <项目根目录>
    ./myenv/bin/python apps/driver/robot_driver.py          # 默认 0.0.0.0:8765
    ./myenv/bin/python apps/driver/robot_driver.py --no-robot  # 不连狗，只测接口
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import logging
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any, Optional

# 允许从项目根目录直接运行本文件
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import HTMLResponse, Response  # noqa: E402
import uvicorn  # noqa: E402

from go2_agent.actions import ACTIONS, list_actions, run_action  # noqa: E402
from go2_agent.go2_core import (  # noqa: E402
    AP_ROBOT_IP,
    Go2Controller,
    Go2Target,
    RobotLinkLost,
    configure_logging,
)
from go2_agent import calibration as cal  # noqa: E402
from go2_agent.media import Go2Media  # noqa: E402
from go2_agent.telemetry import snapshot as telemetry_snapshot  # noqa: E402

try:
    from go2_agent.lidar import Go2Lidar  # noqa: E402
except Exception as _lidar_exc:  # noqa: BLE001
    # The lidar is optional: a missing module or a missing lz4 must not stop the
    # driver from driving the robot. Endpoints report why it is unavailable.
    Go2Lidar = None  # type: ignore[assignment]
    _LIDAR_IMPORT_ERROR = f"{type(_lidar_exc).__name__}: {_lidar_exc}"
else:
    _LIDAR_IMPORT_ERROR = None

log = configure_logging(name="go2.driver")


# --------------------------------------------------------------------------
# 机器人会话
# --------------------------------------------------------------------------

class RobotSession:
    """独占 WebRTC 会话，串行化所有访问。

    所有对狗的操作都要过 `self.lock`：动作、取帧、重连不能并发进行，否则
    同一条连接会被两个协程同时写入。这一点在网页端会有多人同时点击时尤其
    重要。
    """

    # 连不上时的退避序列（秒）。狗的信令限流会回 429，密集重试只会更糟。
    RETRY_DELAYS = [5.0, 15.0, 30.0, 60.0]

    def __init__(self, target: Go2Target, fps: float = 5.0,
                 use_robot: bool = True, sim: bool = False) -> None:
        self.target = target
        self.use_robot = use_robot
        self.sim = sim
        self.sim_world = None
        self.sim_params = None
        if sim:
            # The simulator replaces the controller and nothing else. Everything
            # above it -- actions, clamping, the turn guard, the HTTP routes -- is
            # the same code that runs against the robot.
            from apps.sim.controller import SimGo2Controller
            from apps.sim.params import SimParams
            from apps.sim.seed import default_room
            from apps.sim.world import World

            self.sim_params = SimParams.load_or_default()
            self.sim_world = default_room()
            self.ctl = SimGo2Controller(self.sim_world, self.sim_params)
            log.info("sim: controller ready (%d walls, %d objects, seed %d)",
                     len(self.sim_world.walls), len(self.sim_world.objects),
                     self.sim_params.seed)
        else:
            self.ctl = Go2Controller(target)
        self.media = Go2Media(fps=fps)
        # The lidar lives in the driver rather than the agent backend because it
        # needs the WebRTC session and `unitree_webrtc_connect`, neither of which
        # exists on the Windows side where the agent runs.
        self.lidar: Optional[Any] = None
        self.lock = asyncio.Lock()
        self.connected = False
        self.connecting = False
        self.last_error: Optional[str] = None
        self.connected_at: Optional[float] = None
        self._keepalive: Optional[asyncio.Task] = None
        self._stop = asyncio.Event()

    # -- lifecycle --------------------------------------------------------

    async def start(self) -> None:
        if self.sim:
            # There is no session to establish. The lidar loop starts inside the
            # controller's connect(), so it has to be called explicitly.
            from apps.sim.lidar_adapter import SimLidar

            await self.ctl.connect()
            self.lidar = SimLidar(self.ctl)
            await self.lidar.start()
            # Point the media layer at the renderer. Both /camera/frame and
            # /ws/video pull from the same stream, so the control UI's existing
            # video panel works against the simulator with no changes on its side.
            try:
                from apps.sim.video_source import install as _install_sim_video
                await _install_sim_video(self)
                log.info("sim: video source installed")
            except Exception as exc:  # noqa: BLE001
                # Deliberately loud. This used to be inside
                # contextlib.suppress(Exception), so a missing Pillow produced no
                # log line at all: the media layer stayed on the real
                # VideoStream, whose track never arrives in simulation, and
                # /camera/frame answered 503 "the robot has not delivered a video
                # track yet" -- blaming the robot for a missing Python package.
                log.warning(
                    "sim: video source NOT installed (%s: %s) -- /camera/frame "
                    "will report 'no track' until this is fixed",
                    type(exc).__name__, exc,
                )
            self.connected = True
            self.connected_at = time.monotonic()
            self.last_error = None
            log.info("sim: session up (no WebRTC; the robot is not involved)")
            return
        if self.use_robot:
            self._keepalive = asyncio.create_task(self._connect_forever(),
                                                  name="go2-keepalive")

    async def _connect_forever(self) -> None:
        """连上并保持；断了就按退避重连，绝不密集重试。"""
        attempt = 0
        while not self._stop.is_set():
            if self.connected:
                await asyncio.sleep(1.0)
                # 会话还活着吗？遥测停流就说明断了。
                if not self.ctl.is_alive:
                    log.warning("link looks dead (%s) -- will reconnect",
                                self.ctl.seconds_since_state)
                    self.connected = False
                else:
                    continue
            if self.connecting:
                await asyncio.sleep(0.5)
                continue

            self.connecting = True
            try:
                log.info("connecting to the robot (attempt %d) ...", attempt + 1)
                # media.register 必须在 connect 之前：库在握手期间就把视频轨
                # 交出来了，晚一步帧就被丢掉。
                self.media.register(self.ctl)
                async with self.lock:
                    await self.ctl.connect(timeout=25.0, attempts=1)
                self.connected = True
                self.connected_at = time.monotonic()
                self.last_error = None
                attempt = 0
                mode, _ = await self.ctl.get_motion_mode()
                log.info("robot connected (motion mode %r, body_height=%s)",
                         mode, self.ctl.telemetry.get("body_height"))
                # Bring the lidar up with the session. Its absence must not fail
                # the connection, so failures are logged and the endpoints then
                # report a reason instead of silence.
                if Go2Lidar is not None:
                    try:
                        self.lidar = Go2Lidar(self.ctl)
                        await self.lidar.start()
                        log.info("lidar started")
                    except Exception as exc:  # noqa: BLE001
                        self.lidar = None
                        log.warning("lidar failed to start: %s: %s",
                                    type(exc).__name__, exc)
                else:
                    log.warning("lidar module unavailable: %s", _LIDAR_IMPORT_ERROR)
            except Exception as exc:  # noqa: BLE001
                self.connected = False
                self.last_error = f"{type(exc).__name__}: {exc}"
                delay = self.RETRY_DELAYS[min(attempt, len(self.RETRY_DELAYS) - 1)]
                attempt += 1
                log.warning("connect failed (%s) -- waiting %.0fs before retrying",
                            self.last_error, delay)
                with contextlib.suppress(Exception):
                    await self.ctl.disconnect()
                await asyncio.sleep(delay)
            finally:
                self.connecting = False

    async def stop(self) -> None:
        self._stop.set()
        if self._keepalive is not None:
            self._keepalive.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._keepalive
        if self.lidar is not None:
            with contextlib.suppress(Exception):
                await self.lidar.stop()
            self.lidar = None
        with contextlib.suppress(Exception):
            await self.media.close()
        if self.use_robot:
            with contextlib.suppress(Exception):
                await self.ctl.stop_move(quiet=True)
            with contextlib.suppress(Exception):
                await self.ctl.disconnect()
        log.info("robot session closed")

    # -- queries ----------------------------------------------------------

    @property
    def link_state(self) -> str:
        if not self.use_robot:
            return "disabled"
        if self.connecting:
            return "connecting"
        if self.connected and self.ctl.is_alive:
            return "connected"
        if self.connected:
            return "stale"
        return "disconnected"

    def status(self) -> dict[str, Any]:
        raw = self.ctl.telemetry or {}
        # `raw` is the sport-state message exactly as the robot sent it. Field
        # naming and the not-published list are handled in go2_agent.telemetry,
        # so this method does not invent keys -- an earlier version added
        # `battery: None` here, which made a never-transmitted field look like a
        # field whose value was merely missing.
        # Battery, power voltage and motor temperatures come from a different
        # topic (rt/lf/lowstate) than the sport-state message, so they are
        # passed in separately rather than merged into `raw`.
        snap = telemetry_snapshot(raw, self.ctl.lowstate)
        return {
            "link": {
                "state": self.link_state,
                "robot_ip": self.target.ip if self.target.mode == "sta" else AP_ROBOT_IP,
                "connected_for_s": (round(time.monotonic() - self.connected_at, 1)
                                    if self.connected_at else None),
                "last_error": self.last_error,
                "channel_open": self.ctl.channel_open,
                "seconds_since_state": (round(self.ctl.seconds_since_state, 1)
                                        if self.ctl.seconds_since_state is not None else None),
            },
            # values: fields actually present. unavailable: fields this firmware
            # does not publish, each with the reason. status: the interpreted
            # state code (the field is named `error_code` but carries a status).
            "telemetry": snap["values"],
            "unavailable": snap["unavailable"],
            "status": snap["status"],
            "media": self.media.info(),
            "media_health": self.media.health(),
        }

    # -- actions ----------------------------------------------------------

    # Every sector matters for a rotation.
    #
    # The body turns about its centre, so all four corners sweep, and for a 90
    # degree turn those corners cover a full ring. The previous version checked
    # three sectors on one side, which was wrong in both directions: it could miss
    # an obstacle on the unchecked side, and a single close reading on the checked
    # side blocked turns that were geometrically fine.
    SECTORS = ("front", "front_right", "right", "back_right",
               "back", "back_left", "left", "front_left")

    # Body-band heights used for the obstacle scan: anything lower than the feet is a
    # floor covering, anything higher than the back is walked under.
    BAND_Z = (0.05, 1.00)

    def _pose_now(self):
        """Current (x, y, yaw) if it can be read cheaply, else None."""
        try:
            if self.sim and self.ctl is not None:
                p = self.ctl.true_pose
                return (float(p.x), float(p.y), float(p.yaw))
            snap = self.status()
            tel = snap.get("telemetry") or {}
            pos = tel.get("position") or [None, None, None]
            rpy = tel.get("rpy") or [0.0, 0.0, 0.0]
            if pos[0] is None:
                return None
            return (float(pos[0]), float(pos[1]), float(rpy[2]))
        except Exception:  # noqa: BLE001
            return None

    def surroundings(self, max_range: float = 6.0) -> dict[str, Any]:
        """Nearest obstruction distance per 45-degree sector, body frame (front=+x).

        The agent needs this to decide whether a direction is usable at all; without it
        it can only try a move and learn nothing when the move is refused.
        """
        z_lo, z_hi = self.BAND_Z
        sectors: dict[str, Any] = {k: None for k in self.SECTORS}
        source = None
        reason = None
        try:
            if self.sim and self.sim_world is not None and self.ctl is not None:
                p = self.ctl.true_pose
                sectors = dict(self.sim_world.sector_distances(
                    float(p.x), float(p.y), z_lo, z_hi, float(max_range)))
                source = "sim_geometry"
            elif self.lidar is not None:
                report, why = self.lidar.report()
                if report is None:
                    reason = why
                else:
                    sectors = {k: report.sector_distances.get(k)
                               for k in self.SECTORS}
                    source = "lidar"
            else:
                reason = "no lidar"
        except Exception as exc:  # noqa: BLE001
            reason = f"{type(exc).__name__}: {exc}"

        measured = {k: v for k, v in sectors.items() if isinstance(v, (int, float))}
        closest = min(measured.values()) if measured else None
        threshold = float(cal.BODY_DIAGONAL_M) + 0.15
        close = sorted([k for k, v in measured.items() if v < threshold],
                       key=lambda k: measured[k])

        # Ray distances alone miss obstacle corners: one pose read front=0.45 m while a
        # turn would sweep into a beanbag corner 0.38 m away. In the simulator the real
        # geometry is available, so test the actual moves instead of guessing from rays.
        step_ok: dict[str, bool] = {}
        can_turn = None
        STEP_M = 0.20
        if self.sim and self.sim_world is not None and self.ctl is not None:
            import math as _m
            try:
                p = self.ctl.true_pose
                angles = {"front": 0.0, "front_left": 45.0, "left": 90.0,
                          "back_left": 135.0, "back": 180.0, "back_right": 225.0,
                          "right": 270.0, "front_right": 315.0}
                for name, deg in angles.items():
                    a = p.yaw + _m.radians(deg)
                    nx = p.x + STEP_M * _m.cos(a)
                    ny = p.y + STEP_M * _m.sin(a)
                    step_ok[name] = self.sim_world.collides(
                        type(p)(nx, ny, p.yaw)) is None
                can_turn = self.sim_world.rotation_collides(p) is None
            except Exception as exc:  # noqa: BLE001
                reason = f"step probe failed: {exc}"

        if step_ok:
            stuck = (not any(step_ok.values())) and (can_turn is False)
        else:
            # No geometry probe available: fall back to the ray-based rule.
            stuck = len(close) >= 6

        return {
            "frame": "body (front=+x, left=+y)",
            "sectors_m": {k: (round(v, 2) if isinstance(v, (int, float)) else None)
                          for k, v in sectors.items()},
            "closest_m": (round(closest, 2) if closest is not None else None),
            "closest_dir": (min(measured, key=measured.get) if measured else None),
            "openest_dir": (max(measured, key=measured.get) if measured else None),
            "openest_m": (round(max(measured.values()), 2) if measured else None),
            "touching_m": round(threshold, 2),
            "blocked_dirs": close,
            # feasibility of an actual 0.2 m step in each direction, and of turning
            "step_ok": step_ok or None,
            "can_turn": can_turn,
            "free_step_dirs": ([k for k, v in step_ok.items() if v] if step_ok
                               else None),
            "stuck": bool(stuck),
            "source": source,
            "unavailable_reason": reason,
        }

    def turn_clearance(self, name: str, params: dict[str, Any],
                       margin: float) -> Optional[dict[str, Any]]:
        """Check the sectors a turn would sweep. None means "go ahead".

        Returns a refusal payload when a measured distance is inside the margin.
        Unmeasured sectors (None) are ignored on purpose -- see the module note
        in patch_turn_guard.py: unknown is not the same as blocked, and treating
        it as blocked would wedge the robot in open space.
        """
        if self.lidar is None:
            return None

        # How far the robot is actually rotating. A small nudge sweeps a small arc;
        # a 90 degree turn swings the corners through a full quarter and needs the
        # whole circle clear.
        if name == "spin":
            sweep_deg = abs(float(params.get("turns") or 1.0)) * 360.0
        elif name in ("turn", "turn_left", "turn_right"):
            sweep_deg = abs(float(params.get("degrees") or 90.0))
        else:
            # Not a rotation: nothing to check.
            return None
        if sweep_deg <= 0:
            return None

        report, reason = self.lidar.report()
        if report is None:
            # No usable cloud: do not block, but say so in the result.
            return None

        # Required clearance scales from the half-width (a negligible rotation only
        # has to clear the flat side) up to the half-diagonal (a quarter turn puts a
        # corner where the side was). `margin` is used as the ceiling rather than a
        # flat threshold, so the caller's configured value still caps it.
        half_w = cal.BODY_WIDTH_M / 2.0
        corner = cal.BODY_DIAGONAL_M + 0.03
        ceiling = min(margin, corner) if margin else corner
        frac = min(1.0, sweep_deg / 90.0)
        required = round(half_w + (ceiling - half_w) * frac, 3)

        hits = []
        measured: dict[str, float] = {}
        for sector in self.SECTORS:
            dist = report.sector_distances.get(sector)
            if dist is None:
                continue
            measured[sector] = dist
            if dist < required:
                hits.append({"sector": sector, "distance_m": round(dist, 2)})

        if not hits:
            return None

        worst = min(hits, key=lambda h: h["distance_m"])
        clearest = max(measured.items(), key=lambda kv: kv[1]) if measured else None
        advice = "先往障碍反方向平移一点，然后再转；或者改小转动角度。"
        if clearest:
            advice = (f"往 {clearest[0]} 方向（{clearest[1]:.2f} m，最空）先退一点，"
                      f"再转；或者改小转动角度（小角度需要的空间也小）。")
        return {
            "ok": False,
            "action": name,
            "refused": True,
            "reason": (f"转弯空间不够：{worst['sector']} 方向最近障碍 "
                       f"{worst['distance_m']:.2f} m，小于转 {sweep_deg:.0f}° 所需的 "
                       f"{required:.2f} m（机身对角线 {cal.BODY_DIAGONAL_M:.2f} m）"),
            "blocking": hits,
            "required_m": required,
            "sweep_deg": round(sweep_deg, 1),
            "clearest": ({"sector": clearest[0], "distance_m": round(clearest[1], 2)}
                         if clearest else None),
            "advice": advice,
        }

    async def do_action(self, name: str, params: dict[str, Any],
                        confirm: bool = False) -> dict[str, Any]:
        if name not in ACTIONS:
            return {"ok": False, "error": f"unknown action {name!r}",
                    "available": list_actions()}
        if not self.use_robot:
            return {"ok": False, "error": "robot is disabled (--no-robot mode)"}
        if self.link_state != "connected":
            return {"ok": False, "error": f"robot link is {self.link_state}",
                    "link": self.status()["link"]}

        params = dict(params or {})

        spec = ACTIONS[name]

        # Refuse a rotation the body would sweep into something. On by default
        # because a blind turn is the one movement that can collide without the
        # robot ever having moved forward; `allow_blind_turn` exists for callers
        # that have already checked the space themselves (and for testing).
        # Control keys are consumed here and removed: `params` is forwarded to
        # the action itself, and these are not action parameters. Leaving them in
        # made the escape hatch fail with a TypeError instead of bypassing the
        # guard -- the opposite of what it was for.
        params = dict(params or {})
        allow_blind = bool(params.pop("allow_blind_turn", False))
        margin_override = params.pop("turn_clearance_m", None)
        margin = (float(margin_override) if isinstance(margin_override, (int, float))
                  else cal.TURN_CLEARANCE_M)

        # The simulator exposes a switch for this. Without this check the
        # parameter was inert: turning it off changed nothing, which is worse than
        # not offering it at all.
        if self.sim and self.sim_params is not None:
            if not getattr(self.sim_params, "enforce_safety", True):
                allow_blind = True

        if not allow_blind:
            refusal = self.turn_clearance(name, params, margin)
            if refusal is not None:
                log.warning("turn refused: %s", refusal["reason"])
                return refusal

        async def _confirm(_spec: Any, _params: dict) -> bool:
            return confirm

        pose_before = self._pose_now()
        try:
            async with self.lock:
                result = await run_action(self.ctl, name, params, confirm=_confirm)
        except RobotLinkLost as exc:
            self.connected = False
            return {"ok": False, "error": f"link lost: {exc}"}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

        pose_after = self._pose_now()
        measured = dict(result.measured or {})
        actual_moved = None
        actual_turn = None
        if pose_before is not None and pose_after is not None:
            actual_moved = math.hypot(pose_after[0] - pose_before[0],
                                      pose_after[1] - pose_before[1])
            dyaw = (pose_after[2] - pose_before[2] + math.pi) % (2 * math.pi) - math.pi
            actual_turn = math.degrees(dyaw)
            measured["actual_distance_m"] = round(actual_moved, 3)
            measured["actual_turn_deg"] = round(actual_turn, 2)

        # Honesty: an action that was requested but did not happen must not come back
        # as success. The simulator used to answer ok=true with distance_moved=0.0,
        # which reads as "done" to every caller and hides the fact that the robot is
        # wedged against something.
        stalled = False
        stall_detail = None
        if name in ("walk_forward", "walk_backward", "strafe"):
            req = measured.get("requested_distance")
            if isinstance(req, (int, float)) and req > 0.05 and actual_moved is not None:
                if actual_moved < 0.35 * float(req):
                    stalled = True
                    stall_detail = (f"要求 {float(req):.2f} m，实际只走了 "
                                    f"{actual_moved:.2f} m")
        elif name in ("turn", "turn_left", "turn_right"):
            req_d = abs(float(params.get("degrees") or 0.0))
            if req_d >= 30.0 and actual_turn is not None:
                if abs(actual_turn) < 0.35 * req_d:
                    stalled = True
                    stall_detail = (f"要求转 {req_d:.0f}°，实际只转了 "
                                    f"{abs(actual_turn):.1f}°")

        out = {
            "ok": bool(result.ok) and not stalled,
            "action": result.action,
            "message": result.message,
            "error": result.error,
            "measured": measured,
            "elapsed": result.elapsed,
            "surroundings": self.surroundings(),
        }
        if stalled:
            out["stalled"] = True
            out["error"] = f"动作没有执行完：{stall_detail}（被挡住）"
            out["advice"] = ("先看 surroundings：朝 openest_dir 方向后退或侧移一点再试，"
                             "或者改小步长")
        return out

    async def stop_move(self) -> dict[str, Any]:
        try:
            async with self.lock:
                await self.ctl.stop_move()
            return {"ok": True}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


SESSION: Optional[RobotSession] = None


# --------------------------------------------------------------------------
# HTTP 接口
# --------------------------------------------------------------------------

app = FastAPI(title="Go2 robot driver", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # 本地开发；上线前应收紧
    allow_methods=["*"],
    allow_headers=["*"],
)


def session() -> RobotSession:
    if SESSION is None:
        raise HTTPException(status_code=503, detail="robot session not started")
    return SESSION


@app.get("/health")
async def health() -> dict[str, Any]:
    s = session()
    return {
        "ok": True,
        "link": s.link_state,
        "media": s.media.health(),
        "video_running": s.media.video_running,
        # Surfaces the mode on the endpoint every client already polls, so the
        # control UI can label itself as a simulator. Mistaking a simulated dog for
        # the real one is the one failure this arrangement must not allow.
        "sim": bool(getattr(s, "sim", False)),
    }


@app.get("/status")
async def status() -> dict[str, Any]:
    out = session().status()
    # Motion factors estimated from odometry (autocal), so a drifted factor is
    # visible instead of silently degrading every move.
    try:
        from go2_agent import autocal
        out["autocal"] = autocal.get().snapshot()
    except Exception as exc:  # noqa: BLE001
        out["autocal"] = {"error": str(exc)}
    return out


@app.post("/autocal/reset")
async def autocal_reset() -> dict[str, Any]:
    """Forget the learned factors and go back to the measured defaults."""
    from go2_agent import autocal
    ac = autocal.get()
    ac.reset()
    ac.save()
    return {"ok": True, "autocal": ac.snapshot()}


@app.get("/actions")
async def actions() -> dict[str, Any]:
    out = {}
    for name in list_actions():
        spec = ACTIONS[name]
        out[name] = {
            "description": spec.description,
            "dangerous": spec.dangerous,
            "params": spec.signature(),
        }
    return {"count": len(out), "actions": out}


@app.get("/surroundings")
async def surroundings() -> dict[str, Any]:
    """Eight body-frame sector distances plus a stuck verdict."""
    return session().surroundings()


@app.post("/action")
async def do_action(payload: dict[str, Any]) -> dict[str, Any]:
    name = payload.get("name") or payload.get("action")
    if not name:
        raise HTTPException(status_code=400, detail="body needs 'name'")
    return await session().do_action(name, payload.get("params") or {},
                                     confirm=bool(payload.get("confirm")))


@app.post("/stop")
async def stop() -> dict[str, Any]:
    return await session().stop_move()


@app.post("/camera/start")
async def camera_start(payload: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    fps = float((payload or {}).get("fps") or 5.0)
    s = session()
    await s.media.start_video(fps=fps)
    # 等第一帧，让调用方知道到底成没成
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline and s.media.latest_frame() is None:
        await asyncio.sleep(0.2)
    return {"ok": s.media.latest_frame() is not None,
            "fps": s.media.video.fps,
            **s.media.health()}


@app.post("/camera/stop")
async def camera_stop() -> dict[str, Any]:
    s = session()
    await s.media.stop_video()
    return {"ok": True, "running": s.media.video_running}


@app.get("/camera/frame")
async def camera_frame(quality: int = 80) -> Response:
    """单张 JPEG。没有画面时返回 503 而不是空图，避免调用方以为成功了。"""
    s = session()
    jpeg = s.media.latest_jpeg(quality)
    if jpeg is None:
        raise HTTPException(status_code=503,
                            detail=f"no frame available: {s.media.health()}")
    return Response(content=jpeg, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


# --------------------------------------------------------------------------
# 激光雷达
# --------------------------------------------------------------------------

def _lidar_or_503() -> Any:
    s = session()
    if Go2Lidar is None:
        raise HTTPException(status_code=503,
                            detail=f"lidar module unavailable: {_LIDAR_IMPORT_ERROR}")
    if s.lidar is None:
        raise HTTPException(status_code=503,
                            detail="lidar not running (no robot session, or it failed to start)")
    return s.lidar


@app.get("/lidar/status")
async def lidar_status() -> dict[str, Any]:
    """雷达是否在出数据，以及解码器见到了什么。

    `inner_types_seen` 记录了实际收到的数据类型，排查解码问题时要靠它 ——
    我在这上面猜错过两次。
    """
    s = session()
    if Go2Lidar is None:
        return {"available": False, "reason": _LIDAR_IMPORT_ERROR}
    if s.lidar is None:
        return {"available": False,
                "reason": "没有机器人会话，或雷达启动失败",
                "connected": s.connected}
    return {"available": True, **s.lidar.status().to_dict()}


@app.get("/lidar/obstacles")
async def lidar_obstacles(min_clearance: float = 0.6,
                          half_angle: float = 25.0) -> dict[str, Any]:
    """各方向最近障碍距离 + 能否前进。"""
    lidar = _lidar_or_503()
    report, reason = lidar.report()
    out: dict[str, Any] = {"path": lidar.path_blocked(half_angle, min_clearance)}
    if report is None:
        out["ok"] = False
        out["reason"] = reason
    else:
        out["ok"] = True
        out.update(report.to_dict())
    out["clearance"] = {
        d: lidar.clearance(d, 30.0) for d in ("front", "left", "right", "back")
    }
    return out


@app.get("/lidar/clearance")
async def lidar_clearance(direction: str = "front",
                          half_angle: float = 30.0) -> dict[str, Any]:
    """指定方向的净空。`known=false` 表示该方向没有回波，即未知，不等于通畅。"""
    lidar = _lidar_or_503()
    return lidar.clearance(direction, half_angle)


@app.get("/lidar/points")
async def lidar_points(limit: int = 400,
                       z_min: Optional[float] = None,
                       z_max: Optional[float] = None) -> dict[str, Any]:
    """一帧点云的抽样点（机体坐标系），用于可视化调试。

    `z_min` / `z_max` 是可选的**先过滤、后抽样**：默认不过滤，行为与以前完全一致。
    这个顺序很重要——累积点云里大部分点在地面以下，如果先抽样再过滤，抽样预算几乎
    全花在地面点上，剩下的可用点比不过滤还少（实测 2500 个抽样只有 518 个落在高度带内）。
    """
    lidar = _lidar_or_503()
    body = getattr(lidar, "_last_body", None)
    if body is None or len(body) == 0:
        return {"ok": False, "reason": "还没有可用的机体坐标系点云"}
    import numpy as np
    arr = np.asarray(body, dtype=float)
    total = int(len(arr))

    # Filter BEFORE sampling, so the sample budget buys drawable points.
    if z_min is not None or z_max is not None:
        mask = np.ones(len(arr), dtype=bool)
        if z_min is not None:
            mask &= arr[:, 2] >= float(z_min)
        if z_max is not None:
            mask &= arr[:, 2] <= float(z_max)
        arr = arr[mask]

    kept = int(len(arr))
    if kept == 0:
        return {"ok": True, "total": total, "in_band": 0, "returned": 0,
                "frame": "body", "points": [],
                "reason": "高度带内没有点"}
    step = max(1, kept // max(1, limit))
    sample = arr[::step][:limit]
    return {"ok": True, "total": total, "in_band": kept,
            "returned": int(len(sample)),
            "frame": "body", "points": sample.round(3).tolist()}


# --------------------------------------------------------------------------
# WebSocket：视频与遥测
# --------------------------------------------------------------------------

@app.websocket("/ws/video")
async def ws_video(ws: WebSocket) -> None:
    """持续推 JPEG 帧。二进制帧就是 JPEG，文本帧是元信息/错误。

    用"只保最新帧"的广播器，所以慢客户端会掉帧而不是积压内存 —— 延迟优先
    于完整性，这对"看现在发生了什么"是正确的取舍。
    """
    await ws.accept()
    s = session()
    sid, queue = s.media.video_broadcaster.subscribe(maxsize=2)
    log.info("video viewer connected (sid=%d, total=%d)",
             sid, s.media.video_broadcaster.subscriber_count)

    # 没开摄像头就自动打开，省得前端还要多调一次
    if not s.media.video_running:
        with contextlib.suppress(Exception):
            await s.media.start_video()

    try:
        await ws.send_text(json.dumps({
            "type": "hello",
            "media": s.media.info(),
            "health": s.media.health(),
        }, ensure_ascii=False))

        while True:
            try:
                seq, jpeg = await asyncio.wait_for(queue.get(), timeout=5.0)
            except asyncio.TimeoutError:
                # 5 秒没帧：告诉前端原因，而不是让它干等
                await ws.send_text(json.dumps({
                    "type": "stall", "health": s.media.health(),
                }, ensure_ascii=False))
                continue
            await ws.send_bytes(jpeg)
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001
        log.info("video websocket closed: %s: %s", type(exc).__name__, exc)
    finally:
        s.media.video_broadcaster.unsubscribe(sid)
        log.info("video viewer disconnected (sid=%d, total=%d)",
                 sid, s.media.video_broadcaster.subscriber_count)


@app.websocket("/ws/status")
async def ws_status(ws: WebSocket, hz: float = 2.0) -> None:
    """持续推遥测，供网页左侧参数面板使用。"""
    await ws.accept()
    s = session()
    interval = 1.0 / max(0.2, min(10.0, hz))
    try:
        while True:
            await ws.send_text(json.dumps(s.status(), ensure_ascii=False, default=str))
            await asyncio.sleep(interval)
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001
        log.info("status websocket closed: %s: %s", type(exc).__name__, exc)


# --------------------------------------------------------------------------
# 浏览器测试页
# --------------------------------------------------------------------------

TEST_PAGE = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>Go2 driver test</title>
<style>
 body{font-family:system-ui,sans-serif;margin:16px;background:#111;color:#eee}
 h2{margin:4px 0 10px;font-size:15px;color:#9cf}
 #wrap{display:flex;gap:16px;align-items:flex-start}
 #left{flex:1;min-width:0}
 #right{width:340px}
 img{width:100%;border:1px solid #333;border-radius:6px;background:#000;display:block}
 pre{background:#1b1b1b;padding:10px;border-radius:6px;font-size:12px;
     max-height:60vh;overflow:auto;white-space:pre-wrap;word-break:break-all}
 .row{display:flex;gap:8px;margin:8px 0;flex-wrap:wrap}
 button{background:#2a6;border:0;color:#fff;padding:7px 12px;border-radius:5px;
        cursor:pointer;font-size:13px}
 button.stop{background:#c33}
 button.alt{background:#357}
 #stat{font-size:12px;color:#8b8}
</style></head><body>
<h2>Go2 驱动测试页 — 视频流</h2>
<div id="wrap">
  <div id="left">
    <img id="v" alt="waiting for video...">
    <div id="stat">连接中...</div>
    <div class="row">
      <button onclick="camStart()">打开摄像头</button>
      <button class="alt" onclick="camStop()">关闭摄像头</button>
      <button class="stop" onclick="stopMove()">急停 StopMove</button>
    </div>
  </div>
  <div id="right">
    <h2>状态</h2>
    <pre id="s">-</pre>
  </div>
</div>
<script>
let lastSeq=0, frames=0, t0=0;
const img=document.getElementById('v');
const stat=document.getElementById('stat');

function connectVideo(){
  const ws=new WebSocket(`ws://${location.host}/ws/video`);
  ws.binaryType='blob';
  ws.onmessage=ev=>{
    if(typeof ev.data==='string'){ stat.textContent='meta: '+ev.data.slice(0,160); return; }
    const url=URL.createObjectURL(ev.data);
    img.onload=()=>URL.revokeObjectURL(url);
    img.src=url;
    frames++;
    if(!t0){t0=performance.now();}
    const el=(performance.now()-t0)/1000;
    stat.textContent=`已显示 ${frames} 帧，${el.toFixed(1)}s，平均 ${(frames/el).toFixed(2)} fps`;
  };
  ws.onclose=()=>{stat.textContent='视频连接已关闭，3 秒后重连...';
                  setTimeout(connectVideo,3000);};
  ws.onerror=()=>{stat.textContent='视频连接出错';};
}
function connectStatus(){
  const ws=new WebSocket(`ws://${location.host}/ws/status`);
  ws.onmessage=ev=>{document.getElementById('s').textContent=
      JSON.stringify(JSON.parse(ev.data),null,2);};
  ws.onclose=()=>setTimeout(connectStatus,3000);
}
async function camStart(){await fetch('/camera/start',{method:'POST',
  headers:{'Content-Type':'application/json'},body:'{}'});}
async function camStop(){await fetch('/camera/stop',{method:'POST'});}
async function stopMove(){await fetch('/stop',{method:'POST'});}
connectVideo(); connectStatus();
</script></body></html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return TEST_PAGE


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------

async def amain(args: argparse.Namespace) -> int:
    global SESSION

    target = Go2Target(mode=args.mode,
                       ip=args.ip if args.mode == "sta" else AP_ROBOT_IP)
    SESSION = RobotSession(target, fps=args.fps, use_robot=not args.no_robot,
                           sim=bool(getattr(args, "sim", False)))

    if getattr(args, "sim", False):
        # The simulator's own routes exist only here. The control UI keeps talking
        # to the endpoints it has always used; nothing about those changes.
        from apps.sim.api import mount as _mount_sim
        _mount_sim(app, SESSION)
        # log.info, not `say`: `say` is a local assigned further down, and using it
        # here was an UnboundLocalError that killed the process before it could even
        # print its banner -- with the traceback swallowed by configure_logging().
        log.info("  simulator   : ON  (/sim/* mounted, robot NOT used)")

    say = log.info
    say("=" * 62)
    say("  Go2 robot driver")
    say("  listening   : http://%s:%d", args.host, args.port)
    say("  test page   : http://127.0.0.1:%d/", args.port)
    say("  robot mode  : %s%s", args.mode,
        "  (DISABLED -- --no-robot)" if args.no_robot else "")
    say("  video fps   : %.1f", args.fps)
    say("=" * 62)

    await SESSION.start()

    config = uvicorn.Config(app, host=args.host, port=args.port,
                            log_level="warning", access_log=False)
    server = uvicorn.Server(config)

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    def _request_stop(*_: Any) -> None:
        log.info("shutdown requested -- releasing the robot session")
        stop_event.set()

    for signame in ("SIGINT", "SIGTERM"):
        with contextlib.suppress(Exception):
            loop.add_signal_handler(getattr(signal, signame), _request_stop)

    serve_task = asyncio.create_task(server.serve())
    await stop_event.wait()
    server.should_exit = True
    with contextlib.suppress(Exception):
        await asyncio.wait_for(serve_task, timeout=10.0)

    await SESSION.stop()
    SESSION = None
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Go2 robot driver (runs in WSL)")
    ap.add_argument("--host", default="0.0.0.0")
    # 8800, not 8765: on this machine 8765 is already taken by the Windows
    # process `baidupinyin`, and WSL2 in mirrored networking mode shares the
    # network stack with Windows -- so binding 8765 inside WSL fails with
    # EADDRINUSE even though nothing in WSL holds it.
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--mode", choices=["ap", "sta"], default="ap")
    ap.add_argument("--ip", default=AP_ROBOT_IP)
    ap.add_argument("--fps", type=float, default=5.0, help="视频取帧频率")
    ap.add_argument("--sim", action="store_true",
                    help="用仿真机器狗代替真机（不连 WebRTC，不用机器狗）")
    ap.add_argument("--no-robot", action="store_true",
                    help="不连接机器狗，只启动接口（用于前端联调）")
    args = ap.parse_args()

    try:
        return asyncio.run(amain(args))
    except KeyboardInterrupt:
        log.info("interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())
