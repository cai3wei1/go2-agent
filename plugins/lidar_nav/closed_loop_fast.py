"""
closed_loop_fast.py -- 与 closed_loop.py 完全相同的算法，但动作瞬间到位，不等待。

做法：不修改 closed_loop.py，本文件在导入后给它的几个"底层原语"打补丁——

    closed_loop.get/post/put      换成内置的假驱动（不连 8800）
    closed_loop.read_pose         返回内部维护的位姿
    closed_loop.true_pose         同上
    closed_loop.time.sleep        变成空操作（只让 sleep 为空，time.time 仍是真实时间）

被替换的只有"动作执行"这一层：
    turn / walk_forward / walk_backward / strafe
        -> 立刻按命令更新内部位姿（理想执行，无加减速、无跟踪误差）
        -> 先用 world.collides() 检查，撞了就拒绝这次位移并计一次碰撞（与仿真一致）

其余全部沿用原文件：同一套 run_goal 循环、carrot 预瞄、转向门限、重规划/自救/死锁逻辑、
到达判据、地图/墙加载、真值净空统计。

用法（在放大 2 倍的场景里跑）：
    GO2_SIM_SCENE_SCALE=2.0 python closed_loop_fast.py \
        --start=4.25,1.70 --goal=-0.51,0.18 --map=data/map_2x.npz
    # 或五个目标：--goals 0,1,2,3,4（目标会按场景倍数自动缩放）

输出：out/fast_closed_loop.json（含每个目标的 trace，可直接画轨迹）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time as _time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent.parent
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

import closed_loop as CL  # noqa: E402


# ---------------------------------------------------------------------------
# fake driver state
# ---------------------------------------------------------------------------
class _State:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    collisions: int = 0
    actions: int = 0
    rejected: int = 0
    collided: bool = False   # 本轮已碰撞 -> 立即判失败


_S = _State()
_WORLD = None
_CLOUD = None
_UNKNOWN_ENDPOINTS: list[str] = []


def _pose_cls():
    return CL.P.Pose


def _set_pose(x: float, y: float, yaw: float) -> None:
    _S.x, _S.y, _S.yaw = float(x), float(y), float(yaw)


def _apply_action(name: str, params: dict) -> bool:
    """Ideal instant execution: move the pose by exactly the commanded amount."""
    if _S.collided:
        # 需求：检测到碰撞立即判失败，不再重试、不刷碰撞计数
        return False
    _S.actions += 1
    name = str(name)
    if name in ("stop", "damp", "estop", "recovery_stand", "stand_up", "sit", "lie"):
        return True
    if name in ("turn", "turn_left", "turn_right"):
        deg = float(params.get("degrees", 0.0))
        if name == "turn_left":
            deg = abs(deg)
        elif name == "turn_right":
            deg = -abs(deg)
        new_yaw = _S.yaw + math.radians(deg)
        if _WORLD is not None and _WORLD.rotation_collides(_pose_cls()(_S.x, _S.y, new_yaw)):
            _S.collisions += 1
            _S.rejected += 1
            _S.collided = True               # 立即判失败
            return False
        _S.yaw = new_yaw
        return True
    if name in ("walk_forward", "walk_backward", "strafe"):
        d = float(params.get("distance", 0.0))
        heading_yaw = _S.yaw
        if name == "walk_backward":
            d = -d
        elif name == "strafe":
            side = str(params.get("direction", "left"))
            heading_yaw = _S.yaw + (math.pi / 2 if side == "left" else -math.pi / 2)
        nx = _S.x + d * math.cos(heading_yaw)
        ny = _S.y + d * math.sin(heading_yaw)
        if _WORLD is not None and _WORLD.collides(_pose_cls()(nx, ny, _S.yaw)):
            _S.collisions += 1
            _S.rejected += 1
            _S.collided = True               # 立即判失败
            return False
        _S.x, _S.y = nx, ny
        return True
    return True


def _fake_get(path: str):
    if path.startswith("/status"):
        return {"telemetry": {"position": [_S.x, _S.y, 0.30],
                              "rpy": [0.0, 0.0, _S.yaw],
                              "body_height": 0.30, "mode": 0},
                "link": {"state": "connected"},
                "autocal": {"distance_factor": 1.0, "angle_factor": 1.0,
                            "arc_curvature_per_m": 0.0,
                            "source": "fast_mode", "fallback": False}}
    if path.startswith("/sim/god"):
        return {"true": {"x": _S.x, "y": _S.y,
                         "yaw_deg": math.degrees(_S.yaw)},
                "stats": {"collisions": _S.collisions}}
    if path.startswith("/lidar/points"):
        n = 400
        if "limit=" in path:
            try:
                n = int(path.split("limit=")[1].split("&")[0])
            except ValueError:
                pass
        pts = _CLOUD if _CLOUD is not None else np.zeros((0, 3))
        if len(pts) > n:
            idx = np.linspace(0, len(pts) - 1, n).astype(int)
            pts = pts[idx]
        return {"points": pts.tolist()}
    if path.startswith("/lidar/status"):
        return {"available": True, "running": True, "sim": True,
                "voxels": int(len(_CLOUD) if _CLOUD is not None else 0)}
    if path.startswith("/sim/params"):
        return {"params": {}}
    _UNKNOWN_ENDPOINTS.append(path)
    return {}


def _fake_post(path: str, payload: dict):
    if path.startswith("/sim/reset"):
        _S.collided = False                  # 新目标重新开始
        _set_pose(payload.get("x", _S.x), payload.get("y", _S.y),
                  math.radians(float(payload.get("yaw", math.degrees(_S.yaw)))))
        return {"ok": True}
    if path.startswith("/action"):
        ok = _apply_action(payload.get("name", ""), payload.get("params") or {})
        return {"ok": ok}
    if path.startswith("/autocal/reset"):
        return {"ok": True}
    _UNKNOWN_ENDPOINTS.append(path)
    return {"ok": True}


def _fake_put(path: str, payload: dict):
    _UNKNOWN_ENDPOINTS.append(path)
    return {"ok": True}


class _TimeProxy:
    """time.time() stays real (for durations); sleep() does nothing."""
    def __getattr__(self, item):
        return getattr(_time, item)

    @staticmethod
    def sleep(_seconds):
        return None


def install_fake_driver(world, cloud, start, yaw_deg: float) -> None:
    global _WORLD, _CLOUD
    _WORLD = world
    _CLOUD = cloud
    _set_pose(start[0], start[1], math.radians(yaw_deg))
    CL.get = _fake_get
    CL.post = _fake_post
    CL.put = _fake_put
    CL.time = _TimeProxy()
    CL.read_pose = lambda: CL.P.Pose(_S.x, _S.y, _S.yaw)
    CL.true_pose = lambda: CL.P.Pose(_S.x, _S.y, _S.yaw)


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--map", default="data/map_clean.npz")
    ap.add_argument("--goals", default="0,1,2,3,4")
    ap.add_argument("--goals-file", default="data/bench_goals.json",
                    help="goal file with start/goals; scaled by --scale")
    ap.add_argument("--start", default=None)
    ap.add_argument("--goal", default=None)
    ap.add_argument("--inflation", type=float, default=0.50)
    ap.add_argument("--carrot", type=float, default=0.30)
    ap.add_argument("--segment", type=float, default=0.30)
    ap.add_argument("--walls", default="both", choices=["truth", "manual", "both", "none"])
    ap.add_argument("--settle", type=float, default=0.0)
    ap.add_argument("--max-replans", type=int, default=None)
    args = ap.parse_args()

    os.environ["GO2_SIM_SCENE_SCALE"] = str(args.scale)
    from apps.sim.replicacad import load_scene

    world = load_scene("apt_0", verbose=False)
    spawn = (world.spawn.x, world.spawn.y)

    # scale the cloud by the same rule used for the layout
    wxs = [v for wl in world.walls for v in (wl.x1, wl.x2)]
    wys = [v for wl in world.walls for v in (wl.y1, wl.y2)]
    CX, CY = 0.5 * (min(wxs) + max(wxs)), 0.5 * (min(wys) + max(wys))
    K = float(args.scale)
    pts0 = np.load(HERE / args.map)["points"]
    cloud = pts0.copy()
    if abs(K - 1.0) > 1e-9:
        cloud[:, 0] = CX + K * (pts0[:, 0] - CX)
        cloud[:, 1] = CY + K * (pts0[:, 1] - CY)

    # if --map already is the scaled map (data/map_2x.npz) do not scale twice
    if "map_2x" in str(args.map):
        cloud = pts0.copy()

    start = spawn
    if args.start:
        sx, sy = [float(v) for v in args.start.split(",")]
        start = (sx, sy)

    # The base map handed to the original main() must be the SAME scaled cloud, or the
    # goals (already scaled) and the map end up in different frames and every plan
    # fails with no_path.
    scaled_map_path = args.map
    if abs(K - 1.0) > 1e-9 and "map_2x" not in str(args.map):
        scaled_map_path = str(CL.OUT / f"_fast_map_scale{K:g}.npz")
        np.savez_compressed(scaled_map_path, points=cloud)
        print(f"[fast] scaled map written: {scaled_map_path} ({len(cloud)} points)")

    install_fake_driver(world, cloud, start, 190.0)

    # The original module loaded the UNSCALED goal list at import time. Override its
    # module-level GOALS/START_TRUTH with the coordinates for this stretched layout
    # (same rule as the walls and objects: pos' = centre + k*(pos-centre)).
    goals_path = Path(args.goals_file)
    if not goals_path.is_absolute():
        goals_path = HERE / goals_path
    goals_raw = json.loads(goals_path.read_text(encoding="utf-8"))
    scaled_goals = [(CX + K * (float(q[0]) - CX), CY + K * (float(q[1]) - CY))
                    for q in goals_raw["goals"]]
    CL.GOALS = scaled_goals
    CL.START_TRUTH = (float(spawn[0]), float(spawn[1]))

    # hand the original main() an argv it understands; everything else is unchanged
    goals = args.goals
    if args.goal:
        goals = None
    forwarded = ["closed_loop.py", "--settle", str(args.settle),
                 "--inflation", str(args.inflation), "--walls", args.walls,
                 "--map", scaled_map_path, "--time-budget", "600",
                 "--goal-timeout", "10",
                 "--carrot", str(args.carrot), "--segment", str(args.segment),
                 "--walk-speed", "0.22", "--turn-threshold", "6"]
    if args.goal:
        # "=" form: argparse reads a value starting with '-' as another option otherwise
        forwarded += ["--start=" + str(args.start), "--goal=" + str(args.goal)]
    else:
        forwarded += ["--goals", goals]
    if args.max_replans is not None:
        forwarded += ["--max-replans", str(args.max_replans)]

    sys.argv = forwarded
    t0 = _time.time()
    CL.main()
    elapsed = round(_time.time() - t0, 2)

    # collect whatever the original wrote and repackage with the fake-driver stats
    candidates = sorted(CL.OUT.glob("closed_loop_*.json"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    payload = {"generated_at": _time.strftime("%Y-%m-%d %H:%M:%S"),
               "mode": "fast (instant actions, no waiting)",
               "scale": K, "inflation_m": args.inflation, "walls": args.walls,
               "map": args.map, "elapsed_s": elapsed,
               "fake_driver": {"actions": _S.actions, "collisions": _S.collisions,
                               "rejected_moves": _S.rejected,
                               "unknown_endpoints": sorted(set(_UNKNOWN_ENDPOINTS))},
               "source_file": (str(candidates[0]) if candidates else None)}
    if candidates:
        src = json.loads(candidates[0].read_text(encoding="utf-8"))
        payload["runs"] = src.get("runs")
        payload["summary"] = src.get("summary")
    out_path = CL.OUT / os.environ.get("FAST_OUT", "fast_closed_loop.json")
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items()
                      if k in ("elapsed_s", "fake_driver", "summary")},
                     ensure_ascii=False, indent=2))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
