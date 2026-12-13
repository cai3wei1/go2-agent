"""
replicacad_render.py -- 用 ReplicaCAD 的真实网格与纹理渲染相机画面。

仿真器原来的相机是 PIL 画的色块示意图（墙灰、地板米色、家具按类别上色），几何关系
对但画面是假的。这个模块把同一处公寓的真实网格、扫描纹理和点光源交给 pyrender
离屏渲染，让相机画面就是场景本身的样子。

与 2.5D 雷达世界的关系：雷达与碰撞仍用 `world.py` 的盒体（那是实时性要求的产物），
相机用完整网格。两者来自同一份资产，所以看到的和测到的是同一个地方。

坐标：ReplicaCAD 资产是 Y-up，仿真世界是 Z-up、地面 z=0，因此所有位姿都按
R_x(+90) @ pose 组合。相机本身沿自身 -z 看，所以需要一个朝向矩阵。
"""
from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
from typing import Optional

import numpy as np

# 与合成基准一致：点光源强度乘这个系数、环境光取这个值，实测过曝像素 0.3-1.6%。
EXPOSURE = 12.0
AMBIENT = 0.12

R_UP = np.array([[1.0, 0.0, 0.0, 0.0],
                 [0.0, 0.0, -1.0, 0.0],
                 [0.0, 1.0, 0.0, 0.0],
                 [0.0, 0.0, 0.0, 1.0]])


def _quat_matrix(q) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])


def camera_pose(x: float, y: float, z: float, yaw_deg: float,
                pitch_deg: float = 0.0) -> np.ndarray:
    """Camera-to-world matrix: looks along -z of its own frame."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    # Positive pitch looks UP. The simulator's own 2D renderer (camera.py:
    # u2 = -fwd*sin + up*cos) already defines +pitch that way, and the posture
    # parameters follow it (sitting_pitch_deg = +60, meaning "sit to see taller
    # things"). This backend had the sign inverted, so sitting looked 60 degrees
    # DOWN at the floor -- the exact opposite of the mechanism it exists to model.
    fwd = np.array([math.cos(yaw) * math.cos(pitch),
                    math.sin(yaw) * math.cos(pitch),
                    math.sin(pitch)])
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-9:
        right = np.array([0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up2 = np.cross(right, fwd)
    pose = np.eye(4)
    pose[:3, 0] = right
    pose[:3, 1] = up2
    pose[:3, 2] = -fwd
    pose[:3, 3] = [x, y, z]
    return pose


class Renderer:
    """One pyrender scene built from the ReplicaCAD assets, rendered offscreen."""

    def __init__(self, assets: Path, scene: str = "apt_0",
                 width: int = 640, height: int = 360, hfov_deg: float = 95.33,
                 verbose: bool = True) -> None:
        # offscreen needs a GL platform before importing pyrender's OpenGL layer
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import pyrender
        import trimesh

        self._pyrender = pyrender
        self.width = int(width)
        self.height = int(height)
        self.hfov_deg = float(hfov_deg)

        assets = Path(assets)
        stage_path = assets / "frl_apartment_stage.glb"
        cfg_path = assets / f"{scene}.scene_instance.json"
        light_path = assets / "frl_apartment_stage.lighting_config.json"
        if not stage_path.exists() or not cfg_path.exists():
            raise FileNotFoundError(
                f"ReplicaCAD assets missing under {assets} (need frl_apartment_stage.glb "
                f"and {scene}.scene_instance.json); fetch them with the benchmark's "
                f"`bench.py fetch`, or set GO2_REPLICA_ASSETS")

        self.scene = pyrender.Scene(bg_color=[0.93, 0.94, 0.96, 1.0],
                                    ambient_light=[AMBIENT] * 3)

        # ---- stage ------------------------------------------------------
        stage = trimesh.load(str(stage_path), force="scene")
        stage.apply_transform(R_UP)
        for node in stage.graph.nodes_geometry:
            tr, name = stage.graph[node]
            self.scene.add(pyrender.Mesh.from_trimesh(stage.geometry[name],
                                                      smooth=False), pose=tr)

        # ---- furniture --------------------------------------------------
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cache: dict[str, object] = {}
        placed = missing = 0
        for inst in cfg.get("object_instances", []):
            tpl = inst["template_name"]
            if tpl not in cache:
                p = assets / (tpl.split("/")[-1] + ".glb")
                if not p.exists():
                    cache[tpl] = None
                else:
                    try:
                        cache[tpl] = trimesh.load(str(p), force="mesh")
                    except Exception:  # noqa: BLE001
                        cache[tpl] = None
            mesh = cache[tpl]
            if mesh is None:
                missing += 1
                continue
            pose = R_UP @ (np.eye(4) if False else self._instance_pose(inst))
            self.scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=False), pose=pose)
            placed += 1

        # ---- lights -----------------------------------------------------
        lights = 0
        if light_path.exists():
            lcfg = json.loads(light_path.read_text(encoding="utf-8"))
            for spec in (lcfg.get("lights") or {}).values():
                if spec.get("type") != "point":
                    continue
                pos = (R_UP @ np.append(np.array(spec["position"], float), 1.0))[:3]
                lp = np.eye(4)
                lp[:3, 3] = pos
                self.scene.add(pyrender.PointLight(
                    color=np.array(spec.get("color", [1, 1, 1]), float),
                    intensity=float(spec.get("intensity", 1.0)) * EXPOSURE), pose=lp)
                lights += 1

        self.camera = pyrender.PerspectiveCamera(
            yfov=2 * math.atan(math.tan(math.radians(self.hfov_deg) / 2.0)
                               * self.height / self.width),
            aspectRatio=self.width / self.height)
        self.cam_node = self.scene.add(self.camera, pose=camera_pose(0, 0, 1, 0))
        self._renderer = pyrender.OffscreenRenderer(self.width, self.height)
        self._last_render_s = 0.0
        if verbose:
            print(f"[replicacad_render] {scene}: stage + {placed} objects "
                  f"({missing} missing), {lights} lights, {self.width}x{self.height}")

    @staticmethod
    def _instance_pose(inst) -> np.ndarray:
        m = _quat_matrix(inst["rotation"])
        m[:3, 3] = [float(v) for v in inst["translation"]]
        return m

    def render(self, x: float, y: float, yaw_deg: float, camera_height_m: float,
               pitch_deg: float = 0.0):
        """Render one frame and return a PIL RGB image."""
        import time
        from PIL import Image

        self.scene.set_pose(self.cam_node,
                            pose=camera_pose(x, y, camera_height_m, yaw_deg, pitch_deg))
        t0 = time.time()
        colour, _depth = self._renderer.render(self.scene)
        self._last_render_s = time.time() - t0
        return Image.fromarray(colour)

    def render_jpeg(self, x: float, y: float, yaw_deg: float, camera_height_m: float,
                    quality: int = 80, pitch_deg: float = 0.0) -> bytes:
        img = self.render(x, y, yaw_deg, camera_height_m, pitch_deg)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=int(quality))
        return buf.getvalue()

    @property
    def last_render_s(self) -> float:
        return self._last_render_s

    def close(self) -> None:
        try:
            self._renderer.delete()
        except Exception:  # noqa: BLE001
            pass
