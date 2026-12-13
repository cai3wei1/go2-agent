import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/student/go2-agent")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "plugins/lidar_nav"))
os.environ["GO2_SIM_SCENE_SCALE"] = "1.0"

from apps.sim.replicacad import load_scene          # noqa: E402
from apps.sim.lidar import LidarSim                # noqa: E402
from apps.sim.world import Pose                    # noqa: E402
from apps.sim.params import LidarParams            # noqa: E402
import random                                      # noqa: E402
import bench as B                                  # noqa: E402

t0 = time.perf_counter()
world, truth = B.load_truth()
poses, _ = B.select_poses(world, truth, max_poses=10)

sim = LidarSim(world, LidarParams(), random.Random(20260101))
FRAMES = 60          # 相当于原来 settle 10 s（5 fps × 10 s = 50 帧）
for k, _p in enumerate(poses):
    pose = _p if hasattr(_p, "x") else Pose(*_p)
    for i in range(FRAMES):
        sim.scan(pose, pose, time.time() + k + i * 0.01)

pts = np.asarray(sim.points_world())
print(f"poses={len(poses)} frames/pose={FRAMES} points={len(pts)} "
      f"elapsed={time.perf_counter()-t0:.2f}s")

out = ROOT / "plugins/lidar_nav/data/map_clean_fast.npz"
np.savez_compressed(out, points=pts)
print("saved", out)

# 也覆盖正式 map_clean.npz（与场景一致）
np.savez_compressed(ROOT / "plugins/lidar_nav/data/map_clean.npz", points=pts)
print("overwrote data/map_clean.npz")
