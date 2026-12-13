"""bench_traversability.py -- raw-cloud passable region vs the semantic-map passable region.

Writes figures/traversability_clean.png / _drift.png and out/traversability.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import bench as B  # noqa: E402
import bench_plan as BP  # noqa: E402
import planner as PL  # noqa: E402
import traversability as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="both")
    args = ap.parse_args()
    ns = argparse.Namespace(dataset="all", settle=10.0, max_poses=10, recapture=False)
    maps, truth, world = BP.build_maps(ns)
    out = {}
    for name, (smap, align) in maps.items():
        semantic = PL.Planner(smap, PL.PlannerConfig(inflation_m=0.45))
        sg = semantic.build_grid()
        pts = np.load(HERE / f"data/map_{name}.npz")["points"]
        rg = T.build_raw_grid(pts, sg)
        sem_pass = T.passable_mask(sg)
        raw_pass = T.passable_mask(rg)
        # BFS from the fixed start over raw passable cells
        sx, sy = rg.cell_of(1.8, 1.7)
        seen = np.zeros((rg.height, rg.width), dtype=bool)
        dq = deque()
        if rg.in_bounds(sx, sy) and raw_pass[sy, sx]:
            seen[sy, sx] = True
            dq.append((sx, sy))
        while dq:
            x, y = dq.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if (rg.in_bounds(nx, ny) and raw_pass[ny, nx]
                        and not seen[ny, nx]):
                    seen[ny, nx] = True
                    dq.append((nx, ny))
        # farthest reachable cell toward the bottom-right corner (4,-2.5)
        cells = [(rg.xy_of(x, y), x, y) for y in range(rg.height)
                 for x in range(rg.width) if seen[y, x]]
        target = (4.0, -2.5)
        best = min(cells, key=lambda c: math.hypot(c[0][0] - target[0],
                                                   c[0][1] - target[1]))
        goal = best[0]
        planner = semantic
        planner.grid = rg
        res_from_start = planner.plan_to(goal[0], goal[1], start=(1.8, 1.7))
        sem_path = semantic.plan_to(goal[0], goal[1], start=(1.8, 1.7))
        out[name] = {
            "semantic": T.summarize(sg),
            "raw": T.summarize(rg),
            "semantic_passable_cells": int(sem_pass.sum()),
            "raw_passable_cells": int(raw_pass.sum()),
            "raw_cells_blocked_that_semantic_says_free": int((raw_pass == False) & sem_pass).__bool__()
            if False else int(((~raw_pass) & sem_pass).sum()),
            "reachable_raw_cells_from_start": len(cells),
            "farthest_reachable_toward_bottom_right": [round(goal[0], 3), round(goal[1], 3)],
            "raw_plan_ok": bool(res_from_start.ok),
            "raw_plan_reason": res_from_start.reason,
            "raw_path_m": (round(res_from_start.stats["path_length_m"], 3)
                           if res_from_start.ok else None),
            "semantic_plan_ok": bool(sem_path.ok),
        }
        # figure
        fig, ax = plt.subplots(figsize=(8.6, 6.4), dpi=130)
        x0, y0 = rg.origin
        img = np.zeros((rg.height, rg.width, 3), float)
        img[:, :] = (0.72, 0.72, 0.72)
        img[raw_pass] = (0.83, 0.95, 0.83)          # robot-passable
        img[rg.known & ~raw_pass] = (0.93, 0.76, 0.76)  # impassable/inflated
        img[rg.occupied] = (0.25, 0.25, 0.32)
        extent = [x0, x0 + rg.width * rg.res, y0, y0 + rg.height * rg.res]
        ax.imshow(img, origin="lower", extent=extent, interpolation="nearest")
        for wl in world.walls:
            ax.plot([wl.x1, wl.x2], [wl.y1, wl.y2], color="tab:blue", lw=1.4)
        for o in world.objects:
            for b in o.boxes():
                c, s = np.cos(b.angle), np.sin(b.angle)
                ptsb = []
                for ux, uy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    lx, ly = ux * b.hx, uy * b.hy
                    ptsb.append((b.cx + c * lx - s * ly, b.cy + s * lx + c * ly))
                ax.add_patch(Polygon(ptsb, closed=True, fill=False,
                                     edgecolor="tab:orange", lw=0.9, alpha=0.8))
        if res_from_start.ok:
            p = res_from_start.path
            ax.plot([q[0] for q in p], [q[1] for q in p], color="green",
                    lw=2.0, label="planned on raw passable region")
        ax.plot(1.8, 1.7, "o", color="lime", ms=8, label="start")
        ax.plot(goal[0], goal[1], "*", color="crimson", ms=14,
                label="farthest raw-passable bottom-right cell")
        ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.set_title(f"{name}: passable region from RAW cloud (green), "
                     f"impassable/inflated (pink), occupied (dark)", fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
        fig.tight_layout()
        fig.savefig(HERE / "figures" / f"traversability_{name}.png")
        plt.close(fig)
    (HERE / "out" / "traversability.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
