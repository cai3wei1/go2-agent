"""plot_map_trajectory.py -- draw the anchored occupancy grid + truth geometry + the
actual closed-loop trajectory recorded in a closed_loop JSON run (trace field).

    myenv/bin/python plugins/lidar_nav/plot_map_trajectory.py \
        --map data/map_clean.npz --run out/traj_clean_goal0.json \
        --out figures/map_traj_clean_goal0.png
"""
from __future__ import annotations

import argparse
import json
import sys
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
import closed_loop as CL  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="data/map_clean.npz")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--raw", action="store_true",
                    help="draw the passable region derived from the RAW cloud")
    args = ap.parse_args()
    map_path = Path(args.map)
    if not map_path.is_absolute():
        map_path = HERE / map_path
    run_path = Path(args.run)
    if not run_path.is_absolute():
        run_path = HERE / run_path
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = HERE / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    world, truth = B.load_truth()
    points = np.load(map_path)["points"]
    planner = CL.make_planner(points)
    if args.raw:
        import traversability as T
        planner.grid = T.build_raw_grid(points, planner.grid)
    g = planner.grid
    x0 = g.origin[0]
    y0 = g.origin[1]
    w = g.width
    h = g.height
    res = g.res
    img = np.zeros((h, w, 3), dtype=float)
    img[:, :] = (0.72, 0.72, 0.72)                 # unknown grey
    free = g.known & ~g.blocked
    img[free] = (1.0, 1.0, 1.0)
    inflated = g.known & g.blocked & ~g.occupied
    img[inflated] = (0.98, 0.82, 0.80)
    occ = g.occupied
    img[occ] = (0.25, 0.25, 0.32)

    run = json.loads(run_path.read_text(encoding="utf-8"))
    rec = run["runs"][0]
    trace = rec.get("trace", [])
    fig, ax = plt.subplots(figsize=(9.5, 7.2), dpi=130)
    extent = [x0, x0 + w * res, y0, y0 + h * res]
    ax.imshow(img, origin="lower", extent=extent, interpolation="nearest")
    # truth geometry (audit-only, clearly labelled)
    for wl in world.walls:
        ax.plot([wl.x1, wl.x2], [wl.y1, wl.y2], color="tab:blue", lw=1.8,
                alpha=0.85, zorder=3)
    for o in world.objects:
        for b in o.boxes():
            c, s = np.cos(b.angle), np.sin(b.angle)
            pts = []
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                lx, ly = sx * b.hx, sy * b.hy
                pts.append((b.cx + c * lx - s * ly, b.cy + s * lx + c * ly))
            ax.add_patch(Polygon(pts, closed=True, fill=False,
                                 edgecolor="tab:orange", lw=1.0, alpha=0.8,
                                 zorder=3))
    # actual trajectory
    if trace:
        xs = [t["x"] for t in trace]
        ys = [t["y"] for t in trace]
        ax.plot(xs, ys, color="tab:red", lw=2.0, marker=".", ms=4, zorder=5,
                label="actual trajectory")
        ax.plot(xs[0], ys[0], "o", color="lime", ms=9, zorder=6, label="start")
        ax.annotate(f"start ({xs[0]:.2f},{ys[0]:.2f})", (xs[0], ys[0]),
                    textcoords="offset points", xytext=(6, 6), fontsize=8)
        ax.annotate(f"final ({xs[-1]:.2f},{ys[-1]:.2f})", (xs[-1], ys[-1]),
                    textcoords="offset points", xytext=(6, -12), fontsize=8,
                    color="tab:red")
        for t in trace:
            if t.get("action", "").startswith("turn"):
                ax.plot(t["x"], t["y"], "|", color="purple", ms=8, zorder=6)
            if t.get("action", "").startswith("walk"):
                ax.plot(t["x"], t["y"], ".", color="tab:red", ms=2, zorder=5)
    goal = rec["goal_truth"]
    ax.plot(goal[0], goal[1], "*", color="crimson", ms=16, zorder=7,
            label="goal (requested)")
    if rec.get("goal_actual") and rec["goal_actual"] != goal:
        ga = rec["goal_actual"]
        ax.plot(ga[0], ga[1], "P", color="darkorange", ms=10, zorder=7,
                label="goal (stand-off)")
    # replan / avoidance markers
    for e in rec.get("avoidance_events", []):
        p = e.get("end_pose")
        if p:
            ax.plot(p[0], p[1], "x", color="purple", ms=8, zorder=8)
    for e in rec.get("deadlock_recovery_events", []):
        p = e.get("pose")
        if p:
            ax.plot(p[0], p[1], "s", color="blue", ms=7, zorder=8, alpha=0.7)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    title = args.title or f"{map_path.stem} | goal {rec['goal_truth']} | " \
                          f"pos={rec.get('arrival_position')} " \
                          f"head={rec.get('arrival_heading')} " \
                          f"xy_err={rec.get('final_xy_err')} " \
                          f"dur={rec.get('duration_s')}s"
    ax.set_title(title, fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
    ax.text(0.01, 0.01,
            "white=free  pink=inflated  dark=occupied  grey=unknown\n"
            "blue=truth walls, orange=truth furniture (audit only)\n"
            "red=actual trajectory, purple |/x=turn/avoid, blue square=deadlock recovery",
            transform=ax.transAxes, fontsize=6.5, va="bottom",
            bbox=dict(fc="white", alpha=0.75, ec="0.7"))
    fig.tight_layout()
    fig.savefig(out_path)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
