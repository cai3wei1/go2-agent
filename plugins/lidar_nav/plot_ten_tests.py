"""plot_ten_tests.py -- render the 10 per-goal closed-loop tests (5 clean + 5 drift)
as one overview sheet and as individual map+trajectory figures.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

import bench as B
import closed_loop as CL


def draw(ax, grid, world, rec, title):
    x0, y0 = grid.origin
    w, h, res = grid.width, grid.height, grid.res
    img = np.zeros((h, w, 3), dtype=float)
    img[:, :] = (0.72, 0.72, 0.72)
    free = grid.known & ~grid.blocked
    img[free] = (1.0, 1.0, 1.0)
    infl = grid.known & grid.blocked & ~grid.occupied
    img[infl] = (0.98, 0.82, 0.80)
    img[grid.occupied] = (0.25, 0.25, 0.32)
    extent = [x0, x0 + w * res, y0, y0 + h * res]
    ax.imshow(img, origin="lower", extent=extent, interpolation="nearest")
    for wl in world.walls:
        ax.plot([wl.x1, wl.x2], [wl.y1, wl.y2], color="tab:blue", lw=1.0, alpha=0.8)
    for o in world.objects:
        for b in o.boxes():
            c, s = np.cos(b.angle), np.sin(b.angle)
            pts = []
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                lx, ly = sx * b.hx, sy * b.hy
                pts.append((b.cx + c * lx - s * ly, b.cy + s * lx + c * ly))
            ax.add_patch(Polygon(pts, closed=True, fill=False,
                                 edgecolor="tab:orange", lw=0.7, alpha=0.7))
    tr = rec.get("trace", [])
    if tr:
        ax.plot([t["x"] for t in tr], [t["y"] for t in tr], color="tab:red",
                lw=1.6, marker=".", ms=2.5, zorder=6)
        ax.plot(tr[0]["x"], tr[0]["y"], "o", color="lime", ms=6, zorder=7)
        ax.plot(tr[-1]["x"], tr[-1]["y"], "X", color="tab:red", ms=8, zorder=7)
    g = rec["goal_truth"]
    ax.plot(g[0], g[1], "*", color="crimson", ms=12, zorder=8)
    if rec.get("goal_actual") and rec["goal_actual"] != g:
        ga = rec["goal_actual"]
        ax.plot(ga[0], ga[1], "P", color="darkorange", ms=7, zorder=8)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=7.5)
    ax.tick_params(labelsize=5, length=2)
    return ax


def main():
    world, truth = B.load_truth()
    grids = {}
    rows = []
    for ds, mappath in (("clean", "data/map_clean.npz"),
                        ("drift", "data/map_drift.npz")):
        pts = np.load(HERE / mappath)["points"]
        grids[ds] = CL.make_planner(pts).grid
    fig, axes = plt.subplots(2, 5, figsize=(22, 9), dpi=110)
    for di, ds in enumerate(("clean", "drift")):
        for gi in range(5):
            jf = OUT / f"test_{ds}_goal{gi}.json"
            if not jf.exists():
                axes[di, gi].set_axis_off()
                continue
            d = json.loads(jf.read_text(encoding="utf-8"))
            rec = d["runs"][0]
            hit = "ARRIVED" if rec.get("arrival_position") else "FAIL"
            title = (f"{ds} goal{gi} {rec['goal_truth']}\n{hit} "
                     f"xy={rec.get('final_xy_err')} "
                     f"yaw={rec.get('final_yaw_err_deg')} "
                     f"dur={rec.get('duration_s')}s")
            draw(axes[di, gi], grids[ds], world, rec, title)
            rows.append({"dataset": ds, "goal_index": gi,
                         "goal": rec["goal_truth"],
                         "planned": rec.get("planned"),
                         "arrival_position": rec.get("arrival_position"),
                         "arrival_heading": rec.get("arrival_heading"),
                         "xy_err": rec.get("final_xy_err"),
                         "yaw_err": rec.get("final_yaw_err_deg"),
                         "duration_s": rec.get("duration_s"),
                         "truth_collisions": rec.get("truth_collisions"),
                         "sim_collision_events": rec.get("sim_collision_events"),
                         "replans": rec.get("replans"),
                         "replan_reasons": rec.get("replan_reasons"),
                         "segments": rec.get("segments"),
                         "angle_factor_end": (d.get("autocal", {}).get("end") or {}).get("angle_factor"),
                         "trajectory_points": len(rec.get("trace", []))})
            # individual figure
            fig1, ax1 = plt.subplots(figsize=(7.5, 5.8), dpi=120)
            draw(ax1, grids[ds], world, rec, title)
            fig1.tight_layout()
            fig1.savefig(FIG / f"test_{ds}_goal{gi}.png")
            plt.close(fig1)
    fig.suptitle("closed-loop tests: anchored map + truth geometry + actual trajectory "
                 "(each run <=30 s wall budget)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(FIG / "ten_tests_overview.png")
    plt.close(fig)
    (OUT / "ten_tests_summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", FIG / "ten_tests_overview.png")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
