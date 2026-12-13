"""06_planning_feasibility.py -- occupancy grid / inflation / A* parameter check.

Chooses the planning parameters from measurements instead of taste:
  * grid resolution: the map is already a 0.05 m voxel set (probe 01), so 0.05/0.10/0.20
    are the honest candidates; finer than the sensor resolution adds nothing but cost;
  * inflation radius: from go2_agent/calibration.py BODY_DIAGONAL_M=0.405 plus a margin
    (TURN_CLEARANCE_M=0.50) vs WALK_CLEARANCE_M=0.28.  The probe reports which of these
    still lets the robot reach goals in the live room;
  * search: 8-connected A* on the inflated grid.

Also measures the latency / payload of the HTTP endpoints the plugin will call, to
size the perception loop.

Read-only GETs; output to out/06_*.txt/.json

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/lidar_nav/probe/06_planning_feasibility.py
"""
from __future__ import annotations

import heapq
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, "/home/student/go2-agent")
from go2_agent import calibration as cal  # noqa: E402

BASE = "http://127.0.0.1:8800"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

# Collision band, WORLD frame: world.collides uses body z0=-0.24, z1=+0.22, and
# world z = body z + 0.30, so the band that can actually stop the robot is 0.06..0.52.
OBS_Z = (0.05, 0.55)
GOALS = [(0.5, 1.0), (2.5, 0.5), (3.2, -2.0), (0.5, -1.0), (-3.0, -1.0)]


def get(path: str, timeout: float = 60.0):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def timed(path: str, n: int = 3):
    times, sizes = [], []
    for _ in range(n):
        t0 = time.perf_counter()
        with urllib.request.urlopen(BASE + path, timeout=120) as r:
            data = r.read()
        times.append(time.perf_counter() - t0)
        sizes.append(len(data))
    return {"path": path, "median_s": round(float(np.median(times)), 3),
            "min_s": round(float(min(times)), 3),
            "payload_bytes": int(np.median(sizes))}


def build_grid(xy: np.ndarray, res: float, pad: float = 0.6):
    x0, y0 = xy[:, 0].min() - pad, xy[:, 1].min() - pad
    W = int((xy[:, 0].max() - x0) / res) + 2
    H = int((xy[:, 1].max() - y0) / res) + 2
    occ = np.zeros((H, W), dtype=bool)
    ix = ((xy[:, 0] - x0) / res).astype(int)
    iy = ((xy[:, 1] - y0) / res).astype(int)
    occ[np.clip(iy, 0, H - 1), np.clip(ix, 0, W - 1)] = True
    dist = distance_transform_edt(~occ) * res
    return {"occ": occ, "dist": dist, "x0": x0, "y0": y0, "res": res,
            "W": W, "H": H}


def astar(grid: dict, start_xy, goal_xy, inflation: float):
    res = grid["res"]
    blocked = grid["dist"] <= inflation
    occ = grid["occ"]
    # A cell is usable if not blocked AND not occupied itself.
    usable = (~blocked) & (~occ)
    H, W = usable.shape

    def cell(xy):
        return (int((xy[1] - grid["y0"]) / res), int((xy[0] - grid["x0"]) / res))

    def nearest_usable(ij):
        if 0 <= ij[0] < H and 0 <= ij[1] < W and usable[ij]:
            return ij
        best, bd = None, 1e9
        for r in range(1, int(1.5 / res) + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    j, i = ij[0] + dy, ij[1] + dx
                    if 0 <= j < H and 0 <= i < W and usable[j, i]:
                        d = math.hypot(dy, dx)
                        if d < bd:
                            bd, best = d, (j, i)
            if best is not None:
                return best
        return None

    s = nearest_usable(cell(start_xy))
    g = nearest_usable(cell(goal_xy))
    if s is None or g is None:
        return {"ok": False, "reason": "start/goal has no usable cell"}
    gx, gy = g
    nbr = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
           (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
           (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]
    openq = [(0.0, 0.0, s)]
    came = {}
    cost = {s: 0.0}
    seen = np.zeros((H, W), dtype=bool)
    expansions = 0
    while openq:
        f, c, cur = heapq.heappop(openq)
        if seen[cur]:
            continue
        seen[cur] = True
        expansions += 1
        if cur == g:
            break
        cy, cx = cur
        for dy, dx, w in nbr:
            ny, nx = cy + dy, cx + dx
            if not (0 <= ny < H and 0 <= nx < W) or not usable[ny, nx]:
                continue
            nc = c + w
            if nc < cost.get((ny, nx), 1e18):
                cost[(ny, nx)] = nc
                h = math.hypot(ny - gy, nx - gx)
                heapq.heappush(openq, (nc + h, nc, (ny, nx)))
                came[(ny, nx)] = cur
        if expansions > 200000:
            return {"ok": False, "reason": "expansion cap"}
    if not seen[g]:
        return {"ok": False, "reason": "no path"}
    # reconstruct
    path = [g]
    while path[-1] != s:
        path.append(came[path[-1]])
    path.reverse()
    path_xy = [(grid["x0"] + (i + 0.5) * res, grid["y0"] + (j + 0.5) * res)
               for j, i in path]
    plen = 0.0
    for a, b in zip(path_xy, path_xy[1:]):
        plen += math.hypot(b[0] - a[0], b[1] - a[1])
    straight = math.hypot(goal_xy[0] - start_xy[0], goal_xy[1] - start_xy[1])
    return {"ok": True, "path_m": round(plen, 2),
            "straight_m": round(straight, 2),
            "ratio": round(plen / max(1e-6, straight), 3),
            "expansions": expansions,
            "start_used": [round(v, 2) for v in
                           (grid["x0"] + (s[1] + 0.5) * res,
                            grid["y0"] + (s[0] + 0.5) * res)],
            "goal_used": [round(v, 2) for v in
                          (grid["x0"] + (g[1] + 0.5) * res,
                           grid["y0"] + (g[0] + 0.5) * res)],
            "snap_goal_m": round(math.hypot(goal_xy[0] - (grid["x0"] + (g[1] + 0.5) * res),
                                            goal_xy[1] - (grid["y0"] + (g[0] + 0.5) * res)), 2)}


def main() -> None:
    report: dict = {"probe": "06_planning_feasibility",
                    "obs_z_world": OBS_Z,
                    "calibration": {"BODY_DIAGONAL_M": cal.BODY_DIAGONAL_M,
                                    "TURN_CLEARANCE_M": cal.TURN_CLEARANCE_M,
                                    "WALK_CLEARANCE_M": cal.WALK_CLEARANCE_M}}
    text: list[str] = []

    def say(s: str = "") -> None:
        text.append(s)

    # -- latency / payload
    say("== Endpoint latency and payload (3 samples each) ==")
    lat = [timed("/lidar/points?limit=400"),
           timed("/lidar/points?limit=300000"),
           timed("/lidar/status"),
           timed("/status"),
           timed("/sim/god?limit=300000")]
    for r in lat:
        say(f"  {r['path']:36s} median {1000*r['median_s']:7.1f} ms  "
            f"{r['payload_bytes']/1e6:6.2f} MB")
    report["latency"] = lat
    say()

    god = get("/sim/god?limit=300000")
    cloud = np.asarray(god["cloud"], dtype=float)
    odom = god["odom"]
    start = (float(odom["x"]), float(odom["y"]))
    band = cloud[(cloud[:, 2] >= OBS_Z[0]) & (cloud[:, 2] <= OBS_Z[1])]
    report["map"] = {"points": int(len(cloud)), "obstacle_band_points": int(len(band)),
                     "start": [round(start[0], 2), round(start[1], 2)]}
    say(f"== Planning inputs ==\n  map {len(cloud)} points; collision band "
        f"z in {OBS_Z} -> {len(band)} points; start {start}")

    results = []
    for res in (0.05, 0.10, 0.20):
        grid = build_grid(band[:, :2], res)
        free_frac = float((grid["dist"] > 0).mean())
        say(f"\n  grid {res:.2f} m: {grid['W']}x{grid['H']} cells, "
            f"free {100*free_frac:.1f}%")
        for inflation in (cal.WALK_CLEARANCE_M, cal.BODY_DIAGONAL_M,
                          cal.TURN_CLEARANCE_M):
            rows = []
            for gx, gy in GOALS:
                r = astar(grid, start, (gx, gy), inflation)
                r["goal"] = [gx, gy]
                rows.append(r)
            n_ok = sum(1 for r in rows if r.get("ok"))
            say(f"    inflation {inflation:.2f} m: {n_ok}/{len(rows)} goals reached")
            for r in rows:
                if r.get("ok"):
                    say(f"      goal {r['goal']}: path {r['path_m']:.2f} m "
                        f"(straight {r['straight_m']:.2f} m, ratio {r['ratio']:.2f}), "
                        f"goal snapped {r['snap_goal_m']:.2f} m")
                else:
                    say(f"      goal {r['goal']}: FAILED ({r.get('reason')})")
            results.append({"res": res, "inflation": inflation, "grid": [grid["W"],
                                                                         grid["H"]],
                            "free_frac": round(free_frac, 3), "rows": rows})
    report["planning"] = results

    # -- how much does the map itself limit this?  Compare to inflation 0 on the same map
    say("\n== Why some goals/none? (diagnostic: goals near stale smeared points) ==")
    report["note"] = ("live map is odometry-smeared (probe 01/05); a stale ghost can "
                      "block a cell that is free in truth, so this is a lower bound "
                      "on planning success for a map of this quality")
    (OUT / "06_planning_feasibility.txt").write_text("\n".join(text) + "\n",
                                                    encoding="utf-8")
    (OUT / "06_planning_feasibility.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
