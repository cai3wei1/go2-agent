"""01_live_probe.py -- measure what /lidar/points actually contains, live, no writes.

Stage-1 evidence for plugins/lidar_nav/DESIGN.md.  Read-only: this script only issues
HTTP GETs against the running driver/simulator on 127.0.0.1:8800.  It never sends a
command, never mutates the room, never restarts anything.

What it establishes, with numbers:

  1. the camera-side status: how many scans have been accumulated (`frames`), how many
     voxels the map holds, voxel size, decay setting;
  2. the TRUE pose vs the BELIEVED (odom) pose the body-frame conversion uses;
  3. the full accumulated map in its own world frame (/sim/god cloud) and the full
     body-frame cloud (/lidar/points), then transforms the body cloud BACK to world
     with the same formula the code uses, to prove the two agree;
  4. body-frame extents vs the extents predicted analytically from the room rectangle
     rotated by the current pose -- this is the check that separates "wrong frame"
     from "accumulated map seen from where the robot stands";
  5. how many points lie outside the room's inner rectangle, and where they are;
  6. run-to-run stability: two samples 4 s apart, compared.

Outputs (written, because importing project modules can silence stdout):
    out/01_live_probe.json   raw responses + computed statistics
    out/01_live_probe.txt    human-readable report

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/lidar_nav/probe/01_live_probe.py
"""
from __future__ import annotations

import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np

BASE = "http://127.0.0.1:8800"
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

# Room from apps/sim/seed.py:default_room(): 9 m x 6 m, walls 0.12 m thick, centred
# on the lines x=+-4.5, y=+-3.0.  So the inner faces are at +-4.44 and +-2.94.
WALL_T = 0.12
ROOM_INNER = (-4.5 + WALL_T / 2, 4.5 - WALL_T / 2, -3.0 + WALL_T / 2, 3.0 - WALL_T / 2)
ROOM_CENTER = (0.0, 0.0)
FLOOR_Z_IN_BODY = 0.30  # apps/sim/world.py


def get(path: str, timeout: float = 30.0):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def body_to_world(body: np.ndarray, t, yaw: float) -> np.ndarray:
    """p_world = t + R(yaw) p_body, z_world = z_body + FLOOR_Z_IN_BODY.

    This is the inverse of LidarSim.points_body() (apps/sim/lidar.py:318-332) and is
    the same rigid transform frame.py uses in the opposite direction.
    """
    c, s = math.cos(yaw), math.sin(yaw)
    out = np.empty_like(body)
    out[:, 0] = t[0] + body[:, 0] * c - body[:, 1] * s
    out[:, 1] = t[1] + body[:, 0] * s + body[:, 1] * c
    out[:, 2] = body[:, 2] + FLOOR_Z_IN_BODY
    return out


def world_to_body(world: np.ndarray, t, yaw: float) -> np.ndarray:
    c, s = math.cos(-yaw), math.sin(-yaw)
    d = world[:, :2] - np.asarray(t)
    out = np.empty_like(world)
    out[:, 0] = d[:, 0] * c - d[:, 1] * s
    out[:, 1] = d[:, 0] * s + d[:, 1] * c
    out[:, 2] = world[:, 2] - FLOOR_Z_IN_BODY
    return out


def ext(a: np.ndarray) -> dict:
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return {}
    return {
        axis: {
            "min": round(float(a[:, i].min()), 3),
            "max": round(float(a[:, i].max()), 3),
            "p1": round(float(np.percentile(a[:, i], 1)), 3),
            "p99": round(float(np.percentile(a[:, i], 99)), 3),
        }
        for i, axis in enumerate("xyz")
    }


def take_sample(n: int) -> dict:
    """One consistent snapshot: god view, full map, body cloud, status."""
    god = get("/sim/god?limit=200000")
    body = get(f"/lidar/points?limit={n}")
    status = get("/lidar/status")
    stamp = time.time()
    return {"at": stamp, "god": god, "body": body, "status": status}


def main() -> None:
    report: dict = {"probe": "01_live_probe", "base": BASE,
                    "room_inner": ROOM_INNER,
                    "room_outer": (-4.56, 4.56, -3.06, 3.06),
                    "taken_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    text: list[str] = []

    def say(s: str = "") -> None:
        text.append(s)

    # ---------------------------------------------------------------- setup
    report["params_lidar"] = get("/sim/params").get("params", {}).get("lidar", {})
    world = get("/sim/world")
    report["world_object_count"] = len(world.get("objects", []))
    report["world_wall_count"] = len(world.get("walls", []))
    report["world_objects"] = world.get("objects", [])

    s1 = take_sample(300000)
    time.sleep(4.0)
    s2 = take_sample(300000)
    # Keep the JSON small: the raw point arrays are already in /lidar/points and are
    # re-fetchable; only their counts belong in the report.
    for tag, snap in (("sample1_meta", s1), ("sample2_meta", s2)):
        meta = {"status": snap["status"],
                "body": {k: v for k, v in snap["body"].items() if k != "points"},
                "god": {k: v for k, v in snap["god"].items() if k != "cloud"}}
        report[tag] = meta

    god = s1["god"]
    body = np.asarray(s1["body"].get("points", []), dtype=float)
    body2 = np.asarray(s2["body"].get("points", []), dtype=float)
    true = god.get("true", {})
    odom = god.get("odom", {})
    yaw = math.radians(float(odom.get("yaw_deg", 0.0)))
    t = (float(odom.get("x", 0.0)), float(odom.get("y", 0.0)))

    report["pose"] = {"true": true, "odom": odom,
                      "yaw_error_deg": god.get("yaw_error_deg"),
                      "posture": god.get("posture")}
    report["stats"] = god.get("stats", {})
    report["lidar_status"] = god.get("lidar", {})
    report["frames_observed"] = {"s1": s1["status"].get("frames"),
                                 "s2": s2["status"].get("frames")}
    report["voxels_observed"] = {"s1": s1["status"].get("voxels"),
                                 "s2": s2["status"].get("voxels")}
    report["map_in_body"] = {"total": s1["body"].get("total"),
                             "in_band": s1["body"].get("in_band"),
                             "returned": s1["body"].get("returned"),
                             "frame": s1["body"].get("frame")}
    report["god_cloud"] = {"cloud_total": god.get("cloud_total"),
                           "cloud_frame": god.get("cloud_frame"),
                           "cloud_len": len(god.get("cloud") or [])}

    # ------------------------------------------------- 1. accumulation proof
    say("== 1. Is one /lidar/points response one scan, or the whole accumulated map? ==")
    say(f"  lidar frames scanned so far : {s1['status'].get('frames')}")
    say(f"  voxels in the accumulated map: {s1['status'].get('voxels')} "
        f"(voxel_m={s1['status'].get('voxel_m')}, decay_s={s1['status'].get('decay_s')})")
    say(f"  /lidar/points total         : {s1['body'].get('total')}  "
        f"frame field = {s1['body'].get('frame')!r}")
    say(f"  /sim/god cloud_total (world): {god.get('cloud_total')}  "
        f"frame = {god.get('cloud_frame')!r}")
    say("  A single scan produces ~2-4k voxels (measured in probe 02); the response "
        "carries the whole map, so the two totals should be far apart.")
    say()

    # ------------------------------------------------- 2. transform check
    say("== 2. Do the body cloud and the world map describe the same points? ==")
    godcloud = np.asarray(god.get("cloud") or [], dtype=float)
    if len(body) and len(godcloud):
        w_from_body = body_to_world(body, t, yaw)
        # Compare coarse 3-D occupancy of both point sets in world coordinates.
        res = 0.20
        def cells(p):
            q = np.floor(p[:, :3] / res).astype(np.int64)
            return {tuple(row) for row in q}
        c_body = cells(w_from_body)
        c_god = cells(godcloud)
        inter = len(c_body & c_god)
        report["transform_check"] = {
            "body_points": int(len(body)), "god_points": int(len(godcloud)),
            "world_from_body_cells": len(c_body), "god_cells": len(c_god),
            "cells_intersection": inter,
            "jaccard": round(inter / max(1, len(c_body | c_god)), 4),
            "body_extent": ext(body), "body_from_world_extent": ext(w_from_body),
            "god_world_extent": ext(godcloud),
        }
        say(f"  body-frame sample: {len(body)} pts, extents {ext(body)}")
        say(f"  -> world (t={t}, yaw={math.degrees(yaw):.1f} deg): "
            f"{ext(w_from_body)}")
        say(f"  /sim/god world cloud      : {len(godcloud)} pts, "
            f"extents {ext(godcloud)}")
        say(f"  0.2 m cell Jaccard between the two = "
            f"{report['transform_check']['jaccard']:.3f} "
            f"(1.0 would mean identical point sets)")
    say()

    # ------------------------------------------------- 3. room-bounds check
    say("== 3. Why do body-frame extents look bigger than the room? ==")
    x0, x1, y0, y1 = ROOM_INNER
    say(f"  room inner rectangle (world): x[{x0:.2f},{x1:.2f}] "
        f"y[{y0:.2f},{y1:.2f}]")
    say(f"  robot believed pose: x={t[0]:.3f} y={t[1]:.3f} yaw={math.degrees(yaw):.1f} deg")
    # Predicted body-frame extents of the room rectangle seen from here.
    corners = np.array([[x0, y0, 0], [x0, y1, 0], [x1, y0, 0], [x1, y1, 0],
                        [x0, y0, 1], [x1, y1, 1]], dtype=float)
    # (z irrelevant: only x/y extents predicted)
    cb = world_to_body(corners, t, yaw)
    pred = {"x": (round(float(cb[:, 0].min()), 3), round(float(cb[:, 0].max()), 3)),
            "y": (round(float(cb[:, 1].min()), 3), round(float(cb[:, 1].max()), 3))}
    report["predicted_body_extent_of_room"] = pred
    if len(body):
        obs = {"x": (round(float(body[:, 0].min()), 3),
                     round(float(body[:, 0].max()), 3)),
               "y": (round(float(body[:, 1].min()), 3),
                     round(float(body[:, 1].max()), 3))}
        report["observed_body_extent"] = obs
        say(f"  predicted body extents of the room rectangle from this pose: {pred}")
        say(f"  observed body extents                                    : {obs}")
        say("  If these match, 'outside the room' is an artefact of expressing the "
            "map in the robot's current frame, not a coordinate bug.")
    say()

    # ------------------------------------------------- 4. points outside room
    if len(body):
        w = body_to_world(body, t, yaw)
        inside_inner = ((w[:, 0] >= x0) & (w[:, 0] <= x1) &
                        (w[:, 1] >= y0) & (w[:, 1] <= y1))
        inside_outer = ((w[:, 0] >= -4.56) & (w[:, 0] <= 4.56) &
                        (w[:, 1] >= -3.06) & (w[:, 1] <= 3.06))
        outside = w[~inside_outer]
        report["outside_room"] = {
            "total": int(len(w)),
            "inside_inner_rect": int(inside_inner.sum()),
            "outside_inner_rect": int((~inside_inner).sum()),
            "outside_outer_wall": int(len(outside)),
            "outside_extent": ext(outside) if len(outside) else {},
        }
        say("== 4. Points beyond the room's inner faces (world coords) ==")
        say(f"  total reconstructed points: {len(w)}")
        say(f"  inside inner rectangle    : {int(inside_inner.sum())} "
            f"({100.0 * inside_inner.mean():.1f}%)")
        say(f"  outside inner faces       : {int((~inside_inner).sum())} "
            f"(these are the wall surfaces + noise, up to one wall half-thickness)")
        say(f"  outside the OUTER wall box: {len(outside)} "
            f"({100.0 * len(outside) / max(1, len(w)):.3f}%)")
        if len(outside):
            say(f"    their extent: {ext(outside)}")
            # A short list of specimens helps diagnose drift vs noise.
            idx = np.argsort(-np.abs(outside[:, :2]).max(axis=1))[:8]
            say("    furthest specimens (x, y, z):")
            for i in idx:
                say(f"      [{outside[i,0]:.3f}, {outside[i,1]:.3f}, "
                    f"{outside[i,2]:.3f}]")
    say()

    # ------------------------------------------------- 5. body extent detail
    if len(body):
        d = np.hypot(body[:, 0], body[:, 1])
        report["range_stats"] = {
            "min_2d": round(float(d.min()), 3),
            "p1": round(float(np.percentile(d, 1)), 3),
            "median": round(float(np.median(d)), 3),
            "p99": round(float(np.percentile(d, 99)), 3),
            "max_2d": round(float(d.max()), 3),
            "within_0.3m": int((d < 0.3).sum()),
            "within_0.5m": int((d < 0.5).sum()),
            "within_1m": int((d < 1.0).sum()),
            "within_6m": int((d < 6.0).sum()),
            "beyond_6m": int((d >= 6.0).sum()),
        }
        z = body[:, 2]
        report["z_stats"] = {
            "min": round(float(z.min()), 3), "max": round(float(z.max()), 3),
            "median": round(float(np.median(z)), 3),
            "below_-0.28": int((z < -0.28).sum()),
            "floor_band_-0.28..-0.02": int(((z >= -0.28) & (z < -0.02)).sum()),
            "obstacle_band_-0.02..0.60": int(((z >= -0.02) & (z <= 0.60)).sum()),
            "above_0.60": int((z > 0.60).sum()),
        }
        # Unique-z profile: a single scan from a level sensor array gives a few
        # horizontal sheets; the accumulated map gives a dense band.
        report["unique_z_layers"] = int(np.unique(np.round(z, 3)).size)
        say("== 5. Body-frame range and height distribution ==")
        say(f"  2-D range from robot: {report['range_stats']}")
        say(f"  z (body): {report['z_stats']}; unique z values = "
            f"{report['unique_z_layers']}")
        say(f"  voxels within the safety band -0.02..0.60 m: "
            f"{report['z_stats']['obstacle_band_-0.02..0.60']}")
    say()

    # ------------------------------------------------- 6. stability
    say("== 6. Repeated sampling 4 s apart (is the map the same object?) ==")
    report["stability"] = {
        "total_s1": s1["body"].get("total"), "total_s2": s2["body"].get("total"),
        "frames_s1": s1["status"].get("frames"),
        "frames_s2": s2["status"].get("frames"),
        "voxels_s1": s1["status"].get("voxels"),
        "voxels_s2": s2["status"].get("voxels"),
        "robot_moved": (abs(float(odom.get("x", 0)) - float(s2["god"].get("odom", {}).get("x", 0))) > 1e-6),
    }
    say(f"  map totals: {report['stability']['total_s1']} -> "
        f"{report['stability']['total_s2']}; voxel count "
        f"{report['stability']['voxels_s1']} -> {report['stability']['voxels_s2']}")
    if len(body) and len(body2):
        n = min(len(body), len(body2))
        same = np.allclose(body[:n], body2[:n], atol=1e-6)
        report["stability"]["identical_prefix"] = bool(same)
        say(f"  identical point sets (prefix {n}) = {same}")
    say()
    say(f"written at {report['taken_at']}")

    (OUT / "01_live_probe.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (OUT / "01_live_probe.txt").write_text("\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
