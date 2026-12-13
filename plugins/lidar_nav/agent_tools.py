"""
agent_tools.py -- this plugin's capabilities, exposed to the agent as tools.

The plugin was written as a research harness: benchmarks, probes, metrics. The agent
could not reach any of it. This module is the adapter: it reads the live point cloud
from the driver, runs the same perception / semantic map / traversability / planning
code the benchmarks use, and returns plain dictionaries the agent can put in a
conversation.

Everything here is synchronous and blocking on purpose (the driver answers in
milliseconds); the caller wraps it in a thread so the agent's event loop is not held.

What the agent gets, and what it does not
----------------------------------------
* `see_objects`   one scan -> detected objects with position, size and class
* `update_map`    fuse the current scan into the persistent semantic map
* `where_is`      query the map for objects of a class
* `what_is_at`    is a given point free / occupied / unknown
* `plan_to`       a path on the point-cloud traversability region, NOT executed

Planning returns a path and a reason; it never drives the robot. Execution stays with
the agent's own movement tools so that the existing safety layer keeps applying.
"""
from __future__ import annotations

import json
import math
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import perception as P            # noqa: E402
import planner as PL              # noqa: E402
import traversability as T        # noqa: E402
from semantic_map import MapConfig, SemanticMap  # noqa: E402

DRIVER_URL = os.environ.get("ROBOT_DRIVER_URL", "http://127.0.0.1:8800").rstrip("/")
INFLATION_M = 0.45          # body diagonal + margin, same as the planner default
MAX_POINTS = 60000
CONFIRM_HITS = 1            # a single scan is enough to report an object here


class DriverError(RuntimeError):
    """The driver is unreachable or answered with something unusable."""


def _get(path: str, timeout: float = 20.0) -> dict:
    url = f"{DRIVER_URL}{path}"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.URLError as exc:
        raise DriverError(f"driver unreachable at {url}: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise DriverError(f"{url}: {type(exc).__name__}: {exc}") from exc


def current_pose() -> P.Pose:
    """Odometry pose (x, y, yaw) as the robot believes it.

    The driver reports yaw as an accumulated angle (seen: 1453.6 deg), so it is
    wrapped into (-pi, pi] before anything measures a bearing against it.
    """
    data = _get("/status")
    tel = data.get("telemetry") or {}
    pos = tel.get("position") or [0.0, 0.0, 0.0]
    rpy = tel.get("rpy") or [0.0, 0.0, 0.0]
    yaw = float(rpy[2])
    yaw = (yaw + math.pi) % (2.0 * math.pi) - math.pi
    return P.Pose(float(pos[0]), float(pos[1]), yaw)


def body_points(limit: int = MAX_POINTS) -> np.ndarray:
    """The accumulated cloud, in the robot's body frame."""
    data = _get(f"/lidar/points?limit={int(limit)}")
    pts = np.asarray(data.get("points") or [], dtype=float)
    return pts.reshape(-1, 3)


class LidarService:
    """Holds the map between calls, because accumulation is the point."""

    def __init__(self) -> None:
        self.map = SemanticMap(MapConfig())
        self.map.cfg.confirm_hits = CONFIRM_HITS
        self.map.update([], now=0.0)
        self.last: dict[str, Any] = {}

    # -- one scan ------------------------------------------------------
    def _scan(self) -> tuple[np.ndarray, np.ndarray, P.Pose, list, Any]:
        pose = current_pose()
        body = body_points()
        if len(body) == 0:
            raise DriverError("no lidar returns: the simulator or the sensor is not "
                              "producing a cloud")
        world = P.body_to_world(body, pose)
        dets, diag = P.perceive_world(world, P.PerceptionConfig())
        self.last = {"points": int(len(world)), "detections": len(dets),
                     "pose": [round(pose.x, 2), round(pose.y, 2),
                              round(math.degrees(pose.yaw), 1)]}
        return body, world, pose, dets, diag

    # -- read-only views -------------------------------------------------
    def see_objects(self, max_items: int = 40) -> dict[str, Any]:
        """What is around the robot right now, as fitted boxes with a class."""
        try:
            _, _, pose, dets, diag = self._scan()
        except DriverError as exc:
            return {"ok": False, "error": str(exc)}
        rows = []
        for d in dets[:max_items]:
            b = d.box
            cx, cy = float(b.center[0]), float(b.center[1])
            length, width = float(b.size[0]), float(b.size[1])
            rows.append({
                "kind": d.kind,
                "center": [round(cx, 2), round(cy, 2)],
                "size_wh": [round(length, 2), round(width, 2)],
                "height_m": round(float(b.z1 - b.z0), 2),
                "yaw_deg": round(float(b.yaw_deg), 1),
                "points": int(d.n_points),
                "confidence": round(float(d.confidence), 2),
                "distance_m": round(math.hypot(cx - pose.x, cy - pose.y), 2),
            })
        return {"ok": True, "count": len(dets), "objects": rows,
                "robot_pose": [round(pose.x, 2), round(pose.y, 2),
                               round(math.degrees(pose.yaw), 1)],
                "walls": len(diag.wall_lines),
                "source": "lidar point cloud, fitted boxes"}

    def update_map(self) -> dict[str, Any]:
        """Fuse this scan into the persistent map and report what it now holds."""
        try:
            _, _, _, dets, diag = self._scan()
        except DriverError as exc:
            return {"ok": False, "error": str(exc)}
        self.map.update(dets, now=float(len(self.map.objects)))
        self.map.walls = [{"a": [w.a[0], w.a[1]], "b": [w.b[0], w.b[1]],
                           "angle_deg": w.angle_deg, "length_m": w.length_m}
                          for w in diag.wall_lines]
        try:
            self.map._refresh_known_bbox()
        except Exception:  # noqa: BLE001
            pass
        summary = self.map.summary()
        return {"ok": True, "added_this_scan": len(dets), "map": summary}

    def where_is(self, kind: str, max_items: int = 20) -> dict[str, Any]:
        """Objects of a class in the map (kind is a rough class, e.g. table/chair)."""
        kind = (kind or "").strip().lower()
        if not kind:
            return {"ok": False, "error": "kind is required (e.g. table, chair, box)"}
        objs = self.map.query_by_kind(kind, include_tentative=True)
        rows = [{
            "id": o.id,
            "center": [round(o.center[0], 2), round(o.center[1], 2)],
            "size_wh": [round(o.size[0], 2), round(o.size[1], 2)],
            "confirmed": bool(o.confirmed),
            "seen_count": int(o.seen_count),
        } for o in objs[:max_items]]
        return {"ok": True, "kind": kind, "count": len(objs), "objects": rows,
                "note": ("empty list means this class was not seen so far, not that "
                         "it is absent from the room")}

    def what_is_at(self, x: float, y: float) -> dict[str, Any]:
        """Free / occupied / unknown at a world point, per the current map."""
        try:
            res = self.map.query_at(float(x), float(y))
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        return {"ok": True, "at": [round(float(x), 2), round(float(y), 2)], **res}

    # -- walls ------------------------------------------------------------
    def wall_directions(self) -> list[float]:
        """World-frame wall segment angles (degrees) from the latest scan.

        Used by the visual-angle plugin as its D18 prior: the vision side cannot
        tell which of two perpendicular wall families it is looking at, and the lidar
        wall lines resolve it. Returns an empty list when nothing was detected --
        the caller must treat that as "no prior", never as "no walls".
        """
        try:
            _, _world, _pose, _dets, diag = self._scan()
        except DriverError:
            return []
        self.map.walls = [{"a": [w.a[0], w.a[1]], "b": [w.b[0], w.b[1]],
                           "angle_deg": w.angle_deg, "length_m": w.length_m}
                          for w in diag.wall_lines]
        return [float(w.angle_deg) for w in diag.wall_lines]

    # -- planning ---------------------------------------------------------
    def plan_to(self, x: float, y: float, object_kind: Optional[str] = None) -> dict:
        """Path from the robot to (x, y) on the point-cloud traversability region.

        The passable region is derived from the RAW cloud, not from the fitted boxes:
        a fitted box can under-estimate an obstacle's width, and planning on it sent
        the robot through real furniture (measured: table width -0.63 m).
        """
        try:
            _, world, pose, dets, diag = self._scan()
        except DriverError as exc:
            return {"ok": False, "error": str(exc)}
        self.map.update(dets, now=float(len(self.map.objects)))
        self.map.walls = [{"a": [w.a[0], w.a[1]], "b": [w.b[0], w.b[1]],
                           "angle_deg": w.angle_deg, "length_m": w.length_m}
                          for w in diag.wall_lines]
        try:
            self.map._refresh_known_bbox()
        except Exception:  # noqa: BLE001
            pass
        pl = PL.Planner(self.map, PL.PlannerConfig(inflation_m=INFLATION_M))
        # Known area = walls ∪ scanned cloud extent ∪ lidar sweep coverage.
        # Without the last two the agent's plan_path_to answered "unknown" for parts
        # of the room the lidar had already swept.
        try:
            arr = np.asarray(world, dtype=float)
            if arr.ndim == 2 and len(arr) >= 20 and arr.shape[1] >= 2:
                xs = np.percentile(arr[:, 0], [2.0, 98.0])
                ys = np.percentile(arr[:, 1], [2.0, 98.0])
                pl.known_extent = (float(xs[0]), float(xs[1]),
                                   float(ys[0]), float(ys[1]))
        except Exception:  # noqa: BLE001
            pass
        try:
            st = _get("/lidar/status")
            bbox = st.get("scan_bbox")
            if bbox and len(bbox) == 4:
                # Clamp the swept-area box to the cloud edge (+1 m), same rule as the
                # closed loop: the nominal 20 m range would otherwise mark the other
                # side of the walls as known walkable.
                cloud = pl.known_extent
                if cloud is not None:
                    m = 0.0
                    pl.scan_extent = (
                        max(float(bbox[0]), cloud[0] - m),
                        min(float(bbox[1]), cloud[1] + m),
                        max(float(bbox[2]), cloud[2] - m),
                        min(float(bbox[3]), cloud[3] + m),
                    )
                else:
                    pl.scan_extent = (float(bbox[0]), float(bbox[1]),
                                      float(bbox[2]), float(bbox[3]))
        except Exception:  # noqa: BLE001
            pass
        pl.build_grid()
        pl.grid = T.build_raw_grid(world, pl.grid)
        pl.set_start(pose.x, pose.y)
        try:
            if object_kind:
                res = pl.plan_to_object(str(object_kind))
            else:
                res = pl.plan_to(float(x), float(y))
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"planner: {type(exc).__name__}: {exc}"}
        out = res.to_dict()
        out["ok"] = bool(res.ok)
        if res.path:
            out["length_m"] = round(pl._path_length(res.path), 2)
        out["inflation_m"] = INFLATION_M
        out["robot_pose"] = [round(pose.x, 2), round(pose.y, 2),
                             round(math.degrees(pose.yaw), 1)]
        out["executed"] = False
        out["note"] = ("path only; drive it with the movement tools so the existing "
                       "safety checks still apply")
        return out


_SERVICE: Optional[LidarService] = None


def service() -> LidarService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = LidarService()
    return _SERVICE


def reset() -> None:
    """Forget the accumulated map (e.g. after the scene is reset)."""
    global _SERVICE
    _SERVICE = None
