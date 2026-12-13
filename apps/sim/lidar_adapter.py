"""
lidar_adapter.py -- make the simulated cloud look like `Go2Lidar` to the driver.

The driver's `/lidar/*` endpoints call `report()`, `clearance()`, `path_blocked()`
and read `_last_body`. Rather than duplicate those, this adapter answers them by
running the *real* analysis (`go2_agent.lidar.obstacles.analyse`) over the simulated
cloud.

That reuse is deliberate. `analyse` applies the height band, the robot-radius cull and
the sector arithmetic; running the same code over simulated points means the sector
distances the safety guard sees are produced identically to hardware. A separate
implementation would drift, and the guard would start refusing turns the robot makes.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

try:
    from go2_agent.lidar import obstacles as obs
except Exception as exc:  # noqa: BLE001
    obs = None
    _IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
else:
    _IMPORT_ERROR = ""

log = logging.getLogger("go2.sim.lidar")


class SimLidar:
    """A `Go2Lidar`-shaped view over the simulator's accumulated map."""

    def __init__(self, ctl) -> None:
        self.ctl = ctl
        self.started = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.started = False

    @property
    def _last_body(self):
        """Body-frame cloud. Same name the driver's `/lidar/points` reads."""
        try:
            return self.ctl.lidar.points_body(self.ctl.odom_pose())
        except Exception as exc:  # noqa: BLE001
            log.warning("sim cloud unavailable: %s", exc)
            return None

    def report(self, **kwargs: Any):
        if obs is None:
            return None, f"lidar analysis unavailable: {_IMPORT_ERROR}"
        pts = self._last_body
        if pts is None or len(pts) == 0:
            return None, "sim: no points yet"
        try:
            rep = obs.analyse(pts, frame="body", **kwargs)
        except Exception as exc:  # noqa: BLE001
            return None, f"sim: analyse failed: {type(exc).__name__}: {exc}"
        return rep, "sim"

    def clearance(self, direction: str = "front", half_angle_deg: float = 30.0):
        if obs is None:
            return {"ok": False, "known": False, "reason": _IMPORT_ERROR}
        pts = self._last_body
        if pts is None or len(pts) == 0:
            return {"ok": False, "known": False, "reason": "sim: no points"}
        return obs.clearance(pts, direction, half_angle_deg)

    def path_blocked(self, half_angle_deg: float = 25.0,
                     min_clearance_m: float = 0.6):
        if obs is None:
            return {"blocked": None, "reason": _IMPORT_ERROR}
        pts = self._last_body
        if pts is None or len(pts) == 0:
            return {"blocked": None, "reason": "sim: no points"}
        return obs.path_blocked(pts, half_angle_deg, min_clearance_m)

    def status(self):
        """Mirrors Go2Lidar.status(); `to_dict` is what the endpoint calls."""
        info = self.ctl.lidar.status()

        class _S:
            def __init__(self, d: dict[str, Any]) -> None:
                self._d = d

            def to_dict(self) -> dict[str, Any]:
                return {"available": True, "running": True, "sim": True, **self._d}

        return _S(info)
