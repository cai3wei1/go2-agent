"""
api.py -- the simulator's own HTTP surface, mounted only in `--sim` mode.

The control UI talks to the driver's existing endpoints and knows nothing about any
of this. These routes exist for the *simulator* app: the room designer, the god view
and the parameter panel.

## Why they live here and not in a second server

Two processes would need shared state, and shared state between a designer and a
world model is a bug factory. The world is in the driver's memory, so the routes that
edit it belong in the same process. `mount()` is the only thing the driver has to know
about, and it is called once, only when `--sim` was passed.

## The god view is deliberately separate from the control API

`/sim/god` returns the TRUE pose next to the BELIEVED one. The control UI and the
agent only ever see the believed pose -- that is the whole point of modelling gyro
bias. Keeping the truth on a different route means it cannot leak into the agent's
world by accident, which is the failure mode that would make every test meaningless.
"""
from __future__ import annotations

from typing import Any

from . import catalog
from .params import SimParams
from .seed import SceneStore, default_room
from .world import SimObject, Wall, World

SCENES = SceneStore()


def mount(app, session) -> None:
    """Attach the simulator routes to the driver's FastAPI app."""
    from fastapi import HTTPException

    def ctl():
        c = getattr(session, "ctl", None)
        if c is None or not hasattr(c, "snapshot"):
            raise HTTPException(status_code=503, detail="not in sim mode")
        return c

    def world() -> World:
        w = getattr(session, "sim_world", None)
        if w is None:
            w = default_room()
            session.sim_world = w
            if hasattr(session.ctl, "world"):
                session.ctl.world = w
                session.ctl.lidar.world = w
                w.invalidate()
        return w

    # -- the world ------------------------------------------------------

    @app.get("/sim/catalog")
    async def sim_catalog() -> dict[str, Any]:
        """The furniture palette: kinds, default sizes, colours."""
        return {"ok": True, "catalog": catalog.summary()}

    @app.get("/sim/world")
    async def sim_get_world() -> dict[str, Any]:
        w = world()
        return {"ok": True, **w.to_dict()}

    @app.put("/sim/world")
    async def sim_put_world(payload: dict[str, Any]) -> dict[str, Any]:
        """Replace the room wholesale. The designer sends its whole state.

        A wholesale replace rather than per-item edits keeps one source of truth:
        the canvas. Partial updates would need the server to track which edit landed
        first, which is how two views of the same room drift apart.
        """
        w = world()
        w.load_dict(payload)
        # Point the lidar at the new geometry and drop the stale map -- points from
        # the previous room would otherwise hang in the air as ghosts that never
        # existed.
        c = ctl()
        c.world = w
        c.lidar.world = w
        c.lidar.clear()
        return {"ok": True, "walls": len(w.walls), "objects": len(w.objects)}

    @app.post("/sim/reset")
    async def sim_reset(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Put the robot back at a known pose and clear the accumulated map."""
        from .world import Pose

        body = payload or {}
        c = ctl()
        c.true_pose = Pose(float(body.get("x", 0.0)), float(body.get("y", 0.0)),
                           float(body.get("yaw_deg", 0.0)) * 3.141592653589793 / 180.0)
        c._vx = c._vy = c._vyaw = 0.0
        c.posture = "standing"
        c.reset_belief()
        c.lidar.clear()
        for k in c.stats:
            c.stats[k] = 0
        return {"ok": True, **c.snapshot()}

    # -- parameters -----------------------------------------------------

    @app.post("/sim/refresh")
    async def sim_refresh() -> dict[str, Any]:
        """Back to a clean slate, without moving the robot.

        Clears the accumulated lidar map and the counters, and restores every
        parameter to its default. The pose is kept on purpose: when iterating on a
        room, where the robot stands is the one thing you do not want to redo.
        """
        import importlib

        c = ctl()
        defaults = SimParams()
        defaults.resolved()

        c.apply_params(defaults)
        c.reset_belief()
        c.lidar.clear()
        c.posture = "standing"
        c._vx = c._vy = c._vyaw = 0.0
        for k in c.stats:
            c.stats[k] = 0
        session.sim_params = defaults

        return {"ok": True, "params": defaults.to_dict(),
                "kept_pose": {"x": round(c.true_pose.x, 3),
                              "y": round(c.true_pose.y, 3),
                              "yaw_deg": round(c.true_pose.yaw * 57.29577951308232, 2)}}

    @app.get("/sim/params/defaults")
    async def sim_params_defaults() -> dict[str, Any]:
        """The factory values, so the UI never has to hard-code them."""
        d = SimParams()
        d.resolved()
        return {"ok": True, "params": d.to_dict()}

    @app.get("/sim/params")
    async def sim_get_params() -> dict[str, Any]:
        p = getattr(session, "sim_params", None) or SimParams()
        return {"ok": True, "params": p.to_dict()}

    @app.put("/sim/params")
    async def sim_put_params(payload: dict[str, Any]) -> dict[str, Any]:
        """Apply a parameter set live.

        The parameters that only affect future scans take effect immediately; the
        ones baked into the controller at construction (the RNG seed) are reported as
        needing a restart rather than silently ignored.
        """
        old = getattr(session, "sim_params", None) or SimParams()
        new = SimParams.from_dict(payload)
        new.resolved()
        c = ctl()

        c.apply_params(new)
        # The seed only takes effect on the next reset, because the accumulated map
        # already exists -- say so instead of pretending.
        session.sim_params = new
        return {"ok": True, "params": new.to_dict(),
                "note": ("seed 只对下一次 /sim/reset 或重启生效；"
                         "已存在的累积地图不会因为换种子而改变")}

    # -- scenes ---------------------------------------------------------

    @app.get("/sim/scenes")
    async def sim_scenes() -> dict[str, Any]:
        return {"ok": True, "scenes": SCENES.list()}

    @app.post("/sim/scenes/{name}")
    async def sim_save_scene(name: str) -> dict[str, Any]:
        path = SCENES.save(name, world())
        return {"ok": True, "name": name, "path": str(path.name)}

    @app.post("/sim/scenes/{name}/load")
    async def sim_load_scene(name: str) -> dict[str, Any]:
        try:
            w = SCENES.load(name)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"没有场景 {name!r}")
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400,
                                detail=f"场景读不出来：{type(exc).__name__}: {exc}")
        c = ctl()
        session.sim_world = w
        c.world = w
        c.lidar.world = w
        c.lidar.clear()
        return {"ok": True, "name": name, **w.to_dict()}

    @app.delete("/sim/scenes/{name}")
    async def sim_delete_scene(name: str) -> dict[str, Any]:
        if not SCENES.delete(name):
            raise HTTPException(status_code=404, detail=f"没有场景 {name!r}")
        return {"ok": True, "name": name}

    # -- god view -------------------------------------------------------

    @app.get("/sim/god")
    async def sim_god(limit: int = 1200) -> dict[str, Any]:
        """Truth, belief, counters and the cloud -- for the simulator's eyes only."""
        c = ctl()
        snap = c.snapshot()
        try:
            # The map in its own fixed frame. NOT re-derived from the current pose:
            # doing that made the whole room slide as the estimate drifted, which
            # looks exactly like repeated exposures. Only the robot moves inside this.
            pts = c.lidar.points_world()
            step = max(1, len(pts) // max(1, limit))
            sample = pts[::step][:limit]
            snap["cloud"] = [[round(float(x), 3), round(float(y), 3),
                              round(float(z), 3)] for x, y, z in sample]
            snap["cloud_total"] = int(len(pts))
            snap["cloud_frame"] = "world"
        except Exception as exc:  # noqa: BLE001
            snap["cloud"] = []
            snap["cloud_error"] = f"{type(exc).__name__}: {exc}"
        cams = getattr(c, "camera_height", None)
        snap["camera_height_m"] = round(cams(), 3) if cams else None
        return {"ok": True, **snap}
