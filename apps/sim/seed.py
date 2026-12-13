"""
seed.py -- the default room, and where scenes and parameter sets live.

Both save into `sim/data/`, inside the simulator's own folder, with no accounts --
layouts are shared, as asked. Layout and parameters are separate files so one room can
be tried under several difficulty settings and one parameter set applied to any room.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .world import SimObject, Wall, World

DATA_DIR = Path(__file__).resolve().parent / "data"
SCENES_DIR = DATA_DIR / "scenes"
PARAMS_DIR = DATA_DIR / "params"
PARAMS_FILE = PARAMS_DIR / "default.json"


def ensure_dirs() -> None:
    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    PARAMS_DIR.mkdir(parents=True, exist_ok=True)


SCENE_ENV = "GO2_SIM_SCENE"


def replicacad_room(scene: str = "apt_0") -> World:
    """The scanned apartment, as the simulator's world.

    Kept in its own function so the choice of scene is explicit at the call site
    rather than buried in an import side effect.
    """
    from . import replicacad
    return replicacad.load_scene(scene)


def room_from_env() -> World:
    """Pick the world from GO2_SIM_SCENE: 'replicacad:apt_0' (default) or 'box'."""
    import os

    spec = (os.environ.get(SCENE_ENV) or "replicacad:apt_0").strip()
    if spec == "box":
        return _box_room()
    if spec.startswith("replicacad"):
        _, _, name = spec.partition(":")
        return replicacad_room(name or "apt_0")
    raise SystemExit(f"unknown {SCENE_ENV}={spec!r}; use 'box' or 'replicacad:apt_0'")


def default_room() -> World:
    """The world to simulate. Defaults to the scanned apartment."""
    return room_from_env()


def _box_room() -> World:
    """A small hand-built flat; kept for tests and as a known-shape fallback.

    Deliberately not empty: an empty room proves nothing about lidar or navigation.
    It has a narrow gap to squeeze through, a person standing near the far wall, and
    furniture at several heights. The north wall has a doorway opening with no door
    leaf in it.
    """
    w = World()
    # 9 m x 6 m room, walls 2.6 m high, 12 cm thick.
    w.walls = [
        Wall(-4.5, -3.0, 4.5, -3.0),      # south
        Wall(4.5, -3.0, 4.5, 3.0),        # east
        Wall(4.5, 3.0, 1.2, 3.0),         # north, east part
        Wall(-0.9, 3.0, -4.5, 3.0),       # north, west part  (gap = doorway)
        Wall(-4.5, 3.0, -4.5, -3.0),      # west
        # A partition that creates a narrow passage. Well clear of the spawn point:
        # turning needs 0.405 m of clearance in every direction, and with the wall at
        # 0.6 m any small forward move made the turn guard start refusing rotations,
        # which reads as "the robot cannot turn".
        Wall(1.8, -3.0, 1.8, 0.8),
    ]
    w.objects = [
        SimObject("sofa", -3.2, 2.3, yaw=0.0, id="sofa"),
        SimObject("table", -1.4, 1.0, yaw=0.2, id="table"),
        SimObject("chair", -1.4, 2.0, yaw=3.14, id="chair-1"),
        SimObject("chair", -2.3, 0.9, yaw=-1.57, id="chair-2"),
        SimObject("cabinet", 4.1, 0.4, yaw=-1.57, id="cabinet"),
        SimObject("fridge", 4.1, -1.6, yaw=-1.57, id="fridge"),
        SimObject("box", 2.4, -1.2, yaw=0.5, id="box"),
        SimObject("plant", -4.1, -1.9, id="plant"),
        SimObject("trash", 2.9, 1.9, id="trash"),
        # The thing to look for, standing in front of the closed door.
        SimObject("person", 0.1, 2.2, yaw=3.14, id="person"),
    ]
    w.invalidate()
    return w


# ---------------------------------------------------------------------------
# scenes
# ---------------------------------------------------------------------------

class SceneStore:
    """Named layouts, as plain JSON next to the simulator."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or SCENES_DIR)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _safe(name: str) -> str:
        keep = "".join(c for c in name if c.isalnum() or c in "-_ 中文")
        return (keep or "scene").strip().replace(" ", "_")[:60]

    def save(self, name: str, world: World) -> Path:
        path = self.root / f"{self._safe(name)}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(world.to_dict(), ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(path)
        return path

    def load(self, name: str) -> World:
        path = self.root / f"{self._safe(name)}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        w = World()
        w.load_dict(data)
        return w

    def delete(self, name: str) -> bool:
        path = self.root / f"{self._safe(name)}.json"
        if path.exists():
            path.unlink()
            return True
        return False

    def list(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.json"))
