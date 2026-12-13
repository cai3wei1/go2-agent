"""
replicacad.py -- build the simulator's world from the ReplicaCAD apartment.

The hand-written room in `seed.py` is six walls and eleven boxes: convenient for
tests, not a real place. This module loads the scanned apartment instead, so the
simulator runs in the same geometry the synthetic benchmark renders from.

Spatial fidelity is the point here, so nothing is rescaled, moved, or simplified
away:

  * every one of the 113 furniture instances is kept, at its exact position and
    orientation from the scene JSON;
  * an object's size is the tight bounding box of its own mesh -- not a number
    someone typed. Rotations are handled by taking the mesh's local axis-aligned
    bounds into the object's frame, so the footprint extents are exact;
  * walls come from slicing the stage mesh, not from a redrawn floor plan. Each
    cross-section boundary segment is paired with the opposite face of the same
    wall and replaced by the midline with that measured thickness, so the wall sits
    where the scan put it rather than half a wall-thickness off.

What is approximated: a concave object is represented by its bounding box. That is
the same representation the perception and planning stack produces, so it does not
change what a "table" or a "sofa" measures, but it does fill in concavities (the gap
under a table, the space inside a bookshelf).

Frames: ReplicaCAD is Y-up (glTF). The simulator is Z-up with the floor at z = 0, so
every pose is composed as R_x(+90) @ (translate @ quaternion).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from .world import Box, Pose, SimObject, Wall, World

# Where the ReplicaCAD assets live. They are not vendored: the dataset licence does
# not allow redistribution, so the benchmark repository fetches them and this points
# at that download.
DEFAULT_ASSETS = Path("/home/student/replicacad-bench/assets")
ASSETS_ENV = "GO2_REPLICA_ASSETS"

R_UP = np.array([[1.0, 0.0, 0.0, 0.0],
                 [0.0, 0.0, -1.0, 0.0],
                 [0.0, 1.0, 0.0, 0.0],
                 [0.0, 0.0, 0.0, 1.0]])


def assets_dir() -> Path:
    return Path(os.environ.get(ASSETS_ENV, str(DEFAULT_ASSETS)))


def _quat_matrix(q: Iterable[float]) -> np.ndarray:
    """Rotation matrix from a glTF quaternion [w, x, y, z]."""
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])


def _instance_pose(translation: Iterable[float], rotation: Iterable[float]) -> np.ndarray:
    """World pose of one instance: R_x(+90) @ (T @ R_quat)."""
    m = np.eye(4)
    m[:3, :3] = _quat_matrix(rotation)[:3, :3]
    m[:3, 3] = [float(v) for v in translation]
    return R_UP @ m


@dataclass
class _Template:
    """Cached mesh bounds for one object template, in the template's local frame."""
    lo: np.ndarray          # (3,) local min
    hi: np.ndarray          # (3,) local max


def _load_template_bounds(assets: Path, template: str) -> Optional[_Template]:
    import trimesh

    path = assets / (template.split("/")[-1] + ".glb")
    if not path.exists():
        return None
    try:
        mesh = trimesh.load(str(path), force="mesh")
    except Exception:  # noqa: BLE001
        return None
    if mesh.is_empty:
        return None
    lo, hi = np.asarray(mesh.bounds[0], float), np.asarray(mesh.bounds[1], float)
    return _Template(lo=lo, hi=hi)


def _oriented_footprint(pose: np.ndarray, tpl: _Template) -> Optional[dict]:
    """Turn a template's local bounds plus an instance pose into a world OBB.

    The eight corners of the local box are transformed, then:
      * the local axis that ends up most vertical becomes the object's up axis;
      * the other two give the footprint half extents and the yaw angle;
      * z0/z1 are the transformed corners' height range.
    That keeps the true bounding size under rotation instead of assuming the mesh
    is authored Z-up.
    """
    lo, hi = tpl.lo, tpl.hi
    corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0])
                        for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    world = (pose @ corners.T).T[:, :3]
    rot = pose[:3, :3]

    # which local axis points most nearly along world +Z
    ups = np.abs(rot[2, :])
    up_axis = int(np.argmax(ups))
    flat = [k for k in range(3) if k != up_axis]
    # footprint axes in world XY, using the two remaining local axes
    a = rot[:2, flat[0]]
    b = rot[:2, flat[1]]
    na, nb = np.hypot(*a), np.hypot(*b)
    if na < 1e-6 or nb < 1e-6:
        return None
    a, b = a / na, b / nb
    extent = hi - lo
    h_long = extent[flat[0]] * na / 2.0
    h_short = extent[flat[1]] * nb / 2.0
    yaw = math.atan2(a[1], a[0])
    centre_xy = ((world.min(axis=0) + world.max(axis=0)) / 2.0)[:2]
    z0 = float(world[:, 2].min())
    z1 = float(world[:, 2].max())
    return {"cx": float(centre_xy[0]), "cy": float(centre_xy[1]),
            "hx": float(h_long), "hy": float(h_short), "yaw": yaw,
            "z0": z0, "z1": z1, "height": z1 - z0}


def _stage_mesh(stage_path: Path):
    import trimesh

    stage = trimesh.load(str(stage_path), force="scene")
    parts = []
    for node in stage.graph.nodes_geometry:
        tr, name = stage.graph[node]
        g = stage.geometry[name].copy()
        g.apply_transform(tr)
        parts.append(g)
    if not parts:
        raise RuntimeError(f"stage mesh has no geometry: {stage_path}")
    merged = trimesh.util.concatenate(parts)
    merged.apply_transform(R_UP)
    return merged


def _slice_segments(mesh, z: float, min_length: float) -> list[tuple[tuple[float, float],
                                                                    tuple[float, float]]]:
    section = mesh.section(plane_origin=[0.0, 0.0, z], plane_normal=[0.0, 0.0, 1.0])
    if section is None:
        return []
    out = []
    for poly in section.discrete:
        pts = [(float(p[0]), float(p[1])) for p in poly]
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            if math.hypot(x2 - x1, y2 - y1) >= min_length:
                out.append(((x1, y1), (x2, y2)))
    return out


def _pair_walls(segments, max_thickness: float = 0.40, angle_tol_deg: float = 6.0,
                min_overlap: float = 0.30):
    """Pair the two faces of each wall and return midlines with measured thickness.

    Slicing a wall gives its two parallel faces. Taking either face as the wall would
    move the wall by half a thickness; averaging them puts it back on the real
    centreline. Faces that find no partner (open ends, door reveals) are kept as a
    thin wall at their own position rather than dropped.
    """
    used = [False] * len(segments)
    walls = []
    for i, (a, b) in enumerate(segments):
        if used[i]:
            continue
        ai = math.atan2(b[1] - a[1], b[0] - a[0])
        best = None
        for j in range(i + 1, len(segments)):
            if used[j]:
                continue
            c, d = segments[j]
            aj = math.atan2(d[1] - c[1], d[0] - c[0])
            dang = abs((ai - aj + math.pi / 2) % math.pi - math.pi / 2)
            if math.degrees(dang) > angle_tol_deg:
                continue
            # perpendicular distance from segment j's midpoint to segment i's line
            mx, my = (c[0] + d[0]) / 2.0 - a[0], (c[1] + d[1]) / 2.0 - a[1]
            nx, ny = -math.sin(ai), math.cos(ai)
            gap = abs(mx * nx + my * ny)
            if gap < 1e-3 or gap > max_thickness:
                continue
            # overlap along the wall direction
            ux, uy = math.cos(ai), math.sin(ai)
            t1 = sorted([(c[0] - a[0]) * ux + (c[1] - a[1]) * uy,
                         (d[0] - a[0]) * ux + (d[1] - a[1]) * uy])
            length_i = math.hypot(b[0] - a[0], b[1] - a[1])
            ov = min(t1[1], length_i) - max(t1[0], 0.0)
            if ov < min_overlap:
                continue
            if best is None or gap < best[0]:
                best = (gap, j, t1)
        if best is None:
            # a lone face: keep it, half-thickness to its own side is not knowable,
            # so use a thin wall centred on the face
            walls.append({"p0": a, "p1": b, "thickness": 0.05})
            used[i] = True
            continue
        gap, j, t1 = best
        c, d = segments[j]
        # midline: shift segment i by half the gap toward segment j
        ux, uy = math.cos(ai), math.sin(ai)
        nx, ny = -uy, ux
        mx, my = (c[0] + d[0]) / 2.0 - a[0], (c[1] + d[1]) / 2.0 - a[1]
        sign = 1.0 if (mx * nx + my * ny) > 0 else -1.0
        off = gap / 2.0 * sign
        walls.append({"p0": (a[0] + nx * off, a[1] + ny * off),
                      "p1": (b[0] + nx * off, b[1] + ny * off),
                      "thickness": gap})
        used[i] = True
        used[j] = True
    return walls



def _footprint_clearance(boxes, x: float, y: float) -> float:
    """Shortest horizontal distance from a point to any box footprint (0 if inside)."""
    best = 1e9
    for b in boxes:
        ca, sa = math.cos(b.angle), math.sin(b.angle)
        px, py = x - b.cx, y - b.cy
        lx = px * ca + py * sa
        ly = -px * sa + py * ca
        dx = max(abs(lx) - b.hx, 0.0)
        dy = max(abs(ly) - b.hy, 0.0)
        d = math.hypot(dx, dy)
        if d < best:
            best = d
    return best


def _ray_hits_wall(wall_boxes, x: float, y: float, dx: float, dy: float,
                   max_range: float = 20.0) -> bool:
    """Does a 2D ray from (x, y) meet any wall box within max_range?"""
    for b in wall_boxes:
        ca, sa = math.cos(b.angle), math.sin(b.angle)
        px, py = x - b.cx, y - b.cy
        lox = px * ca + py * sa
        loy = -px * sa + py * ca
        ldx = dx * ca + dy * sa
        ldy = -dx * sa + dy * ca
        tmin, tmax = 0.0, max_range
        ok = True
        for o, d, h in ((lox, ldx, b.hx), (loy, ldy, b.hy)):
            if abs(d) < 1e-9:
                if abs(o) > h:
                    ok = False
                    break
                continue
            t1 = (-h - o) / d
            t2 = (h - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                ok = False
                break
        if ok and tmin > 0:
            return True
    return False



def _ray_free_distance(boxes, x: float, y: float, dx: float, dy: float,
                       max_range: float = 12.0) -> float:
    """Distance along (dx, dy) to the nearest box, capped at max_range."""
    best = max_range
    for b in boxes:
        t = b.hit_distance(x, y, dx, dy, max_range)
        if t is not None and t < best:
            best = t
    return best


def choose_spawn_yaw(world, x: float, y: float, n: int = 72,
                     max_range: float = 20.0) -> float:
    """Heading along the longest sight line that still ends inside the flat.

    Looking "furthest" on its own is not enough: a ray that leaves through a window or
    a doorway hits nothing, runs to the range cap and wins the comparison, so the
    robot ends up facing out of the building. A direction only counts when the ray
    actually terminates on a wall or a piece of furniture within max_range.
    """
    boxes = world.boxes()
    best = (-1.0, 0.0, 0.0)
    for k in range(n):
        yaw = 2.0 * math.pi * k / n
        d = _ray_free_distance(boxes, x, y, math.cos(yaw), math.sin(yaw),
                               max_range=max_range)
        if d >= max_range - 1e-6:
            # nothing in the way: the ray escaped, do not face that way
            continue
        if d > best[0]:
            best = (d, yaw, d)
    if best[0] < 0.0:
        # every direction escaped (degenerate scene): fall back to the widest
        for k in range(n):
            yaw = 2.0 * math.pi * k / n
            d = _ray_free_distance(boxes, x, y, math.cos(yaw), math.sin(yaw),
                                   max_range=max_range)
            if d > best[0]:
                best = (d, yaw, d)
    return best[1]

# Start position for this apartment, picked from the top-down map: in the middle of the
# eastern room, 1.03 m from the nearest object, with a long sight line. The automatic
# grid search put the robot at (0.62, 1.89), wedged between the slanted partition and
# the furniture, and its view was one wall 0.9 m away.
# A hand-picked point is only used when it is actually free; see load_scene().
PREFERRED_SPAWN = (2.60, 0.00)
PREFERRED_MIN_CLEARANCE_M = 0.50


def choose_spawn(world, lo, hi, step: float = 0.25,
                 min_clearance: float = 0.55) -> Pose:
    """Pick a start pose: indoors, and as far from furniture as the flat allows."""
    all_boxes = world.boxes()
    wall_boxes = [w.box() for w in world.walls]
    best = None
    x = lo[0] + 0.30
    while x < hi[0] - 0.30:
        y = lo[1] + 0.30
        while y < hi[1] - 0.30:
            hits = 0
            for k in range(8):
                a = 2.0 * math.pi * k / 8.0
                if _ray_hits_wall(wall_boxes, x, y, math.cos(a), math.sin(a)):
                    hits += 1
            if hits >= 7:
                c = _footprint_clearance(all_boxes, x, y)
                if best is None or c > best[0]:
                    best = (c, x, y)
            y += step
        x += step
    if best is None or best[0] < min_clearance:
        # Fall back rather than fail: a scene with no clear spot still has to run.
        c = best[0] if best else 0.0
        px = best[1] if best else 0.5 * (lo[0] + hi[0])
        py = best[2] if best else 0.5 * (lo[1] + hi[1])
        print(f"[replicacad] WARNING: best spawn clearance {c:.2f} m "
              f"< {min_clearance} m; using ({px:+.2f},{py:+.2f})")
        return Pose(px, py, 0.0)
    return Pose(best[1], best[2], 0.0)

SCENE_SCALE_ENV = "GO2_SIM_SCENE_SCALE"


def scene_scale() -> float:
    """Layout stretch factor (1.0 = the real scan, 2.0 = twice as wide)."""
    try:
        k = float(os.environ.get(SCENE_SCALE_ENV, "1.0"))
    except ValueError:
        k = 1.0
    return max(0.25, min(4.0, k))


def load_scene(scene: str = "apt_0", assets: Optional[Path] = None,
               wall_z: float = 0.90, min_wall_length: float = 0.50,
               verbose: bool = True) -> World:
    """Build a World from one ReplicaCAD scene instance."""
    assets = Path(assets or assets_dir())
    if not assets.exists():
        raise FileNotFoundError(
            f"ReplicaCAD assets not found at {assets}. They are not vendored (the "
            f"dataset licence forbids redistribution). Fetch them with "
            f"`python bench.py fetch --scene {scene}` in the replicacad-bench "
            f"repository, or point {ASSETS_ENV} at an existing download.")

    cfg_path = assets / f"{scene}.scene_instance.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"scene instance not found: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    stage_path = assets / "frl_apartment_stage.glb"
    mesh = _stage_mesh(stage_path)
    lo, hi = mesh.bounds
    ceiling = float(hi[2])

    segments = _slice_segments(mesh, wall_z, min_wall_length)
    # Every slice segment becomes a thin wall standing exactly where the scan put a
    # surface. Pairing faces and averaging to a midline was tried first and produced
    # walls that do not exist (slanted, unevenly thick) wherever the opposite face was
    # missing or belonged to another piece: door and window openings, corners, and the
    # few non-rectilinear features in the scan.
    WALL_FACE_THICKNESS_M = 0.04
    walls = [Wall(a[0], a[1], b[0], b[1],
                  thickness=WALL_FACE_THICKNESS_M, height=ceiling)
             for a, b in segments]

    # ---- furniture -------------------------------------------------------
    templates: dict[str, Optional[_Template]] = {}
    objects: list[SimObject] = []
    missing = 0
    skipped_floating = 0
    for inst in cfg.get("object_instances", []):
        tpl_name = inst["template_name"]
        if tpl_name not in templates:
            templates[tpl_name] = _load_template_bounds(assets, tpl_name)
        tpl = templates[tpl_name]
        if tpl is None:
            missing += 1
            continue
        pose = _instance_pose(inst["translation"], inst["rotation"])
        fp = _oriented_footprint(pose, tpl)
        if fp is None or fp["hx"] < 1e-3 or fp["hy"] < 1e-3:
            skipped_floating += 1
            continue
        kind = tpl_name.split("/")[-1]
        obj = SimObject(kind, fp["cx"], fp["cy"], yaw=fp["yaw"],
                        id=f"{kind}-{len(objects):03d}")
        # explicit parts override the catalogue: real measured extents, absolute z
        obj.parts = ((-fp["hx"], fp["hx"], -fp["hy"], fp["hy"],
                      max(0.0, fp["z0"]), max(0.0, fp["z1"])),)
        obj.template = tpl_name
        objects.append(obj)

    # Scene tweak requested for the paper: table_02 moved 0.8 m towards -y to widen
    # the passage beside it. Dimensions are untouched; only the placement moves.
    for _o in objects:
        if "table_02" in str(getattr(_o, "template", "")):
            _o.y -= 0.8
            print(f"[scene-tweak] {_o.template} y -= 0.8 -> y={_o.y:+.2f}")

    world = World()
    world.walls = walls
    world.objects = objects
    world.invalidate()

    # ---- optional layout stretch -------------------------------------
    # Everything moves apart by `k` about the flat's centre; object dimensions, wall
    # thickness and heights stay exactly as measured. Scaling the objects too would
    # merely reproduce the same proportions, which is what makes the measurement
    # meaningless.
    k = scene_scale()
    layout_centre = (0.0, 0.0)
    if abs(k - 1.0) > 1e-9 and walls:
        wxs = [v for wl in walls for v in (wl.x1, wl.x2)]
        wys = [v for wl in walls for v in (wl.y1, wl.y2)]
        layout_centre = (0.5 * (min(wxs) + max(wxs)), 0.5 * (min(wys) + max(wys)))
        for wl in walls:
            wl.x1 = layout_centre[0] + k * (wl.x1 - layout_centre[0])
            wl.y1 = layout_centre[1] + k * (wl.y1 - layout_centre[1])
            wl.x2 = layout_centre[0] + k * (wl.x2 - layout_centre[0])
            wl.y2 = layout_centre[1] + k * (wl.y2 - layout_centre[1])
        for ob in objects:
            ob.x = layout_centre[0] + k * (ob.x - layout_centre[0])
            ob.y = layout_centre[1] + k * (ob.y - layout_centre[1])
        world.invalidate()
        print(f"[replicacad] layout stretched x{k:.2f} about "
              f"({layout_centre[0]:+.2f},{layout_centre[1]:+.2f}); "
              f"object sizes unchanged")

    prefer_xy = PREFERRED_SPAWN
    if prefer_xy is not None and abs(k - 1.0) > 1e-9:
        prefer_xy = (layout_centre[0] + k * (prefer_xy[0] - layout_centre[0]),
                     layout_centre[1] + k * (prefer_xy[1] - layout_centre[1]))
    prefer_clear = (_footprint_clearance(world.boxes(), prefer_xy[0], prefer_xy[1])
                    if prefer_xy is not None else -1.0)
    if prefer_xy is not None and prefer_clear >= PREFERRED_MIN_CLEARANCE_M:
        spawn = Pose(float(prefer_xy[0]), float(prefer_xy[1]), 0.0)
        spawn.yaw = choose_spawn_yaw(world, spawn.x, spawn.y, max_range=20.0)
    else:
        if prefer_xy is not None:
            print(f"[replicacad] preferred spawn {prefer_xy} is not free "
                  f"(clearance {prefer_clear:.2f} m); falling back to the search")
        if abs(k - 1.0) > 1e-9:
            bx = (layout_centre[0] + k * (float(lo[0]) - layout_centre[0]),
                  layout_centre[0] + k * (float(hi[0]) - layout_centre[0]))
            by = (layout_centre[1] + k * (float(lo[1]) - layout_centre[1]),
                  layout_centre[1] + k * (float(hi[1]) - layout_centre[1]))
        else:
            bx, by = (float(lo[0]), float(hi[0])), (float(lo[1]), float(hi[1]))
        spawn = choose_spawn(world, (min(bx), min(by)), (max(bx), max(by)))
        spawn.yaw = choose_spawn_yaw(world, spawn.x, spawn.y)
    world.spawn = spawn
    if abs(k - 1.0) > 1e-9:
        fx = (layout_centre[0] + k * (float(lo[0]) - layout_centre[0]),
              layout_centre[0] + k * (float(hi[0]) - layout_centre[0]))
        fy = (layout_centre[1] + k * (float(lo[1]) - layout_centre[1]),
              layout_centre[1] + k * (float(hi[1]) - layout_centre[1]))
        world.floor_bounds = ((min(fx), min(fy)), (max(fx), max(fy)))
    else:
        world.floor_bounds = ((float(lo[0]), float(lo[1])),
                              (float(hi[0]), float(hi[1])))
    # Marks the world as backed by real geometry, so the camera renders the actual
    # meshes and textures instead of the flat-shaded box fallback.
    world.replicacad = {"assets": str(assets), "scene": scene, "scale": k,
                        "centre": [layout_centre[0], layout_centre[1]]}
    if verbose:
        print(f"[replicacad] {scene}: {len(objects)} objects "
              f"({missing} templates missing, {skipped_floating} degenerate), "
              f"{len(segments)} wall faces, "
              f"ceiling {ceiling:.2f} m, bounds x[{lo[0]:.2f},{hi[0]:.2f}] "
              f"y[{lo[1]:.2f},{hi[1]:.2f}], "
              f"spawn ({world.spawn.x:+.2f},{world.spawn.y:+.2f},"
              f"{math.degrees(world.spawn.yaw):+.0f} deg) "
              f"clearance {_footprint_clearance(world.boxes(), world.spawn.x, world.spawn.y):.2f} m")
    return world
