"""
world.py -- the room, and the geometry queries the simulator needs.

## The frame used here

**World frame**, metres, `x` east, `y` north, `z` up, floor at `z = 0`. This is the
simulator's own convention and it is deliberately the simple one: the floor is zero
and heights are heights above it, so a person is 1.72 m tall and a chair seat is at
0.45 m. Reasoning about furniture is impossible otherwise.

The *robot's* body frame is different, and the difference matters, so it lives in one
place (`FLOOR_Z_IN_BODY`) and is applied once when points are emitted:

    measured on hardware, the accumulated cloud in the body frame spans z -0.28..0.53
    while the obstruction band the safety layer uses is -0.02..0.60. Those two only
    make sense together if the body origin sits about 0.30 m above the floor and the
    lidar another 0.12 m above that.

So a world height `h` becomes body-frame `h - 0.30`, and the simulated sector query
runs the same band the real safety layer runs. That keeps refusals comparable.

## Everything is a rotated box

Walls (a segment with thickness), furniture parts, and the robot body all reduce to
`(centre, half extents, angle, z span)`. One primitive means one ray-intersection
routine, and rotation is handled exactly rather than by an axis-aligned approximation
-- which matters, because a chair at 30 degrees has legs in places an AABB does not.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

# Where the floor sits in the robot's body frame (see the module note).
#
# Two sources, and they do not describe the same origin:
#
#   * The real robot's accumulated cloud spans z -0.28..0.53 in the body frame, which
#     puts the floor at -0.28 and the origin about 0.28 m above the floor. This is the
#     frame the driver publishes, so it is the one that has to stay stable.
#   * go2_description.urdf puts the camera 0.04297 m above the `base` link and the
#     lidar 0.046825 m below it. Anchoring the frame on `base` would put the origin at
#     0.342 m, pushing the floor outside the crop band the perception layer uses.
#
# Resolution: absolute heights from measurement, RELATIVE offsets from the URDF.
# The camera's 0.385 m is the measured value; the lidar is then 0.0898 m below the
# camera, at 0.2952 m above the floor. The simulator previously had the lidar at
# 0.42 m -- 12.5 cm too high, and above the camera when the real unit is below it.
FLOOR_Z_IN_BODY = 0.3

# Anything whose top is this low is a floor covering (rug, mat), not an obstacle: the
# robot's feet clear it. Measured rugs in the scanned flat: 7-8 mm, mats 13 mm.
MIN_WALKABLE_TOP_M = 0.05
# Camera height in the body frame (measured world height minus the frame origin).
CAMERA_Z_IN_BODY = 0.0850
# Lidar height in the body frame: measured camera height plus the URDF's relative
# offset between the two (-0.0898 m), minus the frame origin.
LIDAR_Z_IN_BODY = -0.0048

# Body footprint, from calibration.py.
BODY_LENGTH_M = 0.73
BODY_WIDTH_M = 0.35
BODY_DIAGONAL_M = math.hypot(BODY_LENGTH_M / 2.0, BODY_WIDTH_M / 2.0)


@dataclass
class Box:
    """A rotated rectangular prism standing on or above the floor."""

    cx: float
    cy: float
    hx: float          # half extent along the local x axis
    hy: float          # half extent along the local y axis
    angle: float       # radians, local +x to world +x
    z0: float
    z1: float
    kind: str = ""     # for diagnostics and for the camera's colour
    tag: str = ""      # "wall" / "door" / "part"

    def corners(self) -> list[tuple[float, float]]:
        c, s = math.cos(self.angle), math.sin(self.angle)
        out = []
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            lx, ly = sx * self.hx, sy * self.hy
            out.append((self.cx + lx * c - ly * s, self.cy + lx * s + ly * c))
        return out

    def footprint_radius(self) -> float:
        return math.hypot(self.hx, self.hy)

    def contains_xy(self, x: float, y: float) -> bool:
        """Is this world point inside the box's footprint?"""
        c, s = math.cos(-self.angle), math.sin(-self.angle)
        px, py = x - self.cx, y - self.cy
        lx = px * c - py * s
        ly = px * s + py * c
        return abs(lx) <= self.hx and abs(ly) <= self.hy

    def hit_distance(self, ox: float, oy: float, dx: float, dy: float,
                     max_range: float) -> Optional[float]:
        """Ray-box distance in the XY plane, or None.

        The ray is rotated into the box's local frame, where the box is axis-aligned
        and the standard slab test applies. Exact for any box angle.
        """
        # Into the box's frame.
        c, s = math.cos(-self.angle), math.sin(-self.angle)
        px, py = ox - self.cx, oy - self.cy
        lox = px * c - py * s
        loy = px * s + py * c
        ldx = dx * c - dy * s
        ldy = dx * s + dy * c

        tmin, tmax = 0.0, max_range
        for o, d, h in ((lox, ldx, self.hx), (loy, ldy, self.hy)):
            if abs(d) < 1e-9:
                if abs(o) > h:
                    return None
                continue
            t1 = (-h - o) / d
            t2 = (h - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return None
        return tmin if tmin > 0 else None

    def to_dict(self) -> dict[str, Any]:
        return {"cx": round(self.cx, 3), "cy": round(self.cy, 3),
                "hx": round(self.hx, 3), "hy": round(self.hy, 3),
                "angle": round(self.angle, 4),
                "z0": round(self.z0, 3), "z1": round(self.z1, 3),
                "kind": self.kind, "tag": self.tag}


@dataclass
class Wall:
    """A wall segment, stored as the segment plus a thickness and a height.

    Kept in this form rather than immediately as a Box because the designer edits
    walls as lines, and a door is an opening in one -- both are easier to express on
    the segment than on the derived box.
    """

    x1: float
    y1: float
    x2: float
    y2: float
    thickness: float = 0.12
    height: float = 2.60

    def length(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)

    def angle(self) -> float:
        return math.atan2(self.y2 - self.y1, self.x2 - self.x1)

    def box(self) -> Box:
        return Box(cx=(self.x1 + self.x2) / 2.0, cy=(self.y1 + self.y2) / 2.0,
                   hx=self.length() / 2.0, hy=self.thickness / 2.0,
                   angle=self.angle(), z0=0.0, z1=self.height,
                   kind="wall", tag="wall")

    def to_dict(self) -> dict[str, Any]:
        return {"x1": round(self.x1, 3), "y1": round(self.y1, 3),
                "x2": round(self.x2, 3), "y2": round(self.y2, 3),
                "thickness": round(self.thickness, 3),
                "height": round(self.height, 3)}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Wall":
        return Wall(float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"]),
                    float(d.get("thickness", 0.12)),
                    float(d.get("height", 2.60)))


@dataclass
class SimObject:
    """One placed piece of furniture."""

    kind: str
    x: float
    y: float
    yaw: float = 0.0
    # Door-specific state lives here so a door is just an object with a state.
    state: str = ""            # "" | "open" | "closed" | "ajar"
    id: str = ""
    # Explicit parts, in the object's local frame: (x0, x1, y0, y1, z0, z1) with
    # z absolute (metres above the floor). When present these replace the catalogue
    # entry, which is how scenes built from real geometry supply true extents.
    parts: tuple = ()
    # The source template name, kept for traceability (e.g. "furniture/sofa_03").
    template: str = ""

    def boxes(self) -> list[Box]:
        """World-space boxes for this object's parts.

        A door is special-cased: closed means a solid box filling its opening, open
        means nothing at all, ajar means a thinner box swung partly out of the way.
        That gives the lidar a genuinely different picture for each state instead of
        a cosmetic flag.
        """
        from . import catalog

        if self.parts:
            # Size came from real geometry, not from the catalogue.
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            out = []
            for (x0, x1, y0, y1, z0, z1) in self.parts:
                lcx, lcy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                out.append(Box(
                    cx=self.x + lcx * c - lcy * s,
                    cy=self.y + lcx * s + lcy * c,
                    hx=(x1 - x0) / 2.0, hy=(y1 - y0) / 2.0,
                    angle=self.yaw, z0=z0, z1=z1,
                    kind=self.kind, tag="part"))
            return out

        entry = catalog.get(self.kind)
        if entry is None:
            return []

        if self.kind == "door":
            state = (self.state or "closed").lower()
            if state == "open":
                return []
            hx = 0.45
            hy = 0.55 if state == "closed" else 0.22
            return [Box(self.x, self.y, hx, hy, self.yaw, 0.0, 2.05,
                        kind="door", tag="door")]

        c, s = math.cos(self.yaw), math.sin(self.yaw)
        out = []
        for (x0, x1, y0, y1, z0, z1) in entry.parts:
            lcx, lcy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            out.append(Box(
                cx=self.x + lcx * c - lcy * s,
                cy=self.y + lcx * s + lcy * c,
                hx=(x1 - x0) / 2.0, hy=(y1 - y0) / 2.0,
                angle=self.yaw, z0=z0, z1=z1,
                kind=self.kind, tag="part"))
        return out

    def to_dict(self) -> dict[str, Any]:
        d = {"kind": self.kind, "x": round(self.x, 3), "y": round(self.y, 3),
             "yaw": round(self.yaw, 4)}
        if self.state:
            d["state"] = self.state
        if self.id:
            d["id"] = self.id
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "SimObject":
        return SimObject(str(d.get("kind", "box")), float(d.get("x", 0.0)),
                         float(d.get("y", 0.0)), float(d.get("yaw", 0.0)),
                         str(d.get("state", "")), str(d.get("id", "")))


@dataclass
class Pose:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0      # radians


class World:
    """Walls, objects and the queries the simulator runs against them."""

    LIMIT_M = 50.0        # ±50 m, i.e. the 100 x 100 m ceiling the user asked for

    def __init__(self) -> None:
        self.walls: list[Wall] = []
        self.objects: list[SimObject] = []
        self._cache: Optional[list[Box]] = None
        # Where the robot starts. Scenes built from real geometry are not guaranteed
        # to have anything sensible at the origin, so the world carries its own.
        self.spawn: Pose = Pose()
        # Footprint of the storey floor. The floor itself is modelled as an infinite
        # plane, so without this a ray that leaves through a window or doorway keeps
        # going and reports "floor" metres outside the building.
        self.floor_bounds: Optional[tuple[tuple[float, float],
                                          tuple[float, float]]] = None
        self._prepared: Optional[list[tuple]] = None

    # -- construction ------------------------------------------------------

    def invalidate(self) -> None:
        self._cache = None
        self._prepared = None

    def boxes(self) -> list[Box]:
        if self._cache is None:
            out = [w.box() for w in self.walls]
            for o in self.objects:
                out.extend(o.boxes())
            self._cache = out
            # (box, cos, sin, radius): the slab test needs the box's own rotation, and
            # recomputing cos/sin per ray per box dominated the frame time on a scene
            # with ~180 primitives.
            self._prepared = [(b, math.cos(b.angle), math.sin(b.angle),
                               b.footprint_radius()) for b in out]
        return self._cache

    def on_floor(self, x: float, y: float, margin: float = 0.05) -> bool:
        """Is this point over the storey floor? Always true when unbounded."""
        if self.floor_bounds is None:
            return True
        (x0, y0), (x1, y1) = self.floor_bounds
        return (x0 - margin) <= x <= (x1 + margin) and (y0 - margin) <= y <= (y1 + margin)

    def _box_hit(self, box, ca: float, sa: float, ox: float, oy: float,
                 dx: float, dy: float, max_range: float) -> Optional[float]:
        """Slab test with the box rotation already in hand."""
        px, py = ox - box.cx, oy - box.cy
        lox = px * ca + py * sa
        loy = -px * sa + py * ca
        ldx = dx * ca + dy * sa
        ldy = -dx * sa + dy * ca
        tmin, tmax = 0.0, max_range
        for o, d, h in ((lox, ldx, box.hx), (loy, ldy, box.hy)):
            if abs(d) < 1e-9:
                if abs(o) > h:
                    return None
                continue
            t1 = (-h - o) / d
            t2 = (h - o) / d
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return None
        return tmin if tmin > 0 else None

    def clear(self) -> None:
        self.walls.clear()
        self.objects.clear()
        self.invalidate()

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "units": "metres, world frame, floor at z=0",
            "walls": [w.to_dict() for w in self.walls],
            "objects": [o.to_dict() for o in self.objects],
            "spawn": {"x": round(self.spawn.x, 3), "y": round(self.spawn.y, 3),
                      "yaw": round(self.spawn.yaw, 4)},
        }

    def load_dict(self, d: dict[str, Any]) -> None:
        self.walls = [Wall.from_dict(w) for w in (d.get("walls") or [])]
        self.objects = [SimObject.from_dict(o) for o in (d.get("objects") or [])]
        sp = d.get("spawn") or {}
        self.spawn = Pose(float(sp.get("x", 0.0)), float(sp.get("y", 0.0)),
                          float(sp.get("yaw", 0.0)))
        self.invalidate()

    # -- raycast -----------------------------------------------------------

    def cast_azimuth(self, ox: float, oy: float, dx: float, dy: float,
                     max_range: float) -> list[tuple[float, float, float]]:
        """Every box the horizontal ray crosses, as (distance, z0, z1), sorted.

        This is the first half of the 2.5D cast: one horizontal ray per azimuth,
        returning the vertical spans it passed through. The caller then decides,
        per elevation, which of those spans the ray actually entered.
        """
        hits: list[tuple[float, float, float]] = []
        # Cheap circular rejection before the slab test.
        for box, ca, sa, radius in self._prepared or ():
            dxc = box.cx - ox
            dyc = box.cy - oy
            reach = max_range + radius
            if dxc * dxc + dyc * dyc > reach * reach:
                continue
            t = self._box_hit(box, ca, sa, ox, oy, dx, dy, max_range)
            if t is not None:
                hits.append((t, box.z0, box.z1))
        hits.sort(key=lambda h: h[0])
        return hits

    def cast_azimuth_boxes(self, ox: float, oy: float, dx: float, dy: float,
                           max_range: float) -> list[tuple[float, float, float, "Box"]]:
        """Same as cast_azimuth, but keeps the box so tops can be tested.

        The caller needs the box itself to ask whether a ray that descends onto a
        top face actually lands on the footprint, which the (distance, z0, z1) triple
        alone cannot answer.
        """
        out: list[tuple[float, float, float, Box]] = []
        for box, ca, sa, radius in self._prepared or ():
            dxc = box.cx - ox
            dyc = box.cy - oy
            reach = max_range + radius
            if dxc * dxc + dyc * dyc > reach * reach:
                continue
            t = self._box_hit(box, ca, sa, ox, oy, dx, dy, max_range)
            if t is not None:
                out.append((t, box.z0, box.z1, box))
        out.sort(key=lambda h: h[0])
        return out

    # -- collision ---------------------------------------------------------

    def body_corners(self, pose: Pose) -> list[tuple[float, float]]:
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        out = []
        for lx, ly in ((-BODY_LENGTH_M / 2, -BODY_WIDTH_M / 2),
                       (BODY_LENGTH_M / 2, -BODY_WIDTH_M / 2),
                       (BODY_LENGTH_M / 2, BODY_WIDTH_M / 2),
                       (-BODY_LENGTH_M / 2, BODY_WIDTH_M / 2)):
            out.append((pose.x + lx * c - ly * s, pose.y + lx * s + ly * c))
        return out

    def collides(self, pose: Pose) -> Optional[str]:
        """Does the body overlap anything? Returns a short reason, or None.

        Two checks, and the second is the one that is easy to forget:

          * the four corners and the centre must not be inside a box (a box can
            overlap an edge without containing any corner, so the box corners are
            tested against the body too);
          * the body's height band overlaps the box's, otherwise a low threshold or
            a high shelf would count as blocking.
        """
        body_z0, body_z1 = -FLOOR_Z_IN_BODY + 0.06, -FLOOR_Z_IN_BODY + 0.52
        corners = self.body_corners(pose)
        for box in self.boxes():
            # Floor coverings are not obstacles. A rug or a mat is a few millimetres
            # thick and a legged robot walks over it; treating it as solid made every
            # crossing a collision (measured: 38 stops during one 190 s goal, all on
            # frl_apartment_rug_01, which is 8 mm tall).
            if box.z1 <= MIN_WALKABLE_TOP_M:
                continue
            if box.z1 <= body_z0 or box.z0 >= body_z1:
                continue
            if _poly_overlap(corners, box.corners()):
                return f"{box.tag}:{box.kind or 'wall'}"
        # Room bounds.
        if abs(pose.x) > self.LIMIT_M or abs(pose.y) > self.LIMIT_M:
            return "out of bounds"
        return None

    def rotation_collides(self, pose: Pose) -> Optional[str]:
        """Would rotating in place sweep the body into something?

        The body turns about its centre, so every direction out to the half-diagonal
        matters. Sampling the circle is enough here: the swept region of a rectangle
        under a full rotation is exactly the disc of radius `BODY_DIAGONAL_M`.
        """
        body_z0, body_z1 = -FLOOR_Z_IN_BODY + 0.06, -FLOOR_Z_IN_BODY + 0.52
        for box in self.boxes():
            # Same rule as collides(): a floor covering is walkable, and turning on
            # one is not a collision either.
            if box.z1 <= MIN_WALKABLE_TOP_M:
                continue
            if box.z1 <= body_z0 or box.z0 >= body_z1:
                continue
            for cx, cy in box.corners():
                if math.hypot(cx - pose.x, cy - pose.y) < BODY_DIAGONAL_M:
                    return f"{box.tag}:{box.kind or 'wall'}"
            # And the nearest point of the box to the centre, for a wall passing
            # through the disc without a corner inside it.
            d = _point_segment_distance(pose.x, pose.y, box.corners())
            if d < BODY_DIAGONAL_M:
                return f"{box.tag}:{box.kind or 'wall'}"
        return None

    # -- convenience -------------------------------------------------------

    def sector_distances(self, ox: float, oy: float, z_lo: float, z_hi: float,
                         max_range: float = 6.0) -> dict[str, Optional[float]]:
        """Nearest obstruction per 45-degree sector, in the body frame band.

        Used to feed the same safety logic the real driver runs, so a cramped room
        refuses turns in the simulator too.
        """
        # Counter-clockwise from +x, matching go2_agent/lidar/obstacles.py:
        # +45 deg is FRONT-LEFT and +90 deg is LEFT. The old order put
        # front_right at +45, so left/right were mirrored for every consumer.
        names = ["front", "front_left", "left", "back_left",
                 "back", "back_right", "right", "front_right"]
        out: dict[str, Optional[float]] = {n: None for n in names}
        for i, name in enumerate(names):
            best = None
            for sub in (-16.0, 0.0, 16.0):
                a = math.radians(i * 45.0 + sub)
                dx, dy = math.cos(a), math.sin(a)
                for dist, z0, z1 in self.cast_azimuth(ox, oy, dx, dy, max_range):
                    # Only count a box if it overlaps the obstruction band.
                    if z1 < z_lo or z0 > z_hi:
                        continue
                    best = dist if best is None else min(best, dist)
                    break
            out[name] = best
        return out


# ---------------------------------------------------------------------------
# small geometry helpers
# ---------------------------------------------------------------------------

def _segments_cross(a, b, c, d) -> bool:
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) > (q[1] - p[1]) * (r[0] - p[0])
    return (ccw(a, c, d) != ccw(b, c, d)) and (ccw(a, b, c) != ccw(a, b, d))


def _point_in_poly(p, poly) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > p[1]) != (y2 > p[1])):
            xi = x1 + (p[1] - y1) * (x2 - x1) / (y2 - y1)
            if p[0] < xi:
                inside = not inside
    return inside


def _poly_overlap(a, b) -> bool:
    """Separating-axis test for two convex quads."""
    for poly in (a, b):
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            ax, ay = -(y2 - y1), x2 - x1
            pa = [ax * p[0] + ay * p[1] for p in a]
            pb = [ax * p[0] + ay * p[1] for p in b]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def _point_segment_distance(px: float, py: float, poly) -> float:
    best = float("inf")
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        L2 = dx * dx + dy * dy
        if L2 <= 1e-12:
            d = math.hypot(px - x1, py - y1)
        else:
            t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / L2))
            d = math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))
        best = min(best, d)
    return best
