"""
catalog.py -- furniture as assemblies of real-sized boxes.

## Why parts and not a bounding box

The requirement was "not sensitive to chair legs". The tempting implementation is a
flag that randomly hides thin objects. That would be a lie with a knob.

Instead each object is built from parts with their real dimensions -- a chair has
four 4 cm legs, a seat and a back -- and the lidar loses them for the honest reason:
a 4 cm leg is smaller than the 5 cm voxel the accumulated map is quantised to, and at
range the angular sampling frequently steps straight over it. Both of those follow
from the geometry, so the effect appears at the right distances and in the right
proportion without being scripted.

The same parts give the camera something to draw as simple shaded solids, so one
definition serves the lidar, the camera and collision.

## Coordinates

Local frame, metres, with the object at the origin facing +x:
`(x0, x1, y0, y1, z0, z1)`. `x` forward, `y` left, `z` up from the floor.

Placement adds a position and a yaw. Parts are axis-aligned in the object's own
frame, which keeps the footprint maths simple and is close enough to how furniture
actually sits in a room.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

Part = tuple[float, float, float, float, float, float]


@dataclass
class CatalogEntry:
    kind: str
    label: str            # what a person (and the agent) calls it
    parts: list[Part]
    # Colour for the camera and the designer, RGB 0-255.
    color: tuple[int, int, int] = (150, 150, 155)
    # True for things you can see over the top of and that a person would recognise.
    tall: bool = False

    def footprint(self) -> tuple[float, float, float, float]:
        """Local axis-aligned bounds in x/y: (x0, x1, y0, y1)."""
        xs = [p[0] for p in self.parts] + [p[1] for p in self.parts]
        ys = [p[2] for p in self.parts] + [p[3] for p in self.parts]
        return min(xs), max(xs), min(ys), max(ys)

    def height(self) -> float:
        return max((p[5] for p in self.parts), default=0.0)


def _leg(x0: float, x1: float, y0: float, y1: float, top: float,
         thick: float = 0.04) -> Part:
    """A leg from the floor to `top`, centred on the given span."""
    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    return (cx - thick / 2, cx + thick / 2, cy - thick / 2, cy + thick / 2, 0.0, top)


def _swell(x0: float, x1: float, y0: float, y1: float,
           z0: float, z1: float, steps: int = 4,
           shrink: float = 0.30) -> list[Part]:
    """A stack of boxes whose cross-section follows sin(pi*t): a cushion profile.

    Narrow at the bottom, widest in the middle, narrow at the top. With enough steps and
    smooth shading the steps vanish and the silhouette is curved, which is what a box
    with a gradient ramp can never give.
    """
    parts: list[Part] = []
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    hw, hd = (x1 - x0) / 2.0, (y1 - y0) / 2.0
    for i in range(max(2, steps)):
        t0 = i / steps
        t1 = (i + 1) / steps
        mid = (t0 + t1) / 2.0
        bulge = math.sin(math.pi * mid)          # 0 at the ends, 1 in the middle
        k = 1.0 - shrink * (1.0 - bulge)         # 1-shrink at the ends, 1 in the middle
        zz0 = z0 + (z1 - z0) * t0
        zz1 = z0 + (z1 - z0) * t1
        parts.append((cx - hw * k, cx + hw * k, cy - hd * k, cy + hd * k, zz0, zz1))
    return parts


def _chair() -> CatalogEntry:
    """Dining chair: seat, rails, four legs, two stiles, three back slats, stretchers."""
    s = 0.45
    h = s / 2
    parts: list[Part] = [
        (-h, h, -h, h, 0.42, 0.46),                        # seat slab
        (-h, h, -h, -h + 0.03, 0.38, 0.42),                # front rail
        (-h, h, h - 0.03, h, 0.38, 0.42),                  # back rail
        (-h, -h + 0.03, -h, h, 0.38, 0.42),                # left rail
        (h - 0.03, h, -h, h, 0.38, 0.42),                  # right rail
    ]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(_leg(sx * (h - 0.03), sx * h, sy * (h - 0.03), sy * h,
                              0.42))
    for sy in (-1, 1):                                     # back stiles
        parts.append((h - 0.04, h, sy * (h - 0.04), sy * h, 0.46, 0.90))
    for z in (0.58, 0.70, 0.82):                           # back slats
        parts.append((h - 0.03, h - 0.01, -h + 0.04, h - 0.04, z, z + 0.04))
    for sy in (-1, 1):                                     # side stretchers
        parts.append((-h + 0.03, -h + 0.05, sy * (h - 0.03), sy * h, 0.12, 0.15))
    return CatalogEntry("chair", "椅子", parts, (204, 162, 112), tall=False)


def _table() -> CatalogEntry:
    """Table: top, apron on four sides, four legs, two long stretchers."""
    w, d = 1.20, 0.80
    hx, hy = w / 2, d / 2
    parts: list[Part] = [
        (-hx, hx, -hy, hy, 0.72, 0.76),                    # top
        (-hx + 0.06, hx - 0.06, -hy + 0.06, -hy + 0.10, 0.62, 0.72),   # apron front
        (-hx + 0.06, hx - 0.06, hy - 0.10, hy - 0.06, 0.62, 0.72),     # apron back
        (-hx + 0.06, -hx + 0.10, -hy + 0.06, hy - 0.06, 0.62, 0.72),   # apron left
        (hx - 0.10, hx - 0.06, -hy + 0.06, hy - 0.06, 0.62, 0.72),     # apron right
    ]
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(_leg(sx * (hx - 0.05), sx * hx, sy * (hy - 0.05), sy * hy,
                              0.72, 0.06))
    for sy in (-1, 1):                                     # stretchers
        parts.append((-hx + 0.05, hx - 0.05, sy * (hy - 0.05), sy * (hy - 0.02),
                      0.18, 0.22))
    return CatalogEntry("table", "桌子", parts, (186, 146, 100), tall=False)


def _sofa() -> CatalogEntry:
    """Sofa: plinth, base, two seat cushions, two back cushions, arms, feet."""
    w, d = 1.90, 0.85
    hx, hy = w / 2, d / 2
    parts: list[Part] = [
        (-hx, hx, -hy, hy, 0.06, 0.30),                    # base
        (-hx, hx, -hy, -hy + 0.22, 0.30, 0.82),            # back frame
        (-hx, -hx + 0.20, -hy, hy, 0.30, 0.60),            # left arm core
        (hx - 0.20, hx, -hy, hy, 0.30, 0.60),              # right arm core
    ]
    for i, (x0, x1) in enumerate(((-hx + 0.22, 0.0), (0.0, hx - 0.22))):
        # Cushions swell: narrow where they meet the frame, full in the middle.
        parts.extend(_swell(x0 + 0.01, x1 - 0.01, -hy + 0.24, hy - 0.02,
                            0.30, 0.46, steps=4, shrink=0.34))
        parts.extend(_swell(x0 + 0.01, x1 - 0.01, -hy + 0.24, -hy + 0.42,
                            0.46, 0.82, steps=4, shrink=0.30))
    for sx in (-1, 1):                                     # feet
        for sy in (-1, 1):
            parts.append((sx * (hx - 0.10), sx * (hx - 0.04),
                          sy * (hy - 0.10), sy * (hy - 0.04), 0.0, 0.06))
    return CatalogEntry("sofa", "沙发", parts, (150, 158, 168), tall=False)


def _person() -> CatalogEntry:
    """About 1.72 m, with limbs: separately visible parts from any angle."""
    parts: list[Part] = [
        (-0.09, 0.09, -0.12, -0.01, 0.00, 0.44),           # left shin
        (-0.09, 0.09, 0.01, 0.12, 0.00, 0.44),             # right shin
        (-0.10, 0.10, -0.13, -0.01, 0.44, 0.88),           # left thigh
        (-0.10, 0.10, 0.01, 0.13, 0.44, 0.88),             # right thigh
        (-0.12, 0.12, -0.17, 0.17, 0.88, 1.06),            # hips
        (-0.11, 0.11, -0.18, 0.18, 1.06, 1.44),            # torso
        (-0.05, 0.05, -0.05, 0.05, 1.44, 1.52),            # neck
        (-0.09, 0.09, -0.09, 0.09, 1.52, 1.72),            # head
    ]
    for sy in (-1, 1):                                     # arms
        parts.append((-0.05, 0.05, sy * 0.18, sy * 0.28, 1.12, 1.40))
        parts.append((-0.05, 0.05, sy * 0.18, sy * 0.28, 0.92, 1.12))
    return CatalogEntry("person", "人", parts, (232, 188, 160), tall=True)


def _cabinet() -> CatalogEntry:
    """Cabinet: carcass, plinth, top, two doors with a gap, two handles."""
    w, d, h = 0.90, 0.45, 1.80
    hx, hy = w / 2, d / 2
    parts: list[Part] = [
        (-hx, hx, -hy, hy, 0.10, h),                       # carcass
        (-hx + 0.03, hx - 0.03, -hy + 0.02, hy - 0.02, 0.0, 0.10),    # plinth
        (-hx - 0.01, hx + 0.01, -hy - 0.01, hy + 0.01, h, h + 0.04),  # top
    ]
    for sy in (-1, 1):                                     # doors, 6 mm gap
        parts.append((-hx + 0.02, hx - 0.02,
                      sy * 0.006, sy * (hy - 0.005), 0.12, h - 0.02))
        parts.append((hx - 0.10, hx - 0.08,               # handle
                      sy * 0.02, sy * 0.05, 1.00, 1.16))
    return CatalogEntry("cabinet", "柜子", parts, (226, 222, 214), tall=True)


def _box() -> CatalogEntry:
    """Cardboard carton: body, lid, two straps."""
    s = 0.40
    h = s / 2
    parts: list[Part] = [
        (-h, h, -h, h, 0.0, 0.32),                         # body
        (-h - 0.01, h + 0.01, -h - 0.01, h + 0.01, 0.32, 0.35),  # lid
    ]
    for sx in (-1, 1):
        parts.append((sx * 0.08, sx * 0.12, -h - 0.015, h + 0.015, 0.0, 0.35))
    return CatalogEntry("box", "纸箱", parts, (200, 170, 122), tall=False)


def _bed() -> CatalogEntry:
    """Bed: frame, mattress, duvet, two pillows, headboard."""
    w, d = 2.00, 1.50
    hx, hy = w / 2, d / 2
    parts: list[Part] = [
        (-hx, hx, -hy, hy, 0.10, 0.34),                    # frame
        (-hx + 0.04, hx - 0.04, -hy + 0.04, hy - 0.04, 0.34, 0.54),   # mattress
    ]
    parts.extend(_swell(-hx + 0.10, hx - 0.14, -hy + 0.10, hy - 0.10,
                        0.54, 0.66, steps=3, shrink=0.14))
    parts += [
        (-hx - 0.02, -hx + 0.06, -hy, hy, 0.10, 0.98),     # headboard
    ]
    for sy in (-1, 1):                                     # pillows
        parts.extend(_swell(-hx + 0.12, -hx + 0.52,
                            sy * 0.10, sy * 0.52, 0.62, 0.76,
                            steps=3, shrink=0.40))
    return CatalogEntry("bed", "床", parts, (222, 214, 200), tall=False)


def _fridge() -> CatalogEntry:
    """Fridge: body, inset door, vertical handle, plinth."""
    w, d, h = 0.70, 0.70, 1.85
    hx, hy = w / 2, d / 2
    parts: list[Part] = [
        (-hx, hx, -hy, hy, 0.06, h),                       # body
        (-hx + 0.005, hx - 0.005, -hy - 0.02, -hy, 0.08, h - 0.01),  # door
        (hx - 0.10, hx - 0.06, -hy - 0.05, -hy - 0.02, 1.10, 1.60),  # handle
        (-hx + 0.04, hx - 0.04, -hy + 0.04, hy - 0.04, 0.0, 0.06),   # plinth
    ]
    return CatalogEntry("fridge", "冰箱", parts, (232, 234, 236), tall=True)


def _plant() -> CatalogEntry:
    """Plant: pot, rim, soil, trunk, three foliage volumes."""
    parts: list[Part] = [
        *[( -0.16 + 0.02 * i, 0.16 - 0.02 * i, -0.16 + 0.02 * i, 0.16 - 0.02 * i,
            0.0 + 0.075 * i, 0.075 * (i + 1)) for i in range(4)],   # tapered pot
        (-0.18, 0.18, -0.18, 0.18, 0.28, 0.33),            # rim
        (-0.15, 0.15, -0.15, 0.15, 0.30, 0.33),            # soil
        (-0.03, 0.03, -0.03, 0.03, 0.33, 0.62),            # trunk
        (-0.30, 0.30, -0.26, 0.26, 0.62, 0.94),            # lower foliage
        (-0.22, 0.24, -0.30, 0.20, 0.88, 1.14),            # upper foliage
        (-0.10, 0.16, -0.12, 0.14, 1.12, 1.30),            # crown
    ]
    return CatalogEntry("plant", "绿植", parts, (104, 154, 96), tall=False)


def _trash() -> CatalogEntry:
    """Bin: body, lid, pedal."""
    parts: list[Part] = [
        (-0.15, 0.15, -0.15, 0.15, 0.0, 0.52),             # body
        (-0.16, 0.16, -0.16, 0.16, 0.52, 0.56),            # lid
        (0.15, 0.19, -0.04, 0.04, 0.02, 0.06),             # pedal
    ]
    return CatalogEntry("trash", "垃圾桶", parts, (176, 178, 172), tall=False)


def _step() -> CatalogEntry:
    """Threshold: low enough for a walking robot, high enough to trip the height band."""
    parts: list[Part] = [
        (-0.50, 0.50, -0.20, 0.20, 0.0, 0.05),             # slab
        (-0.50, 0.50, -0.20, -0.14, 0.05, 0.06),           # nose
    ]
    return CatalogEntry("step", "门槛", parts, (198, 194, 186), tall=False)


_ENTRIES: dict[str, CatalogEntry] = {
    e.kind: e for e in (
        _chair(), _table(), _sofa(), _person(), _cabinet(), _box(),
        _bed(), _fridge(), _plant(), _trash(), _step(),
    )
}

CATALOG: dict[str, CatalogEntry] = _ENTRIES


def get(kind: str) -> CatalogEntry | None:
    return _ENTRIES.get(kind)


def summary() -> list[dict[str, Any]]:
    """Default size and height per kind, for the designer's palette."""
    out = []
    for e in _ENTRIES.values():
        fx0, fx1, fy0, fy1 = e.footprint()
        out.append({
            "kind": e.kind,
            "label": e.label,
            "width_m": round(fx1 - fx0, 2),   # along x
            "depth_m": round(fy1 - fy0, 2),   # along y
            "height_m": round(e.height(), 2),
            "parts": len(e.parts),
            "color": list(e.color),
        })
    return out
