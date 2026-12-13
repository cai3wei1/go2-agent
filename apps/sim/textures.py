"""
textures.py -- procedural surface tiles for the camera renderer.

## Where the look comes from

Three ideas, all from references rather than invented:

  * wood -- concentric sine rings with a lower-frequency wobble, the standard
    procedural wood formula (Graphics & Visualization, Theoharis et al.;
    also the basis of Radiance's woodtex.cal which was unreachable today);
  * fabric -- a plain weave: alternating warp/weft blocks with a small deterministic
    thread jitter so the rows do not look painted on;
  * metal -- vertical brushed streaks, i.e. brightness varying along one axis.

The tiles are plain RGB textures. Shading is applied afterwards by multiplying the tile
by the face's lit colour (linear-space values), so the texture and the lighting compose
correctly instead of fighting.

## Why tiles and QUAD transform

PIL can map an image onto a quadrilateral with `Image.transform(..., Image.QUAD, ...)`,
which is exactly what a perspective face needs. Tiles are generated once per material and
cached; per frame each large-enough face pays one transform + one multiply, and distant
or tiny faces stay flat-shaded.
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image

_TILE_CACHE: dict[str, Image.Image] = {}
_TILE_SIZE = 56


def _wood(size: int) -> Image.Image:
    """Sine rings with a lower-frequency wobble, as luminance only."""
    img = Image.new("RGB", (size, size))
    px = img.load()
    for y in range(size):
        for x in range(size):
            r = math.hypot(x - size * 0.32, y - size * 0.55)
            rings = 0.5 + 0.5 * math.sin(r * 0.55 + 1.1 * math.sin(r * 0.16))
            grain = 0.5 + 0.5 * math.sin(x * 0.85 + y * 1.7)
            # 205..245: the pattern reads, the surface stays light.
            v = 205 + 30 * rings + 10 * grain
            px[x, y] = (int(v), int(v * 0.995), int(v * 0.985))
    return img


def _fabric(size: int) -> Image.Image:
    """Plain weave: alternating warp and weft, 4 px per thread."""
    img = Image.new("RGB", (size, size))
    px = img.load()
    for y in range(size):
        for x in range(size):
            p = ((x // 4) + (y // 4)) % 2
            jitter = 3 * math.sin(x * 1.3 + y * 2.1)
            v = (232 if p else 210) + jitter
            px[x, y] = (int(v * 0.99), int(v), int(v * 1.01))
    return img


def _metal(size: int) -> Image.Image:
    """Brushed finish: brightness stripes along one axis."""
    img = Image.new("RGB", (size, size))
    px = img.load()
    for y in range(size):
        for x in range(size):
            v = 228 + 14 * math.sin(x * 1.15 + y * 0.35)
            px[x, y] = (int(v), int(v), int(min(255, v + 3)))
    return img


def _plaster(size: int) -> Image.Image:
    """Fine granular noise, the texture of painted plaster."""
    img = Image.new("RGB", (size, size))
    px = img.load()
    for y in range(size):
        for x in range(size):
            v = 236 + 6 * math.sin(x * 2.3) * math.sin(y * 3.1)
            px[x, y] = (int(v), int(v), int(v * 0.995))
    return img


def _leaf(size: int) -> Image.Image:
    """Leaf mottle: soft blotches."""
    img = Image.new("RGB", (size, size))
    px = img.load()
    for y in range(size):
        for x in range(size):
            v = 214 + 18 * math.sin(x * 1.4 + y * 1.4)
            px[x, y] = (int(v * 0.97), int(v), int(v * 0.95))
    return img


# Real albedo maps, from the Khronos glTF sample assets (GitHub).
# Source models are noted so the licence of each can be checked before redistribution.
ASSETS = Path(__file__).resolve().parent / "assets"
_ASSET_FILES = {
    "wood": "wood.jpg",            # Models/ChairDamaskPurplegold ... chair_wood_albedo
    "fabric": "fabric.png",        # Models/SheenChair ... chair_fabric_albedo
    "metal": "metal.png",          # Models/MetalRoughSpheres ... Spheres_BaseColor
    "floor": "floor.jpg",          # Models/CompareAlphaCoverage ... FloorBaseColor
}
# Materials with no photographic map keep the procedural generator.
_NEUTRAL_MEAN = 225.0
_NEUTRAL_RANGE = (150.0, 255.0)


def _as_modulation(img, mean: float = _NEUTRAL_MEAN) -> tuple:
    """Turn an albedo map into a brightness modulation around `mean`.

    Multiplying two mid-tone images darkens by the product of both, which is how the
    furniture ended up black. Keeping the tile near white and low-contrast means
    multiply() modulates the surface instead of repainting it.
    """
    lo, hi = _NEUTRAL_RANGE
    grey = img.convert("L")
    px = list(grey.getdata())
    m = sum(px) / max(1, len(px))
    out = []
    for v in px:
        n = mean + (v - m) * 1.20
        n = lo if n < lo else hi if n > hi else n
        out.append(int(n))
    tile = Image.new("RGB", grey.size)
    tile.putdata([(v, v, v) for v in out])
    return tile


def _load_asset(mat: str):
    name = _ASSET_FILES.get(mat)
    if not name:
        return None
    path = ASSETS / name
    if not path.exists():
        return None
    try:
        img = Image.open(path).convert("RGB")
    except Exception:
        return None
    # 128 px is plenty: faces are at most a few hundred pixels across.
    if max(img.size) > 128:
        img = img.resize((128, 128), Image.LANCZOS)
    base = _as_modulation(img)
    return _add_detail(base, mat)


def _add_detail(tile, mat: str):
    """Add the structure the albedo map does not carry.

    A painted chair texture is nearly uniform: it gives the base tone and a little
    mottling, nothing that reads as grain. So the grain is generated and added on top --
    two sine fields, one along the surface and one across it, which is what a sawn board
    looks like. The sofa's fabric map is smooth satin with no motif, so a woven pattern
    with a small damask lattice is added the same way.
    """
    width, height = tile.size
    px = tile.load()
    for y in range(height):
        for x in range(width):
            if mat == "wood":
                grain = (20.0 * math.sin(x * 0.62 + y * 2.20)
                         + 11.0 * math.sin(x * 2.90 + y * 0.40)
                         + 7.0 * math.sin(y * 0.20))
                n = px[x, y][0] + grain
                r, g, b = n, n * 0.90, n * 0.78
            elif mat == "fabric":
                weave = 13.0 if ((x // 4) + (y // 4)) % 2 else -7.0
                dx = abs(((x % 24) - 12) / 12.0)
                dy = abs(((y % 24) - 12) / 12.0)
                damask = 14.0 if dx + dy < 0.62 else 0.0
                n = px[x, y][0] + weave + damask
                r, g, b = n * 0.97, n, n * 1.01
            else:
                return tile
            lim = lambda v: int(max(0, min(255, v)))
            px[x, y] = (lim(r), lim(g), lim(b))
    return tile


_GENERATORS = {"wood": _wood, "fabric": _fabric, "metal": _metal,
               "plaster": _plaster, "leaf": _leaf}


def material_for(kind: str, tag: str) -> str | None:
    """Which surface material an object part gets, if any."""
    if tag == "wall":
        return "plaster"
    if kind in ("chair", "table", "bed", "cabinet", "box", "door"):
        return "wood"
    if kind == "sofa":
        return "fabric"
    if kind in ("fridge", "trash", "step"):
        return "metal"
    if kind == "plant":
        return "leaf"
    return None


def tile(mat: str) -> Image.Image:
    """The material tile: a real albedo map when one is available, else procedural."""
    if mat not in _TILE_CACHE:
        loaded = _load_asset(mat)
        if loaded is not None:
            _TILE_CACHE[mat] = loaded
        elif mat in _GENERATORS:
            _TILE_CACHE[mat] = _GENERATORS[mat](_TILE_SIZE)
        else:
            _TILE_CACHE[mat] = _plaster(_TILE_SIZE)
    return _TILE_CACHE[mat]
