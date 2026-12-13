"""
camera.py -- what the virtual dog sees.

## Approach

Perspective projection of the same boxes the lidar uses, drawn back to front. No
rasteriser, no depth buffer: the scene is a few hundred vertical prisms, so sorting
faces by distance and painting them is both simpler and fast enough at 640x360.

Clipping is the one place worth care. A face straddling the near plane cannot simply
be dropped -- a wall you are standing against would vanish, and the agent would be
told the view is clear. Polygons are clipped against the near plane properly
(Sutherland-Hodgman on a single plane), which is a dozen lines and removes a whole
class of "the camera lies about what is in front of it".

## Fidelity, and what it is for

The requirement was "a bit more realistic" than flat colour: shading, a floor
texture, furniture as simple solids. That is what this does. It is deliberately not
photoreal -- the point is that a person looking at the frame can tell a chair from a
cabinet from a doorway, and that the framing changes correctly with posture and FOV.

**No overlay is drawn into the image.** The frame goes to the agent's vision tools, so
anything painted on it would be information the real robot does not have. The
simulator's own debugging view adds its overlays in the browser, over the stream,
not into it.

## Height follows posture

This is why the camera has to be part of the simulator at all: sitting drops the head
from 0.385 m to 0.23 m, which is what makes "sit down to see the tall thing" work. If
the camera height were fixed, that behaviour could not be tested here.
"""
from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from . import textures

from .params import CameraParams
from .world import FLOOR_Z_IN_BODY, Pose, World

# Two lights, fixed to the world rather than the camera so faces change brightness as
# the robot turns -- a real cue for orientation that costs nothing.
#
# One light was not enough: every face it missed came out the same flat grey, which is
# what made the room look like a diagram. A cool fill opposite the key separates those
# faces without brightening the picture overall.
_LIGHT = np.array([0.35, -0.45, 0.82])
_LIGHT = _LIGHT / np.linalg.norm(_LIGHT)
_FILL = np.array([-0.55, 0.62, 0.24])
_FILL = _FILL / np.linalg.norm(_FILL)

_NEAR = 0.08

# Interior palette, all inside the 60-240 sRGB albedo range from the PBR reference.
CEILING_RGB = (247, 245, 241)      # white paint, slightly warm
FLOOR_RGB = (198, 170, 136)        # light oak
WALL_RGB = (238, 234, 228)         # off-white paint
DOOR_RGB = (176, 138, 92)          # honey-stained door
SHADOW_RGB = (146, 136, 124)       # contact shadow: warm grey, never black


def _srgb_to_linear(v: float) -> float:
    """sRGB byte (0-255) -> linear 0..1.

    Shading has to happen here. Multiplying sRGB directly darkens by the 2.2 exponent,
    which is why an early version of this renderer looked gloomy: a face at 40% light
    came out at 40% sRGB instead of 66%.
    """
    s = max(0.0, min(255.0, v)) / 255.0
    return ((s + 0.055) / 1.055) ** 2.4 if s > 0.04045 else s / 12.92


def _linear_to_srgb(lin: float) -> int:
    lin = max(0.0, min(1.0, lin))
    s = 1.055 * (lin ** (1.0 / 2.4)) - 0.055 if lin > 0.0031308 else lin * 12.92
    return int(max(0, min(255, round(s * 255.0))))


_RCAD_RENDERERS: dict = {}
_RCAD_FAILED: set = set()


def _replicacad_backend(world, params: CameraParams):
    """Cached pyrender backend for a scene built from real geometry, or None."""
    marker = getattr(world, "replicacad", None)
    if not marker:
        return None
    scale = max(0.15, min(1.0, float(params.render_scale)))
    w = max(80, int(params.width_px * scale))
    h = max(60, int(params.height_px * scale))
    key = (marker.get("assets"), marker.get("scene"), w, h, round(params.fov_deg, 2))
    if key in _RCAD_RENDERERS:
        return _RCAD_RENDERERS[key]
    if key in _RCAD_FAILED:
        return None
    try:
        from .replicacad_render import Renderer
        backend = Renderer(Path(marker["assets"]), marker["scene"],
                           width=w, height=h, hfov_deg=float(params.fov_deg))
        _RCAD_RENDERERS[key] = backend
        return backend
    except Exception as exc:  # noqa: BLE001
        _RCAD_FAILED.add(key)
        print(f"[camera] ReplicaCAD renderer unavailable ({type(exc).__name__}: {exc}); "
              f"falling back to the flat-shaded renderer")
        return None


def render(world: World, pose: Pose, camera_height_m: float,
           params: CameraParams,
           pitch_deg: float | None = None) -> Image.Image:
    """Render one frame from `pose` at the given camera height."""
    backend = _replicacad_backend(world, params)
    if backend is not None:
        return backend.render(pose.x, pose.y, math.degrees(pose.yaw),
                              camera_height_m, 0.0 if pitch_deg is None else pitch_deg)
    scale = max(0.15, min(1.0, float(params.render_scale)))
    w = max(80, int(params.width_px * scale))
    h = max(60, int(params.height_px * scale))
    focal = (w / 2.0) / math.tan(math.radians(params.fov_deg) / 2.0)

    # Start as ceiling. Any pixel no face covers then reads as ceiling, not as void --
    # the gap between two wall boxes used to show as a black stripe.
    img = Image.new("RGB", (w, h), CEILING_RGB)
    draw = ImageDraw.Draw(img)

    cam = _Camera(pose, camera_height_m, focal, w, h,
                  math.radians(params.pitch_deg if pitch_deg is None else pitch_deg))

    # ---- ceiling above, floor below -------------------------------------
    # The ceiling is a very slightly darker white than the top of the frame so the
    # corner where wall meets ceiling reads, without ever going grey.
    horizon = cam.project_floor_band()
    for y in range(0, max(0, horizon)):
        t = y / max(1, horizon)
        v = 247 - int(10 * t)
        draw.line([(0, y), (w, y)], fill=(v, v - 2, v - 6))

    draw.rectangle([0, horizon, w, h], fill=FLOOR_RGB)
    if params.floor_texture:
        _draw_floor_grid(draw, cam, world)

    # No distance fade. It existed to give depth and instead painted the far floor
    # nearly black; at 640x360 the room's own perspective already carries the depth.

    # ---- cast shadows ----------------------------------------------------
    # Real objects throw a shadow away from the light. Without it furniture sits on the
    # floor like a sticker; the contact shadow alone is not enough.
    _draw_cast_shadows(img, cam, world, horizon)

    # ---- contact shadows -------------------------------------------------
    # One blurred mask for the whole scene: every object standing on the floor gets a
    # dark footprint under it. This is the cue that stops furniture from looking like
    # it floats, and it is a single composite rather than per-object drawing.
    _draw_contact_shadows(img, cam, world)

    # ---- solids ----------------------------------------------------------
    faces = list(_collect_faces(world, cam))
    # Painter's algorithm by NEAREST corner, far to near. Sorting by centroid distance
    # let a long wall (far centroid, near edge) be drawn after the furniture in front of
    # it, which covered the furniture and made the room's perspective look wrong.
    faces.sort(key=lambda f: -f["near"])
    for f in faces:
        pts = cam.project_polygon(f["pts"])
        if pts is None or len(pts) < 3:
            continue
        shade = _shade(f["normal"], f["base"], f.get("tone", 1.0))

        mat = f.get("mat")
        textured = False
        if (mat is not None and len(pts) == 4 and f["depth"] < 8.0
                and _texturable(pts, w, h)):
            # Warp the material tile onto the projected quad, multiply by the lit
            # colour, and paste it through the quad as a mask. Distant or tiny faces
            # keep the flat fill: the texture would cost the same and show nothing.
            textured = _paste_textured(img, pts, shade, mat)

        # No outline at all. A real surface has no dark border -- adjacent faces are
        # separated by their shading and by the occlusion pass below. Outlining every
        # face was the single biggest source of black in the frame.
        if not textured:
            draw.polygon(pts, fill=shade)

        # ---- curvature ------------------------------------------------
        # A box cannot be round, but it can be shaded as if it were: brightness
        # following sqrt(1-(2x-1)^2) across the face reads as a cylinder. Cushions,
        # upholstered arms, the fridge door and the plant pot get this.
        if len(pts) == 4 and f.get("curve"):
            _paste_curve(img, pts, shade, f["curve"])

        # ---- bevel ---------------------------------------------------
        # Real furniture edges catch light. A face in one flat colour reads as a
        # cut-out; a light line along its top edge and a dark one along its bottom cost
        # two draw calls and make the solid look like it has thickness.
        if len(pts) == 4:
            hi = tuple(_linear_to_srgb(min(1.0, _srgb_to_linear(c) * 1.22))
                       for c in shade)
            lo = tuple(_linear_to_srgb(_srgb_to_linear(c) * 0.80) for c in shade)
            top_a, top_b = _edge(pts, light=True)
            bot_a, bot_b = _edge(pts, light=False)
            draw.line([top_a, top_b], fill=hi, width=1)
            draw.line([bot_a, bot_b], fill=lo, width=1)

        # Ambient occlusion: the face redrawn smaller and darker, so edges read as
        # corners instead of as a flat cut-out.
        if len(pts) >= 3:
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            inner = [(cx + (p[0] - cx) * 0.90, cy + (p[1] - cy) * 0.90) for p in pts]
            ao = tuple(_linear_to_srgb(_srgb_to_linear(c) * 0.96) for c in shade)
            draw.polygon(inner, fill=ao)

        # Skirting: the bottom of a wall gets its own darker band.
        if f.get("tag") == "wall" and len(pts) == 4:
            base_col = tuple(_linear_to_srgb(_srgb_to_linear(c) * 0.90) for c in shade)
            lo = _lerp2(pts[0], pts[3], 0.94)
            hi = _lerp2(pts[0], pts[3], 0.86)
            lo2 = _lerp2(pts[1], pts[2], 0.94)
            hi2 = _lerp2(pts[1], pts[2], 0.86)
            draw.polygon([hi, hi2, lo2, lo], fill=base_col)

    return img


def render_jpeg(world: World, pose: Pose, camera_height_m: float,
                params: CameraParams, quality: int = 80,
                pitch_deg: float | None = None) -> bytes:
    backend = _replicacad_backend(world, params)
    if backend is not None:
        return backend.render_jpeg(pose.x, pose.y, math.degrees(pose.yaw),
                                   camera_height_m, quality=quality,
                                   pitch_deg=0.0 if pitch_deg is None else pitch_deg)
    buf = io.BytesIO()
    render(world, pose, camera_height_m, params, pitch_deg=pitch_deg).save(
        buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


# ---------------------------------------------------------------------------
# camera maths
# ---------------------------------------------------------------------------

class _Camera:
    def __init__(self, pose: Pose, height_m: float, focal: float,
                 w: int, h: int, pitch: float) -> None:
        self.x, self.y = pose.x, pose.y
        self.z = height_m
        self.yaw = pose.yaw
        self.pitch = pitch
        self.focal, self.w, self.h = focal, w, h
        self._c, self._s = math.cos(pose.yaw), math.sin(pose.yaw)
        self._cp, self._sp = math.cos(pitch), math.sin(pitch)

    def to_camera(self, wx: float, wy: float, wz: float) -> tuple[float, float, float]:
        """World point -> camera frame (fwd, left, up)."""
        dx, dy = wx - self.x, wy - self.y
        fwd = dx * self._c + dy * self._s
        left = -dx * self._s + dy * self._c
        up = wz - self.z
        # Pitch about the camera's left axis.
        f2 = fwd * self._cp + up * self._sp
        u2 = -fwd * self._sp + up * self._cp
        return f2, left, u2

    def project(self, fwd: float, left: float, up: float) -> tuple[float, float]:
        sx = self.w / 2.0 - self.focal * (left / fwd)
        sy = self.h / 2.0 - self.focal * (up / fwd)
        return sx, sy

    def project_polygon(self, pts3: list[tuple[float, float, float]]
                        ) -> Optional[list[tuple[float, float]]]:
        clipped = _clip_near([self.to_camera(*p) for p in pts3])
        if not clipped or len(clipped) < 3:
            return None
        return [self.project(f, l, u) for f, l, u in clipped]

    def project_floor_band(self) -> int:
        """Screen row where the floor starts (i.e. the horizon)."""
        if abs(self.pitch) < 1e-6:
            return self.h // 2
        # Straight ahead at the horizon: a point infinitely far on the floor plane.
        fwd, left, up = 1000.0, 0.0, -self.z
        f2 = fwd * self._cp + up * self._sp
        u2 = -fwd * self._sp + up * self._cp
        if f2 <= 0:
            return self.h // 2
        _, sy = self.project(f2, left, u2)
        return int(max(0, min(self.h, sy)))


def _clip_near(poly: list[tuple[float, float, float]]
               ) -> list[tuple[float, float, float]]:
    """Sutherland-Hodgman against `fwd >= _NEAR`.

    Dropping faces that cross the near plane is tempting and wrong: a wall the robot
    is standing against is exactly the thing most likely to straddle it, and losing it
    would show the agent an empty room.
    """
    if not poly:
        return []
    out: list[tuple[float, float, float]] = []
    n = len(poly)
    for i in range(n):
        cur = poly[i]
        nxt = poly[(i + 1) % n]
        cur_in = cur[0] >= _NEAR
        nxt_in = nxt[0] >= _NEAR
        if cur_in:
            out.append(cur)
        if cur_in != nxt_in:
            t = (_NEAR - cur[0]) / (nxt[0] - cur[0])
            out.append((_NEAR,
                        cur[1] + t * (nxt[1] - cur[1]),
                        cur[2] + t * (nxt[2] - cur[2])))
    return out


# ---------------------------------------------------------------------------
# scene -> faces
# ---------------------------------------------------------------------------

# Corners are ordered bottom plane (0-3) then top plane (4-7), each going
# (-x,-y), (+x,-y), (+x,+y), (-x,+y). The normals must match THAT order.
#
# The first version had them shifted by one pair -- the bottom was labelled -x, the
# top +x, and the two vertical sides +-z. Compilation was fine and the frame came out
# as a flat grey rectangle, because every vertical face failed the back-face test and
# was culled: the room was invisible. Wall faces are vertical, so *nothing* drew.
_BOX_FACES = (
    ((0, 1, 2, 3), (0, 0, -1)),   # bottom
    ((4, 5, 6, 7), (0, 0, 1)),    # top
    ((0, 1, 5, 4), (0, -1, 0)),   # -y
    ((2, 3, 7, 6), (0, 1, 0)),    # +y
    ((0, 3, 7, 4), (-1, 0, 0)),   # -x
    ((1, 2, 6, 5), (1, 0, 0)),    # +x
)


def _box_corners(b) -> list[tuple[float, float, float]]:
    c, s = math.cos(b.angle), math.sin(b.angle)
    out = []
    for lx, ly, lz in ((-b.hx, -b.hy, b.z0), (b.hx, -b.hy, b.z0),
                       (b.hx, b.hy, b.z0), (-b.hx, b.hy, b.z0),
                       (-b.hx, -b.hy, b.z1), (b.hx, -b.hy, b.z1),
                       (b.hx, b.hy, b.z1), (-b.hx, b.hy, b.z1)):
        out.append((b.cx + lx * c - ly * s, b.cy + lx * s + ly * c, lz))
    return out


def _collect_faces(world: World, cam: _Camera) -> Iterable[dict[str, Any]]:
    """Visible faces with a base colour and a world-space normal."""
    from . import catalog

    for box in world.boxes():
        corners = _box_corners(box)
        entry = catalog.get(box.kind)
        base = entry.color if entry else (150, 152, 156)
        if box.tag == "wall":
            base = WALL_RGB
        elif box.tag == "door":
            base = DOOR_RGB
        cc, ss = math.cos(box.angle), math.sin(box.angle)
        for idx, nrm in _BOX_FACES:
            n_world = np.array([nrm[0] * cc - nrm[1] * ss,
                                nrm[0] * ss + nrm[1] * cc,
                                nrm[2]])
            pts = [corners[i] for i in idx]
            cen = np.mean(np.array(pts), axis=0)
            # Back-face cull: the face is drawn only if it looks toward the camera.
            view = np.array([cam.x - cen[0], cam.y - cen[1], cam.z - cen[2]])
            if float(np.dot(n_world, view)) <= 0.0:
                continue
            depth = float(np.linalg.norm(view))
            if depth > 22.0:
                continue
            # Distance to the NEAREST corner: the correct painter's-algorithm key for
            # large surfaces. A long wall has a far centroid and a near edge, so sorting
            # by centroid drew the wall after the furniture in front of it and covered
            # it -- which is what made the room's perspective look wrong.
            eye = np.array([cam.x, cam.y, cam.z])
            near = min(float(np.linalg.norm(np.array(p, dtype=float) - eye)) for p in pts)
            # Lower parts slightly darker (legs sit in their own shade under a seat),
            # plus a small deterministic per-object jitter so identical furniture is
            # not identically coloured.
            jitter = ((hash((round(box.cx, 2), round(box.cy, 2))) % 7) - 3) * 0.012
            tone = 0.90 + min(0.16, box.z0 * 0.13) + jitter
            yield {"pts": pts, "depth": depth, "near": near, "normal": n_world,
                   "base": base,
                   "tone": tone, "tag": box.tag,
                   "mat": textures.material_for(box.kind, box.tag),
                   "curve": CURVED_KINDS.get(box.kind)}


def _lerp2(a, b, t: float):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


# Colours that get wood grain. Chairs and tables only; the sofa is fabric.
_WOOD_COLOURS = {(198, 154, 104), (178, 136, 92), (206, 172, 116)}


def _shade(normal: np.ndarray, base: tuple[int, int, int],
           tone: float = 1.0) -> tuple[int, int, int]:
    """Lambert in linear space, encoded back to sRGB.

    Ambient is generous (0.55) because an interior with one window is mostly bounce
    light; a physically honest 0.1 ambient looks like a cellar.
    """
    key = max(0.0, float(np.dot(normal, _LIGHT)))
    fill = max(0.0, float(np.dot(normal, _FILL)))
    k = (0.55 + 0.55 * key + 0.18 * fill) * tone
    return (_linear_to_srgb(_srgb_to_linear(base[0]) * k),
            _linear_to_srgb(_srgb_to_linear(base[1]) * k),
            _linear_to_srgb(_srgb_to_linear(base[2]) * k))


CURVED_KINDS = {"sofa": 0.46, "fridge": 0.34, "trash": 0.40, "plant": 0.30,
                "bed": 0.30, "person": 0.24}


def _paste_curve(img: Image.Image, pts, shade, strength: float) -> None:
    """Cylindrical shading across a face, composited through its polygon."""
    w, h = img.size
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0 = int(max(0, min(xs)))
    y0 = int(max(0, min(ys)))
    x1 = int(min(w, max(xs)))
    y1 = int(min(h, max(ys)))
    cw, ch = x1 - x0, y1 - y0
    if cw <= 2 or ch <= 2:
        return

    strip = Image.new("L", (cw, 1), 0)
    px = strip.load()
    for i in range(cw):
        t = 2.0 * i / max(1, cw - 1) - 1.0
        k = 1.0 - strength + strength * math.sqrt(max(0.0, 1.0 - t * t))
        px[i, 0] = int(max(0.0, min(1.0, k)) * 255)
    ramp = strip.resize((cw, ch), Image.BILINEAR)
    ramp_rgb = Image.merge("RGB", (ramp, ramp, ramp))

    # Multiply the pixels ALREADY on the canvas. Painting a flat shade here would erase
    # the texture that was just applied -- which is why curved objects looked flat.
    region = img.crop((x0, y0, x1, y1))
    shaped = ImageChops.multiply(region, ramp_rgb)

    mask = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(mask).polygon([(p[0] - x0, p[1] - y0) for p in pts], fill=255)
    img.paste(shaped, (x0, y0), mask)


def _edge(pts, light: bool):
    """The pair of corners forming the face's upper (light) or lower (dark) edge."""
    ordered = sorted(range(4), key=lambda i: pts[i][1])
    if light:
        return pts[ordered[0]], pts[ordered[1]]
    return pts[ordered[2]], pts[ordered[3]]


def _texturable(pts, w: int, h: int) -> bool:
    """Is this face a good candidate for a warped texture?

    Two conditions, both learned from a frame that came out 30% pure black:

      * every corner must be inside the frame (with a margin). A wall the camera is
        almost touching projects far outside, and clamping its crop to the canvas makes
        `Image.transform` fill most of that crop with black -- which the polygon mask
        then pastes onto the whole face.
      * it must not cover more than a quarter of the frame; at that size the texture is
        stretched beyond anything recognisable, and the cost is highest exactly where it
        shows least.
    """
    margin_x, margin_y = w * 0.25, h * 0.25
    for x, y in pts:
        if not (-margin_x <= x <= w + margin_x):
            return False
        if not (-margin_y <= y <= h + margin_y):
            return False
    if _quad_area(pts) > 0.25 * w * h:
        return False
    return _quad_area(pts) > 120.0


def _order_quad(pts):
    """Return the four corners in a consistent cyclic order, starting near top-left."""
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    ordered = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    start = min(range(len(ordered)),
                key=lambda i: ordered[i][0] + ordered[i][1])
    return ordered[start:] + ordered[:start]


def _quad_area(pts) -> float:
    """Shoelace area of the projected quad, in pixels."""
    a = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


def _paste_textured(img: Image.Image, pts, shade, mat: str) -> bool:
    """Warp the material tile onto the quad, lit by `shade`, and paste it.

    Returns False when the face lies outside the canvas, so the caller can fall back
    to the flat fill.
    """
    w, h = img.size
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, y0 = int(max(0, min(xs))), int(max(0, min(ys)))
    x1, y1 = int(min(w, max(xs))), int(min(h, max(ys)))
    cw, ch = x1 - x0, y1 - y0
    if cw <= 1 or ch <= 1:
        return False

    tile = textures.tile(mat)
    # Repeat the tile 3x3: one tile stretched across a 1.2 m table top makes features
    # as large as the table, which reads as a shading gradient rather than as grain.
    if _quad_area(pts) > 6000.0:
        tile = Image.new("RGB", (tile.size[0] * 3, tile.size[1] * 3))
        for iy in range(3):
            for ix in range(3):
                tile.paste(textures.tile(mat), (ix * tile.size[0] // 3,
                                                iy * tile.size[1] // 3))
        tile = tile.resize((tile.size[0], tile.size[1]))
    tw, th = tile.size
    # QUAD maps the tile's four corners onto the quad in order: (0,0) -> q0,
    # (tw,0) -> q1, (tw,th) -> q2, (0,th) -> q3.
    #
    # The corners MUST be in a consistent cyclic order. Passing a face's projected
    # vertices straight through gave self-intersecting quads for some windings, and
    # PIL fills everything outside such a quad with pure black -- which then got pasted
    # onto the face through the mask. Sorting by angle around the centroid and starting
    # at the corner nearest the top left guarantees a clean convex quad.
    ordered = _order_quad(pts)
    quad = []
    for p in ordered:
        quad.append(p[0] - x0)
        quad.append(p[1] - y0)

    warped = tile.transform((cw, ch), Image.QUAD, quad,
                            resample=Image.BILINEAR)
    lit = ImageChops.multiply(warped, Image.new("RGB", (cw, ch), shade))

    # Repair: anything the transform left black becomes the face's flat shade. The
    # transform cannot be trusted at the quad boundary, and a black fringe reads as a
    # broken renderer, not as a material.
    blank = lit.convert("L").point(lambda v: 255 if v < 8 else 0)
    if blank.getbbox() is not None:
        lit = Image.composite(Image.new("RGB", (cw, ch), shade), lit, blank)

    mask = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(mask).polygon(quad, fill=255)
    img.paste(lit, (x0, y0), mask)
    return True


def _draw_cast_shadows(img: Image.Image, cam, world, horizon: int) -> None:
    """Project every box's footprint along the light and blur the union onto the floor."""
    w, h = img.size
    if horizon >= h:
        return
    # Lateral offset of the shadow per metre of height. The key light is high, so a
    # 1 m tall object throws its shadow roughly 0.5 m.
    k = 0.55
    ox, oy = -_LIGHT[0] * k, -_LIGHT[1] * k

    layer = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(layer)
    for box in world.boxes():
        if box.z1 < 0.05:
            continue
        top = []
        for x, y in box.corners():
            top.append((x + ox * box.z1, y + oy * box.z1))
        poly = cam.project_polygon([(x, y, 0.004) for x, y in top])
        if poly and len(poly) >= 3:
            draw.polygon(poly, fill=120)

    if layer.getbbox() is None:
        return
    layer = layer.filter(ImageFilter.GaussianBlur(4))
    img.paste(Image.new("RGB", (w, h), (152, 142, 130)), (0, 0), layer)


def _draw_contact_shadows(img: Image.Image, cam: _Camera,
                          world: World) -> None:
    """A soft dark footprint under everything resting on the floor."""
    w, h = img.size
    mask = Image.new("L", (w, h), 0)
    md = ImageDraw.Draw(mask)
    drew = False
    for box in world.boxes():
        # Only things that actually touch the ground cast one.
        if box.z0 > 0.03 or box.tag == "wall":
            continue
        # _box_corners returns (x, y, z) triples, not pairs.
        corners = [(c[0], c[1], 0.0) for c in _box_corners(box)[:4]]
        # Reject anything straddling the near plane BEFORE projecting. Clipping such a
        # footprint pushes its vertices out to enormous screen coordinates, and because
        # all shadows share one mask, a single bad wall blacks out the whole frame.
        if any(cam.to_camera(x, y, z)[0] < _NEAR * 2.0 for x, y, z in corners):
            continue
        pts = cam.project_polygon(corners)
        if pts and len(pts) >= 3:
            md.polygon(pts, fill=120)
            drew = True
    if not drew:
        return
    mask = mask.filter(ImageFilter.GaussianBlur(max(1, int(w * 0.006))))
    img.paste(Image.new("RGB", (w, h), SHADOW_RGB), (0, 0), mask)


def _draw_floor_grid(draw: ImageDraw.ImageDraw, cam: _Camera,
                     world: World) -> None:
    """A world-aligned grid, projected.

    Gives distance cues that flat colour cannot: parallel lines converging to the
    horizon are the strongest depth signal in a single image, and they make the
    picture read as a room rather than as flat rectangles.
    """
    step = 0.5
    span = 8.0
    x0 = math.floor((cam.x - span) / step) * step
    y0 = math.floor((cam.y - span) / step) * step
    n = int(2 * span / step) + 1
    # Enough contrast to read as a texture, faint enough not to look like walls.
    col = (124, 118, 108)
    for i in range(n):
        for fixed_x in (True, False):
            a = (x0 + i * step, y0, 0.0) if fixed_x else (x0, y0 + i * step, 0.0)
            b = ((x0 + i * step, y0 + 2 * span, 0.0) if fixed_x
                 else (x0 + 2 * span, y0 + i * step, 0.0))
            seg = _clip_near([cam.to_camera(*a), cam.to_camera(*b)])
            if len(seg) == 2:
                p1 = cam.project(*seg[0])
                p2 = cam.project(*seg[1])
                draw.line([p1, p2], fill=col, width=1)
