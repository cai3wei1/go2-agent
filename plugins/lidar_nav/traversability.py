"""traversability.py -- robot-impassable / passable region directly from the point cloud.

The semantic map is a *model* (fitted boxes); it can under-estimate an object's width
(measured: table W error -0.65 m), so paths planned on it can go through real furniture.
This module derives the occupancy directly from the accumulated RAW point cloud instead:

  1. project every structural point (world z in [0.05, 2.45]) into the planning grid;
  2. a cell is OCCUPIED if any return falls in it;
  3. a cell is IMPASSABLE if its Euclidean distance to the nearest occupied cell is
     <= robot inflation (0.45 m = body diagonal + margin);
  4. PASSABLE = inside the known room area AND not impassable; UNKNOWN stays impassable.

The result is a planner.Grid, so the existing A* / self-rescue / stand-off code runs on
the cloud-derived passable region unchanged.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.ndimage import distance_transform_edt

import planner as PL

FLOOR_Z_MIN = 0.20  # floor/leg-noise returns sit below 0.20 in the anchored map
Z_MAX = 2.45


def build_raw_grid(points: np.ndarray, base_grid: PL.Grid,
                   inflation_m: Optional[float] = None,
                   floor_z_min: float = FLOOR_Z_MIN,
                   z_max: float = Z_MAX) -> PL.Grid:
    """Occupancy/inflation grid from raw cloud points, aligned with `base_grid`."""
    inflation = base_grid.inflation_m if inflation_m is None else inflation_m
    arr = np.asarray(points, dtype=float)
    w, h = base_grid.width, base_grid.height
    occupied = np.zeros((h, w), dtype=bool)
    if len(arr):
        z = arr[:, 2]
        keep = (z >= floor_z_min) & (z <= z_max)
        arr = arr[keep]
        if len(arr):
            ix = np.floor((arr[:, 0] - base_grid.origin[0]) / base_grid.res).astype(int)
            iy = np.floor((arr[:, 1] - base_grid.origin[1]) / base_grid.res).astype(int)
            ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
            occupied[iy[ok], ix[ok]] = True
    dist = distance_transform_edt(~occupied) * base_grid.res
    known = base_grid.known.copy()
    blocked = occupied | (dist <= inflation)
    if True:
        blocked |= ~known
    return PL.Grid(origin=base_grid.origin, res=base_grid.res, width=w, height=h,
                   occupied=occupied, known=known, blocked=blocked,
                   dist_m=dist, inflation_m=inflation,
                   wall_bbox=base_grid.wall_bbox)


def passable_mask(grid: PL.Grid) -> np.ndarray:
    """Boolean map of the robot-passable region (known & not blocked)."""
    return grid.known & ~grid.blocked


def summarize(grid: PL.Grid) -> dict:
    passable = passable_mask(grid)
    return {"cells_total": int(grid.width * grid.height),
            "cells_known": int(grid.known.sum()),
            "cells_occupied_from_cloud": int(grid.occupied.sum()),
            "cells_impassable": int((grid.known & grid.blocked).sum()),
            "cells_passable": int(passable.sum()),
            "inflation_m": grid.inflation_m,
            "resolution_m": grid.res}
