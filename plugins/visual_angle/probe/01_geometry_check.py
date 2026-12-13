"""01_geometry_check.py -- verify the closed-form vanishing-point relation against the
simulator's own pinhole projection.

This is NOT a performance evaluation on simulated pictures (that data source was
ruled out).  It is a pure maths check: the same camera model that renders the
simulator's frames maps two known world lines to two image lines; their intersection
must sit exactly at the column the closed form predicts,

    u = cx + f * tan(psi - theta),     f = (W/2) / tan(fov_h / 2)

so the formula, the focal length derived from the measured 95.33 deg horizontal FOV
and the principal point are all verified to numerical precision, independently of any
line detector.

Run:
    cd /home/student/go2-agent
    myenv/bin/python plugins/visual_angle/probe/01_geometry_check.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, "/home/student/go2-agent")

from apps.sim import camera as cam              # noqa: E402
from apps.sim.params import SimParams           # noqa: E402
from apps.sim.world import Pose                 # noqa: E402

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

CAM = SimParams.load_or_default().camera
W = int(CAM.width_px * CAM.render_scale)
H = int(CAM.height_px * CAM.render_scale)
F = (W / 2.0) / math.tan(math.radians(CAM.fov_deg) / 2.0)
CX, CY = W / 2.0, H / 2.0
HEIGHT = CAM.standing_height_m


def wrap_pi(a: float) -> float:
    a = math.fmod(a + math.pi, 2.0 * math.pi)
    if a <= 0.0:
        a += 2.0 * math.pi
    return a - math.pi


def line_of(p1, p2):
    """Normal form a*x + b*y + c = 0, (a, b) unit."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    L = math.hypot(dx, dy) or 1e-9
    nx, ny = dy / L, -dx / L
    rho = p1[0] * nx + p1[1] * ny
    return nx, ny, -rho


def main():
    rep = {
        "note": "geometry-only check; the simulator is used as an exact pinhole "
                "projector, not as an evaluation dataset",
        "frame_px": [W, H],
        "fov_h_deg": CAM.fov_deg,
        "focal_px": round(F, 6),
        "principal_point_px": [CX, CY],
        "f_formula": "f = (W/2)/tan(fov_h/2) = %.3f / %.6f"
                     % (W / 2.0, math.tan(math.radians(CAM.fov_deg) / 2.0)),
        "lines": {
            "x_family(theta=0deg)": [[-4.44, -2.94, 0.0], [4.44, -2.94, 0.0]],
            "y_family(theta=90deg)": [[4.44, -2.94, 0.0], [4.44, 2.94, 0.0]],
            "vertical": [[0.15, 0.15, 0.0], [0.15, 0.15, 2.05]],
        },
        "checks": [],
    }
    for psi_deg in (-80.0, -35.0, 0.0, 20.0, 45.0, 80.0):
        psi = math.radians(psi_deg)
        c = cam._Camera(Pose(0.0, 0.0, psi), HEIGHT, F, W, H, 0.0)
        for name, (p1, p2) in rep["lines"].items():
            got = c.project_polygon([p1, p2])
            if got is None or len(got) < 2:
                continue
            (x1, y1), (x2, y2) = got[0], got[1]
            a, b, cc = line_of((x1, y1), (x2, y2))
            u_proj = (y1 - CY) * 0.0  # placeholder to keep flake quiet
            if abs(a) < 1e-9:
                u_proj = None
            else:
                u_proj = -(b * CY + cc) / a
            if name.startswith("x_family"):
                theta = 0.0
            elif name.startswith("y_family"):
                theta = math.pi / 2.0
            else:
                theta = None
            if theta is None:
                rep["checks"].append({"yaw_deg": psi_deg, "line": name,
                                      "kind": "vertical (VP at infinity)",
                                      "img_dir_deg": round(math.degrees(math.atan2(y2 - y1, x2 - x1)), 4)})
                continue
            d = wrap_pi(psi - theta)
            u_form = CX + F * math.tan(d)
            rep["checks"].append({
                "yaw_deg": psi_deg, "line": name,
                "u_projected": round(u_proj, 6), "u_formula": round(u_form, 6),
                "diff_px": round(u_proj - u_form, 9)})
    diffs = [abs(c["diff_px"]) for c in rep["checks"] if "diff_px" in c]
    rep["max_abs_diff_px"] = max(diffs) if diffs else None
    rep["n_checked"] = len(diffs)
    (OUT / "01_geometry_check.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["01_geometry_check -- formula vs the simulator's exact pinhole projection",
             "frame %dx%d, fov_h=%.2f deg, f=%.6f px, c=(%.1f, %.1f)"
             % (W, H, CAM.fov_deg, F, CX, CY), ""]
    for c in rep["checks"]:
        if "diff_px" in c:
            lines.append("  yaw=%+6.1f  %-22s u_proj=%14.6f  u_formula=%14.6f  diff=%.3e px"
                         % (c["yaw_deg"], c["line"], c["u_projected"], c["u_formula"],
                            c["diff_px"]))
        else:
            lines.append("  yaw=%+6.1f  %-22s %s" % (c["yaw_deg"], c["line"], c["kind"]))
    lines += ["", "max |diff| over %d checks: %.3e px"
              % (rep["n_checked"], rep["max_abs_diff_px"])]
    (OUT / "01_geometry_check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
