#!/usr/bin/env python3
"""
selftest_checks.py -- the Python half of the refactor guardrail.

Writes its results to a FILE, not to stdout.

That is not a style preference. Importing our packages calls
`go2_agent.logging_setup.configure_logging()`, which by design sends file
descriptors 1 and 2 to /dev/null and replaces sys.stdout with a stream that
discards everything. It does this because the WebRTC library prints a line per
inbound data-channel frame straight to stdout, and that noise would otherwise
corrupt whatever the caller is producing.

The consequence, learned the hard way: this script can exit 0 having reported
nothing at all, which is indistinguishable from having failed. When run by hand
it worked, because the mute only engages when stdout is NOT a tty -- so it broke
exactly in the automated case it was written for.

Results therefore go to /tmp/selftest_checks.json, and the shell reads the file.
"""
import json
import sys
import traceback
from pathlib import Path

RESULT = Path("/tmp/selftest_checks.json")
DATA = Path("/tmp/selftest_checks_data.txt")

# Kept for the case where the caller really does want the numbers on stdout:
# logging_setup keeps a handle to the genuine console, captured before the mute.
try:
    from go2_agent.logging_setup import _real_console  # type: ignore
except Exception:  # noqa: BLE001
    _real_console = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

out: dict = {}


def record(key: str, value) -> None:
    out[key] = value


try:
    from go2_agent.actions import ACTIONS
    from go2_agent.actions import locomotion as L
    from go2_agent import calibration as c

    record("actions_count", len(ACTIONS))
    record("default_speed", L.DEFAULT_SPEED)
    record("max_distance", L.MAX_DISTANCE)
    record("distance_factor", c.DISTANCE_FACTOR)
    record("angle_factor", c.ANGLE_FACTOR)
    record("seconds_for_1m_at_0.3", round(L._seconds_for(1.0, 0.3), 4))
    record("body_diagonal", round(c.BODY_DIAGONAL_M, 3))
    record("turn_clearance", c.TURN_CLEARANCE_M)

    # Names a directory move could plausibly break.
    from go2_agent.go2_core import Go2Controller, Go2Target  # noqa: F401
    record("go2_core_ok", 1)
    from go2_agent.lidar import Go2Lidar  # noqa: F401
    record("lidar_ok", 1)
    from go2_agent.media import Go2Media  # noqa: F401
    record("media_ok", 1)
    from go2_agent.telemetry import snapshot  # noqa: F401
    record("telemetry_ok", 1)
    from go2_agent.vision import Go2Vision  # noqa: F401
    record("vision_ok", 1)
except Exception:
    record("error", traceback.format_exc().replace("\n", " | ")[:400])

RESULT.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")

DATA.write_text(
    "\n".join(f"{k}={v}" for k, v in out.items()) + "\n", encoding="utf-8")

# Best-effort console copy, for when someone runs this interactively.
if _real_console is not None:
    for k, v in out.items():
        try:
            _real_console(f"  {k}={v}")
        except Exception:  # noqa: BLE001
            break
