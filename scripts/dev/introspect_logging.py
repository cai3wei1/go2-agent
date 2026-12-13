#!/usr/bin/env python3
"""Runtime introspection: who is actually printing the WebRTC noise?"""

import asyncio
import logging
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

from go2_agent.go2_core import Go2Controller, Go2Target          # noqa: E402
from go2_agent import go2_core                                   # noqa: E402

print("=== logging state BEFORE connect ===")
root = logging.getLogger()
print("root.level     :", logging.getLevelName(root.level))
print("root.handlers  :", root.handlers)
print("root.filters   :", root.filters)
for h in root.handlers:
    print("   handler:", h, "level:", logging.getLevelName(h.level),
          "filters:", h.filters, "stream:", getattr(h, "stream", None))
for logname in ("unitree_webrtc_connect",
                "unitree_webrtc_connect.webrtc_datachannel",
                "unitree_webrtc_connect.webrtc_driver",
                "aioice", "aiortc"):
    lg = logging.getLogger(logname)
    print(f"{logname:45s} level={logging.getLevelName(lg.level):8s} "
          f"effective={logging.getLevelName(lg.getEffectiveLevel()):8s} "
          f"propagate={lg.propagate} disabled={lg.disabled}")

print()
print("=== manager logger dict (anything not under the package) ===")
for name in sorted(logging.root.manager.loggerDict):
    if "unitree" in name or "aiortc" in name or "aioice" in name:
        continue
    obj = logging.root.manager.loggerDict[name]
    if isinstance(obj, logging.Logger) and obj.handlers:
        print("  own handlers:", name, obj.handlers)

print()
print("=== is util.print_status patched? ===")
from unitree_webrtc_connect import util as _u, webrtc_driver as _d   # noqa: E402
print("util.print_status   :", _u.print_status.__module__, _u.print_status.__qualname__)
print("driver.print_status :", _d.print_status.__module__, _d.print_status.__qualname__)

print()
print("=== does a library logger actually emit? ===")
logging.getLogger("unitree_webrtc_connect.webrtc_datachannel").info("CANARY-INFO")
logging.getLogger("unitree_webrtc_connect").warning("CANARY-WARN")
print("(if you saw CANARY lines above, the filter is not working)")


async def main():
    print()
    print("=== connecting (watch for noise below this line) ===")
    ctl = Go2Controller(Go2Target(mode="ap"))
    await ctl.connect(timeout=20)
    print("=== connect returned; noise above/below is the thing to kill ===")
    await ctl.disconnect()
    print("=== done ===")


asyncio.run(main())
