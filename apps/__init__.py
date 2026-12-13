"""
apps -- the runnable services, as opposed to the reusable library.

The split is deliberate and it is what the top level could not express before:

    go2_agent/    a library. Import it. It knows nothing about HTTP servers,
                  about which port anything listens on, or about who started it.
    apps/         programs. Each one is started, listens somewhere, and reads
                  configuration. They import the library; the library never
                  imports them.

    apps/agent      natural-language agent, HTTP :8000
    apps/driver     robot driver, owns the single WebRTC session, HTTP :8800
    apps/sim        a virtual Go2 that implements the same controller interface
    apps/sim_web    the simulator's own browser UI (a Node project)

`sim` sits here rather than in the library because it is a substitute for
hardware, not a capability: `apps/driver` imports it only when started with
--sim. Keeping it out of `go2_agent` means importing the library never pulls in
simulation code.

The frontends are separate Node projects and are not Python packages, so they
are imported by nothing here. `web/` stays at the top level because it is the
product; `apps/sim_web` is a development tool for the simulator.

Why this package exists at all: without it, `python -m apps.agent.main` would
not resolve, and `apps.sim` would not be importable from `apps.driver`.
"""

from __future__ import annotations

__all__ = ["agent", "driver", "sim"]
