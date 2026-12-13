"""
actions -- the dog's skill catalogue.

Everything the robot can be *asked* to do lives here, one plain async function
per action, registered with a `@action(...)` decorator that carries its
description, parameter units and safety bounds.

    from go2_agent.actions import ACTIONS, run_action, list_actions

    result = await run_action(go2, "walk_forward", {"distance": 1.5, "speed": 0.3})
    print(result)          # walk_forward: ok 向前走了 1.5 米 [duration_s=5.1, dx=1.42, ...]

Two ways to call, on purpose:

  * `run_action(go2, name, params)` -- the safe path. It clamps parameters to
    the spec's bounds, gates dangerous actions behind a confirmation callback,
    measures the outcome, and guarantees the dog is stopped afterwards.
  * the function itself, e.g. `walk_forward(go2, distance=1.0)` -- for direct
    use inside another action or a test.

Layer rule: actions import `go2_core`; `go2_core` never imports actions.

Importing this package pulls in the submodules below, which is what actually
populates the registry (the decorator runs at import time).
"""

from __future__ import annotations

# Registry machinery
from .registry import (  # noqa: F401
    ACTIONS,
    ActionResult,
    ActionSpec,
    action,
    get,
    list_actions,
    run_action,
    run_plan,
)

# Importing these modules registers their actions as a side effect. Keep the
# list explicit rather than globbing, so an accidental new file cannot inject
# actions silently.
from . import posture      # noqa: F401,E402
from . import locomotion   # noqa: F401,E402
from . import tricks       # noqa: F401,E402
from . import compound     # noqa: F401,E402

__all__ = [
    "ACTIONS",
    "ActionResult",
    "ActionSpec",
    "action",
    "get",
    "list_actions",
    "run_action",
    "run_plan",
]
