"""
registry.py -- the action catalogue: what the dog can be asked to do.

This is the seam between "code that drives the robot" and "something that
picks an action", whether that is a CLI, a script, or an LLM doing function
calling. One decorator declares an action's implementation, its human-facing
description, its parameters with units, and its safety envelope -- so there is
a single place to read when asking "what can this robot do, and how far am I
allowed to push it".

Design rules that keep this from rotting:

  * Actions are plain `async def`s whose FIRST argument is the Go2Controller.
    No classes, no globals -- that shape is exactly what function-calling
    wants, and it can be tested against a dry-run controller.
  * The dependency arrow points one way: actions -> core. `go2_core` never
    imports this package.
  * Parameters are expressed in human units (metres, not seconds). The
    distance/duration conversion and clamping live inside the action.
  * Every action ends with the robot stopped, even when it raises.
  * Every action reports MEASURED telemetry, not just "ok". A caller that only
    learns "done" cannot tell "walked 2 m" from "stood still", which is
    precisely the failure we hit when `Move` at 10 Hz silently did nothing.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from ..go2_core import Go2Controller, clamp

# An action implementation: (controller, **params) -> ActionResult
ActionFn = Callable[..., Awaitable["ActionResult"]]

# Called before an action marked `dangerous=True` runs. Must return True to
# proceed. The Agent layer will supply a real prompt; the CLI passes one too.
ConfirmFn = Callable[["ActionSpec", dict], Awaitable[bool]]
# Called for every action with its name/params, for logging and UI.
EventFn = Callable[[str, dict], None]

ACTIONS: dict[str, "ActionSpec"] = {}


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------

@dataclass
class ActionResult:
    """What happened, expressed so a caller can reason about it.

    `measured` is the point of this class: displacement, duration, battery --
    numbers a language model can compare against what it asked for, and that a
    human can sanity-check in a log.
    """

    action: str
    ok: bool = True
    message: str = ""
    measured: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    elapsed: float = 0.0
    telemetry_before: dict[str, Any] = field(default_factory=dict)
    telemetry_after: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form (telemetry is trimmed -- it is bulky)."""
        return {
            "action": self.action,
            "ok": self.ok,
            "message": self.message,
            "measured": self.measured,
            "error": self.error,
            "elapsed": round(self.elapsed, 3),
        }

    def __str__(self) -> str:
        state = "ok" if self.ok else f"FAILED ({self.error})"
        detail = ", ".join(f"{k}={v}" for k, v in self.measured.items())
        return f"{self.action}: {state} {self.message} [{detail}]".strip()


# --------------------------------------------------------------------------
# spec + decorator
# --------------------------------------------------------------------------

@dataclass
class ActionSpec:
    name: str
    fn: ActionFn
    description: str
    params: dict[str, str] = field(default_factory=dict)      # name -> "类型, 说明"
    params_zh: dict[str, str] = field(default_factory=dict)   # name -> 中文说明
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)
    dangerous: bool = False
    # Whether `run_action` should send StopMove after this action.
    #
    # True for anything that issues velocity commands: the robot must not be left
    # walking. False for postures and one-shot gestures, because StopMove on this
    # firmware also drops the robot out of a static pose -- measured: a sitting
    # dog stands up within 0.5 s of receiving it.
    settles: bool = True
    module: str = ""

    # -- introspection used by an Agent's tool schema ---------------------

    def signature(self) -> dict[str, Any]:
        """Parameter schema, derived from the real function signature.

        Types come from the annotations, defaults from the defaults, so the
        schema cannot drift away from the implementation.
        """
        sig = inspect.signature(self.fn)
        out: dict[str, Any] = {}
        for pname, param in sig.parameters.items():
            if pname in ("go2", "self"):
                continue
            annotation = param.annotation
            if annotation is inspect.Parameter.empty:
                kind = "any"
            elif annotation in (int, float):
                kind = "number"
            elif annotation is bool:
                kind = "boolean"
            elif annotation is str:
                kind = "string"
            else:
                kind = getattr(annotation, "__name__", "any")
            item: dict[str, Any] = {
                "type": kind,
                "description": self.params_zh.get(pname) or self.params.get(pname, ""),
            }
            if param.default is not inspect.Parameter.empty:
                item["default"] = param.default
            if pname in self.bounds:
                item["minimum"], item["maximum"] = self.bounds[pname]
            out[pname] = item
        return out

    def tool_schema(self) -> dict[str, Any]:
        """OpenAI-style function-calling schema for this action."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.signature(),
                    "required": [
                        n for n, p in inspect.signature(self.fn).parameters.items()
                        if n not in ("go2", "self")
                        and p.default is inspect.Parameter.empty
                    ],
                },
            },
        }


def action(
    name: str,
    description: str,
    params: Optional[dict[str, str]] = None,
    params_zh: Optional[dict[str, str]] = None,
    bounds: Optional[dict[str, tuple[float, float]]] = None,
    dangerous: bool = False,
    settles: bool = True,
) -> Callable[[ActionFn], ActionFn]:
    """Register a coroutine function as an available action.

        @action("stand_up", "让机器狗站起来", params_zh={"wait": "站立后等待秒数"})
        async def stand_up(go2, wait=2.0) -> ActionResult: ...

    Pass `settles=False` for a posture or one-shot gesture. `run_action` then
    skips its trailing StopMove, which would otherwise cancel the pose just
    adopted -- see the note on ActionSpec.settles.
    """

    def decorator(fn: ActionFn) -> ActionFn:
        if name in ACTIONS:
            raise ValueError(f"duplicate action name: {name!r}")
        ACTIONS[name] = ActionSpec(
            name=name,
            fn=fn,
            description=description,
            params=params or {},
            params_zh=params_zh or {},
            bounds=bounds or {},
            dangerous=dangerous,
            settles=settles,
            module=getattr(fn, "__module__", ""),
        )
        return fn

    return decorator


def get(name: str) -> ActionSpec:
    if name not in ACTIONS:
        raise KeyError(f"unknown action {name!r}; available: {sorted(ACTIONS)}")
    return ACTIONS[name]


def list_actions() -> list[str]:
    return sorted(ACTIONS)


# --------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------

def _vec(value: Any, idx: int) -> Optional[float]:
    if isinstance(value, (list, tuple)) and len(value) > idx:
        v = value[idx]
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


class Measurement:
    """Brackets an action and records what physically changed.

    Reads the cached sport-state before and after, so the numbers are the
    robot's own odometry rather than our intentions.
    """

    def __init__(self, go2: Go2Controller) -> None:
        self.go2 = go2
        self.before: dict[str, Any] = {}
        self.after: dict[str, Any] = {}
        self.started = 0.0
        self.elapsed = 0.0

    def start(self) -> None:
        self.before = self.go2.telemetry
        self.started = time.monotonic()

    def finish(self) -> dict[str, Any]:
        self.elapsed = time.monotonic() - self.started
        self.after = self.go2.telemetry
        return self.deltas()

    def deltas(self) -> dict[str, Any]:
        out: dict[str, Any] = {"duration_s": round(self.elapsed, 2)}

        for idx, label in ((0, "dx"), (1, "dy")):
            b, a = _vec(self.before.get("position"), idx), _vec(self.after.get("position"), idx)
            if b is not None and a is not None:
                out[label] = round(a - b, 3)

        if out.get("dx") is not None and out.get("dy") is not None:
            out["distance_moved"] = round(
                (out["dx"] ** 2 + out["dy"] ** 2) ** 0.5, 3
            )

        b, a = self.before.get("body_height"), self.after.get("body_height")
        if isinstance(b, (int, float)) and isinstance(a, (int, float)):
            out["body_height"] = round(float(a), 3)

        if self.after.get("error_code") is not None:
            out["error_code"] = self.after.get("error_code")
        return out


# --------------------------------------------------------------------------
# the single entry point everything else calls
# --------------------------------------------------------------------------

async def run_action(
    go2: Go2Controller,
    name: str,
    params: Optional[dict[str, Any]] = None,
    confirm: Optional[ConfirmFn] = None,
    on_event: Optional[EventFn] = None,
    measure: bool = True,
) -> ActionResult:
    """Validate, gate, run, measure and always leave the dog stopped.

    This is what the CLI and (later) the Agent should call, rather than
    reaching for an action function directly: bounds checking and the
    dangerous-action gate live here, so no caller can forget them.
    """
    params = dict(params or {})
    try:
        spec = get(name)
    except KeyError as exc:
        return ActionResult(action=name, ok=False, error=str(exc))

    # 1) safety envelope
    for pname, (low, high) in spec.bounds.items():
        if pname in params and isinstance(params[pname], (int, float)):
            raw = float(params[pname])
            fixed = clamp(raw, low, high)
            if fixed != raw:
                go2.log.warning("action %s: %s=%s clamped to %s (allowed %s..%s)",
                                name, pname, raw, fixed, low, high)
                params[pname] = fixed
        elif pname in params:
            return ActionResult(action=name, ok=False,
                                error=f"parameter {pname!r} must be a number")

    # 2) dangerous-action gate
    if spec.dangerous:
        if confirm is None:
            return ActionResult(
                action=name, ok=False,
                error=f"{name!r} is marked dangerous and no confirm callback was "
                      f"provided; refusing to run",
            )
        try:
            if not await confirm(spec, params):
                return ActionResult(action=name, ok=False, message="cancelled by user")
        except Exception as exc:  # noqa: BLE001
            return ActionResult(action=name, ok=False,
                                error=f"confirmation failed: {exc}")

    if on_event:
        with contextlib.suppress(Exception):
            on_event(name, params)

    # 3) run, measured, and always stop
    m = Measurement(go2)
    if measure:
        m.start()
    try:
        result = await spec.fn(go2, **params)
        if not isinstance(result, ActionResult):
            # An action that forgets to return one still gets a usable result.
            result = ActionResult(action=name, message=str(result or ""))
    except asyncio.CancelledError:
        with contextlib.suppress(Exception):
            await go2.stop_move(quiet=True)
        raise
    except Exception as exc:  # noqa: BLE001
        go2.log.error("action %s failed: %s: %s", name, type(exc).__name__, exc)
        result = ActionResult(action=name, ok=False,
                              error=f"{type(exc).__name__}: {exc}")
    finally:
        # An action must never leave the dog walking -- but StopMove is a
        # locomotion command, and on this firmware it also drops the robot out of
        # a static pose (measured: a sitting dog stands within 0.5 s).
        #
        # So the rule is applied only to actions that actually issue velocity.
        # Postures and one-shot gestures declare `settles=False`; for those there
        # is nothing to settle, and sending StopMove would undo the action.
        if spec.settles:
            with contextlib.suppress(Exception):
                await go2.stop_move(quiet=True)

    if measure:
        result.measured = {**m.finish(), **result.measured}
        result.telemetry_before = m.before
        result.telemetry_after = m.after
        result.elapsed = round(m.elapsed, 3)
    result.action = name
    return result


async def run_plan(
    go2: Go2Controller,
    steps: list[dict[str, Any]],
    confirm: Optional[ConfirmFn] = None,
    on_event: Optional[EventFn] = None,
    stop_on_error: bool = True,
) -> list[ActionResult]:
    """Run a list of {"action": ..., "params": {...}} steps in order.

    A small convenience for the Agent layer: natural language arrives as a
    sequence of intents, and this executes them while keeping the robot stopped
    between steps.
    """
    results: list[ActionResult] = []
    for step in steps:
        name = step.get("action") or step.get("name")
        if not name:
            results.append(ActionResult(action="?", ok=False,
                                        error=f"step has no action name: {step!r}"))
            if stop_on_error:
                break
            continue
        res = await run_action(go2, name, step.get("params") or step.get("args") or {},
                               confirm=confirm, on_event=on_event)
        results.append(res)
        if not res.ok and stop_on_error:
            break
    return results
