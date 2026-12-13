"""go2_agent -- Unitree Go2 control, media and vision.

Layout:

    logging_setup.py    keep the WebRTC library's 20 Hz frame spam out of sight
    go2_core.py         protocol layer: connection + sport api_ids (WSL only)
    telemetry.py        name the telemetry fields correctly (state code != fault)

    actions/            skill layer: one named action per thing the dog can do
    media/              the camera: frames, JPEG, fan-out to viewers
    vision/             seeing: local YOLO detection + DeepSeek multimodal

Both `actions` and `media` sit on `go2_core`, which imports
`unitree_webrtc_connect`. That library exists only in the WSL environment, but
`vision` is a pure image-processing package with no WebRTC dependency and is
imported by the agent backend on Windows.

So the top-level imports here are **lazy** (`__getattr__`). Eagerly importing
`go2_core` would make `import go2_agent.vision` fail on Windows with
"ModuleNotFoundError: No module named 'unitree_webrtc_connect'" -- which is
exactly what happened, and it took down all four vision tools while the health
check still reported vision as enabled.

Import what you need directly:

    from go2_agent.vision import Go2Vision          # works on Windows
    from go2_agent.media import Go2Media            # works on Windows
    from go2_agent.actions import run_action        # WSL only (needs go2_core)
    from go2_agent.go2_core import Go2Controller    # WSL only
"""

from __future__ import annotations

from typing import Any

__all__ = ["Go2Controller", "Go2Target"]

# Names re-exported from go2_core, resolved on first access only.
_LAZY = {
    "Go2Controller": "go2_core",
    "Go2Target": "go2_core",
    "RobotLinkLost": "go2_core",
    "configure_logging": "logging_setup",
}


def __getattr__(name: str) -> Any:
    """Import `go2_core` lazily so Windows-only consumers are not dragged in."""
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(f".{module_name}", __name__)
    value = getattr(module, name)
    globals()[name] = value        # cache so the next access is a plain lookup
    return value


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(_LAZY))
