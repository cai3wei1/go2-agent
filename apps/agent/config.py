"""
config.py -- every knob the agent backend has, in one place.

Read from environment variables (optionally via a .env file at the project
root) so nothing secret ends up in source. DeepSeek is reached through its
OpenAI-compatible endpoint, which is why only a base_url and a key are needed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dotenv is optional
    def load_dotenv(*_args, **_kwargs):  # type: ignore
        return False


def _find_project_root() -> Path:
    """Nearest ancestor containing pyproject.toml.

    The previous version used `parent.parent`, which quietly asserted that this
    file sits exactly one directory below the root. Moving the app into `apps/`
    made that false, and the failure surfaced much later as a missing `.env` or
    missing model weights -- far from the cause. Same rule as
    `go2_agent/paths.py`, inlined because this module is imported before the
    package can be assumed importable.
    """
    here = Path(__file__).resolve()
    for directory in [here.parent, *here.parents]:
        if (directory / "pyproject.toml").is_file():
            return directory
    return here.parent.parent


PROJECT_ROOT = _find_project_root()
load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_float(name: str, default: float) -> float:
    try:
        return float(_env(name) or default)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(_env(name) or default)
    except ValueError:
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env(name).lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


@dataclass
class LLMConfig:
    """DeepSeek connection settings."""

    api_key: str = field(default_factory=lambda: _env("DEEPSEEK_API_KEY"))
    base_url: str = field(default_factory=lambda: _env(
        "DEEPSEEK_BASE_URL", "https://api.deepseek.com"))
    model: str = field(default_factory=lambda: _env(
        "DEEPSEEK_MODEL", "deepseek-chat"))
    # Ignored while thinking mode is on -- measured: the API accepts the field and
    # applies it only in non-thinking mode. Kept because turning thinking off is a
    # supported configuration and then this is the knob that matters.
    temperature: float = field(default_factory=lambda: _env_float(
        "DEEPSEEK_TEMPERATURE", 0.2))
    timeout_s: float = field(default_factory=lambda: _env_float(
        "DEEPSEEK_TIMEOUT_S", 120.0))

    # Thinking mode. The published docs say it defaults to ON; measured against
    # this endpoint it does not -- `reasoning_content` is absent from the response
    # unless `{"thinking": {"type": "enabled"}}` is sent explicitly. So it is
    # requested here rather than assumed.
    thinking: bool = field(default_factory=lambda: _env_bool(
        "DEEPSEEK_THINKING", True))
    reasoning_effort: str = field(default_factory=lambda: _env(
        "DEEPSEEK_REASONING_EFFORT", "high"))

    # Covers reasoning AND the answer, not just the answer.
    #
    # Measured: with thinking on, the geometry and planning question shapes spend
    # 3000-4700 tokens reasoning. At the previous 1024 they returned HTTP 200 with
    # EMPTY content and finish_reason="length" -- a silent failure. A real
    # tool-calling turn costs only 50-85 reasoning tokens, so this budget is
    # headroom against that failure, not a performance setting.
    max_tokens: int = field(default_factory=lambda: _env_int(
        "DEEPSEEK_MAX_TOKENS", 8192))

    @property
    def configured(self) -> bool:
        return bool(self.api_key)


@dataclass
class RobotConfig:
    """Where the robot driver lives and how patient to be with it."""

    driver_url: str = field(default_factory=lambda: _env(
        "ROBOT_DRIVER_URL", "http://127.0.0.1:8800"))
    # The driver owns the single WebRTC session, so calls are serialised there;
    # these timeouts only need to cover one action plus queueing.
    status_timeout_s: float = field(default_factory=lambda: _env_float(
        "ROBOT_STATUS_TIMEOUT_S", 5.0))
    action_timeout_s: float = field(default_factory=lambda: _env_float(
        "ROBOT_ACTION_TIMEOUT_S", 60.0))


@dataclass
class SafetyConfig:
    """Deterministic limits, enforced before anything reaches the robot.

    The point of keeping these here rather than in the prompt is that a prompt
    can be talked out of a limit and this cannot.
    """

    # Hard ceiling on how far/long a single motion command may go.
    max_distance_m: float = field(default_factory=lambda: _env_float(
        "SAFETY_MAX_DISTANCE_M", 3.0))
    max_speed_ms: float = field(default_factory=lambda: _env_float(
        "SAFETY_MAX_SPEED_MS", 0.5))
    max_turn_deg: float = field(default_factory=lambda: _env_float(
        "SAFETY_MAX_TURN_DEG", 180.0))
    # Refuse to start a motion if the robot's last known state is older than
    # this: acting on stale telemetry is how a robot walks into something.
    max_telemetry_age_s: float = field(default_factory=lambda: _env_float(
        "SAFETY_MAX_TELEMETRY_AGE_S", 3.0))
    # Minimum battery percentage before motion is refused. None disables the
    # check -- this firmware does not currently report battery over telemetry,
    # so switching it on by default would block every motion.
    min_battery_percent: float | None = field(
        default_factory=lambda: (_env_float("SAFETY_MIN_BATTERY", 0.0) or None))
    # Dangerous actions (flips, jumps) need an explicit human "yes".
    require_confirmation_for_dangerous: bool = field(default_factory=lambda: not _env_bool(
        "SAFETY_ALLOW_DANGEROUS_WITHOUT_CONFIRM", False))


@dataclass
class VisionConfig:
    """Local YOLO detection plus the multimodal fallback.

    The split is deliberate: detection is ~60 ms, free and offline, so it can run
    on every request; the multimodal API costs seconds and tokens, so it is only
    called when detection cannot answer.
    """

    weights: str = field(default_factory=lambda: _env(
        "VISION_WEIGHTS", str(PROJECT_ROOT / "models" / "yolo11s.pt")))
    conf: float = field(default_factory=lambda: _env_float("VISION_CONF", 0.25))
    # CPU on purpose: this GPU (RTX 5060, sm_120) is not supported by the
    # installed torch build, and 60 ms/frame on CPU is fast enough.
    device: str = field(default_factory=lambda: _env("VISION_DEVICE", "cpu"))
    # Escalate to the multimodal model when detection finds nothing.
    escalate_when_empty: bool = field(default_factory=lambda: _env_bool(
        "VISION_ESCALATE_WHEN_EMPTY", True))
    # Vision model id. `deepseek-chat` accepts images (verified) and routes to
    # deepseek-flash; deepseek-vl/vl2 do not exist on this API.
    model: str = field(default_factory=lambda: _env(
        "VISION_MODEL", _env("DEEPSEEK_MODEL", "deepseek-chat")))
    timeout_s: float = field(default_factory=lambda: _env_float(
        "VISION_TIMEOUT_S", 60.0))
    enabled: bool = field(default_factory=lambda: _env_bool("VISION_ENABLED", True))


@dataclass
class WorkspaceConfig:
    """Per-user storage, and how long a remembered landmark stays valid."""

    # Everything lives under here: workspaces/<user>/{memory,sessions,files,programs}
    root: Path = field(default_factory=lambda: Path(
        _env("AGENT_WORKSPACE_ROOT", str(PROJECT_ROOT / "workspaces"))))
    # Accounts and tokens.
    auth_file: Path = field(default_factory=lambda: Path(
        _env("AGENT_AUTH_FILE", str(PROJECT_ROOT / "auth.json"))))
    # Write spatial memory to disk. On by default; off makes the workspace
    # sessions-and-files only.
    persist_memory: bool = field(default_factory=lambda: _env_bool(
        "AGENT_PERSIST_MEMORY", True))
    # SpatialMemory drops observations older than this, INCLUDING on load. The
    # default of 600 s is right for "I saw the door 3 minutes ago"; it means a map
    # saved yesterday comes back empty. Raise it (e.g. 604800 for a week) if the
    # intent is to learn a home over time rather than to finish one search.
    memory_ttl_s: float = field(default_factory=lambda: _env_float(
        "AGENT_MEMORY_TTL_S", 600.0))


@dataclass
class ServerConfig:
    host: str = field(default_factory=lambda: _env("AGENT_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("AGENT_PORT", 8000))
    # The Vite dev server runs on another origin during development.
    cors_origins: list[str] = field(default_factory=lambda: [
        o.strip() for o in _env(
            "AGENT_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()
    ])


@dataclass
class AgentConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    # When no key is present the graph still runs, driven by a scripted
    # stand-in model, so the plumbing can be tested before the key arrives.
    use_mock_llm: bool = field(default_factory=lambda: _env_bool("AGENT_MOCK_LLM", False))
    # Per turn. Raised twice: 6 -> 12 when a real "find the box" turn ran out of
    # steps mid-verification, and 12 -> 24 when the framing workflow landed.
    #
    # The framing workflow is inherently multi-step and is not an edge case:
    # detect the bearing, walk closer, sit down to re-frame a tall object, detect
    # again -- four rounds for ONE object before any decision, and a turn that
    # checks two objects needs eight. At 12 the cap was reachable during normal
    # use, which turns a working routine into a truncated one.
    #
    # Each round is one model call and is separately bounded by max_tokens and the
    # request timeout, so this raises the ceiling on steps, not on runaway cost.
    max_tool_rounds: int = field(default_factory=lambda: _env_int(
        "AGENT_MAX_TOOL_ROUNDS", 24))

    @property
    def llm_ready(self) -> bool:
        return self.llm.configured or self.use_mock_llm

    def describe(self) -> dict:
        """Safe to log and safe to send to a browser: no secrets."""
        return {
            "llm": {
                "model": self.llm.model,
                "base_url": self.llm.base_url,
                "configured": self.llm.configured,
                "mock": self.use_mock_llm,
            },
            "robot": {"driver_url": self.robot.driver_url},
            "safety": {
                "max_distance_m": self.safety.max_distance_m,
                "max_speed_ms": self.safety.max_speed_ms,
                "max_turn_deg": self.safety.max_turn_deg,
                "max_telemetry_age_s": self.safety.max_telemetry_age_s,
                "min_battery_percent": self.safety.min_battery_percent,
                "confirm_dangerous": self.safety.require_confirmation_for_dangerous,
            },
            "server": {"host": self.server.host, "port": self.server.port},
            "vision": {
                "enabled": self.vision.enabled,
                "weights": self.vision.weights,
                "device": self.vision.device,
                "conf": self.vision.conf,
                "model": self.vision.model,
                "escalate_when_empty": self.vision.escalate_when_empty,
            },
            "max_tool_rounds": self.max_tool_rounds,
        }


CONFIG = AgentConfig()
