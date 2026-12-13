"""
logging_setup.py -- one place that decides what the console shows.

The WebRTC library is loud through three independent channels, which is why
the obvious fixes do not work:

  1. `logging.info(...)` on its loggers, one line per inbound data-channel
     frame, and the sport-state stream runs at 20-30 Hz;
  2. `util.print_status(...)`, which `print()`s the decorated
     "WebRTC connection : started" lines straight to *stdout* -- patching the
     function does not stick because `webrtc_driver` binds it at import time;
  3. aioice/aiortc ICE candidate chatter via logging.

Two facts drive the design here, both verified at runtime rather than assumed:

  * `logging.basicConfig()` is a **silent no-op** once the root logger has any
    handler, and importing the WebRTC stack installs one. So the root handler
    is built explicitly, or our logs vanish into `lastResort` (stderr).
  * Because channel 2 writes to stdout, file-descriptor redirection only kills
    channel 2 if we *also* make `sys.stdout` think it is closed -- otherwise
    the library's prints bypass the redirection entirely.

So: the root handler is attached to a private duplicate of the real stdout,
taken before redirection; the real fd 1 and fd 2 are then sent to /dev/null;
and `sys.stdout`/`sys.stderr` are replaced with objects that raise
`ValueError`, which makes `print()` fail quietly instead of leaking into our
logs. Our own output goes through `logging`, which keeps working throughout.

Keep printing from library modules; call `logging` from ours.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from typing import Callable, Optional

_LIBRARY_PREFIX = "unitree_webrtc_connect"

_state: dict = {
    "configured": False,
    "console": None,
    "quiet": False,
    "saved_out": None,
    "saved_err": None,
    "devnull": None,
}


class _NullStream:
    """A stdout/stderr that silently discards everything.

    Deliberately does NOT raise: assigning an object whose write() raises to
    `sys.stdout` can trip interpreter internals (a plain assignment raised
    ValueError('closed') in testing, aborting the whole mute half-way). Since
    the library only ever `print()`s complete single-line messages, returning
    a length is enough to drop them.
    """

    def write(self, text: str = "") -> int:
        return len(text)

    def flush(self) -> None:
        return None

    def writelines(self, lines) -> None:
        return None

    def isatty(self) -> bool:
        return False

    @property
    def encoding(self) -> str:
        return "utf-8"

    @property
    def errors(self) -> str:
        return "replace"


def _real_console():
    """Private duplicate of the terminal, captured before redirection."""
    if _state["console"] is None:
        try:
            _state["console"] = os.fdopen(os.dup(1), "w", buffering=1,
                                          encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            _state["console"] = sys.stdout
    return _state["console"]


def quiet_library(quiet: bool = True) -> None:
    """Silence every non-`logging` output path the library uses."""
    if quiet and not _state["quiet"]:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            _state["saved_out"] = os.dup(1)
            _state["saved_err"] = os.dup(2)
            if _state["devnull"] is None:
                _state["devnull"] = os.open(os.devnull, os.O_WRONLY)
            os.dup2(_state["devnull"], 1)
            os.dup2(_state["devnull"], 2)
            sys.stdout = _NullStream()
            sys.stderr = _NullStream()
            _state["quiet"] = True
        except Exception:  # noqa: BLE001 -- never break a run over cosmetics
            _state["quiet"] = False
    elif not quiet and _state["quiet"]:
        try:
            os.dup2(_state["saved_out"], 1)
            os.dup2(_state["saved_err"], 2)
            sys.stdout = _real_console()
            sys.stderr = _real_console()
        except Exception:  # noqa: BLE001
            pass
        _state["quiet"] = False


def configure_logging(verbose: bool = False, name: str = "go2") -> logging.Logger:
    """Install our handler (once) and mute the library unless verbose."""
    console = _real_console()

    if not _state["configured"]:
        root = logging.getLogger()
        for existing in list(root.handlers):
            root.removeHandler(existing)
        handler = logging.StreamHandler(stream=console)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S"))
        root.addHandler(handler)
        logging.raiseExceptions = False   # do not spew on closed streams
        _state["configured"] = True

    root = logging.getLogger()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)
    logging.getLogger(_LIBRARY_PREFIX).setLevel(
        logging.DEBUG if verbose else logging.CRITICAL)

    quiet_library(not verbose)
    return logging.getLogger(name)


# --------------------------------------------------------------------------
# graceful shutdown
# --------------------------------------------------------------------------

_shutdown_hook: Optional[Callable[[], None]] = None


def set_shutdown_hook(hook: Optional[Callable[[], None]]) -> None:
    """Register a cleanup callable to run on SIGTERM / SIGHUP / atexit.

    Why this exists: the robot allows one WebRTC session at a time and does not
    release the slot until the peer goes away. If a script dies without closing
    the connection, the robot keeps that stale session and refuses every later
    handshake -- DataChannelTimeoutError, then NoSdpAnswerError -- for up to a
    minute. That looks exactly like "the dog stopped responding" and is
    entirely avoidable.

    SIGKILL cannot be caught, so no hook helps there, but Ctrl-C (SIGINT),
    harness timeouts (SIGTERM) and a clean exit all do.
    """
    global _shutdown_hook
    _shutdown_hook = hook
    if hook is None:
        return

    import atexit
    import signal

    atexit.register(_run_shutdown_hook)

    def _handler(signum, _frame):
        _run_shutdown_hook()
        # Restore default handling and re-raise so the exit status stays honest.
        with contextlib.suppress(Exception):
            signal.signal(signum, signal.SIG_DFL)
        with contextlib.suppress(Exception):
            os.kill(os.getpid(), signum)

    for signame in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, signame, None)
        if sig is not None:
            with contextlib.suppress(Exception):
                signal.signal(sig, _handler)


def _run_shutdown_hook() -> None:
    global _shutdown_hook
    hook, _shutdown_hook = _shutdown_hook, None
    if hook is not None:
        with contextlib.suppress(Exception):
            hook()


def console():
    """The real terminal stream; use it if you must print directly."""
    return _real_console()


class _Messages:
    """Human-facing output helpers that survive library muting.

    Every line goes through `logging`, never `print`, so it keeps working
    while stdout is pointed at /dev/null. Tables are emitted line by line
    rather than as one multi-line record so the log formatter stays readable.

    That output therefore carries a timestamp prefix. When a deliberate,
    formatted block is wanted instead (menus, tables a person is reading
    interactively), use `console_print`, which writes to the real terminal.
    """

    def __init__(self, logger: logging.Logger) -> None:
        self.log = logger

    def line(self, text: str = "") -> None:
        self.log.info("%s", text)

    def bullet(self, text: str) -> None:
        self.log.info("   %s", text)

    def step(self, title: str) -> None:
        self.log.info("")
        self.log.info(">>> %s", title)

    def banner(self, title: str) -> None:
        rule = "=" * 64
        self.log.info("")
        self.log.info(rule)
        self.log.info("  %s", title)
        self.log.info(rule)

    def rule(self, title: str) -> None:
        tail = "-" * max(0, 56 - len(title))
        self.log.info("")
        self.log.info("--- %s %s", title, tail)


def messages(logger: logging.Logger) -> _Messages:
    return _Messages(logger)


def console_print(*args: object, **kwargs: object) -> None:
    """Print to the real terminal, even while the library's output is muted.

    `print()` writes to `sys.stdout`, which `quiet_library()` points at a null
    stream -- so an ordinary print in *our* code silently disappears too. This
    goes through a private duplicate of the original stdout instead, which is
    what interactive menus and formatted tables should use.
    """
    kwargs.setdefault("file", _real_console())
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def ask(prompt: str = "") -> str:
    """input() that still works while stdout is muted."""
    console_print(prompt, end="")
    try:
        return input()
    except EOFError:
        return ""
