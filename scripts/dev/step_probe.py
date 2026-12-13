#!/usr/bin/env python3
"""Step through logging_setup's logic inline to find the silent exit."""

import logging
import os
import sys

print("s1 start", flush=True)
print("   sys.stdout =", sys.stdout, flush=True)
print("   sys.stderr =", sys.stderr, flush=True)


class _ClosedStdout:
    def write(self, text):
        raise ValueError("closed")

    def flush(self):
        return None

    @property
    def encoding(self):
        return "utf-8"


print("s2 class defined", flush=True)

try:
    console = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8", errors="replace")
    print("s3 console dup ok:", console, flush=True)
except Exception as exc:
    print("s3 console dup FAILED:", exc, flush=True)
    raise SystemExit(3)

root = logging.getLogger()
for h in list(root.handlers):
    root.removeHandler(h)
print("s4 handlers cleared, were any? ->", flush=True)

handler = logging.StreamHandler(stream=console)
handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
root.addHandler(handler)
root.setLevel(logging.INFO)
print("s5 handler installed on private console", flush=True)
logging.getLogger("demo").info("s6 logging via private console works")

try:
    saved_out = os.dup(1)
    saved_err = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    print("s7 dups ok", flush=True)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)
    print("s8 fd redirect done (this print should vanish)", flush=True)
except Exception as exc:
    print("s7/s8 fd redirect FAILED:", exc, flush=True)

try:
    sys.stdout = _ClosedStdout()
    print("s9 sys.stdout replaced (this print should vanish)", flush=True)
except BaseException as exc:
    logging.getLogger("demo").error("s9 sys.stdout replacement FAILED: %r", exc)

try:
    sys.stderr = _ClosedStdout()
except BaseException as exc:
    logging.getLogger("demo").error("s10 sys.stderr replacement FAILED: %r", exc)

logging.getLogger("demo").info("s11 still logging after replacing stdout/stderr")

try:
    raise RuntimeError("deliberate post-mute exception")
except BaseException:
    import traceback
    logging.getLogger("demo").error("s12 traceback follows:\n%s",
                                    traceback.format_exc())

logging.getLogger("demo").info("s13 done")
os.dup2(saved_out, 1)
os.dup2(saved_err, 2)
sys.stdout = console
sys.stderr = console
logging.getLogger("demo").info("s14 restored")
