#!/usr/bin/env python3
"""Try to import logging_setup itself and see whether anything explodes."""

import sys
import traceback

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

print("step 1: importing logging_setup", flush=True)
try:
    import go2_agent.logging_setup as L
    print("step 2: imported OK ->", L.__file__, flush=True)
except BaseException:
    print("step 2: IMPORT FAILED", flush=True)
    traceback.print_exc()
    raise SystemExit(2)

print("step 3: calling configure_logging(verbose=True)", flush=True)
try:
    log = L.configure_logging(verbose=True, name="t")
    print("step 4: configure OK, stdout =", sys.stdout, flush=True)
except BaseException:
    print("step 4: CONFIGURE FAILED", flush=True)
    traceback.print_exc()
    raise SystemExit(3)

log.info("step 5: logging works in verbose mode")
print("step 6: print works in verbose mode", flush=True)

print("step 7: now switching to quiet mode", flush=True)
try:
    log = L.configure_logging(verbose=False, name="t")
except BaseException:
    traceback.print_exc()
    raise SystemExit(4)

log.info("step 8: logging works in quiet mode (this is the one that matters)")
say = L.messages(log)
say.line("step 9: messages.line works in quiet mode")
print("step 10: this print SHOULD be swallowed in quiet mode")
print("step 11: still alive", flush=True)
