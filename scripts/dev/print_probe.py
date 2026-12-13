#!/usr/bin/env python3
"""Minimal probe: can we still print / log after configure_logging()?"""

import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

print("A. before any imports: stdout is", sys.stdout)

from go2_agent.logging_setup import configure_logging, messages  # noqa: E402

print("B. after importing logging_setup (no configure yet): stdout is", sys.stdout)

log = configure_logging(name="t")
print("C. after configure_logging: stdout is", sys.stdout)
print("D. still printing?")
log.info("E. and logging works")

say = messages(log)
say.line("F. via say.line")
say.bullet("G. via say.bullet")
say.banner("H. banner")
say.step("I. step")

print("J. plain print after everything")
sys.stderr.write("K. stderr write\n")
print("L. done")
