#!/usr/bin/env python3
"""
do_action.py -- run any registered action from the command line.

This is the manual counterpart to the (planned) natural-language Agent, and the
quickest way to try a single skill without writing a script:

    python -m go2_agent.do_action --list
    python -m go2_agent.do_action walk_forward --arg distance=1.5 --arg speed=0.3
    python -m go2_agent.do_action hello
    python -m go2_agent.do_action walk_square --arg side=0.4
    python -m go2_agent.do_action backflip            # asks for confirmation
    python -m go2_agent.do_action hello --dry-run     # no robot needed

Dangerous actions prompt on stdin unless --yes is given.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any, Optional

# Absolute imports on purpose: this file is meant to be run as a script
# ("python do_action.py ..."), and a script has no parent package, so relative
# imports fail with "attempted relative import with no known parent package".
from go2_agent.actions import ACTIONS, ActionResult, list_actions, run_action
from go2_agent.go2_core import AP_ROBOT_IP, Go2Controller, Go2Target, configure_logging
from go2_agent.logging_setup import messages

log = configure_logging(name="go2.do")
say = messages(log)


def _coerce(raw: str) -> Any:
    """Turn a CLI string into a number/bool when that is clearly intended."""
    text = raw.strip()
    low = text.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    # JSON for lists/dicts, e.g. --arg "legs=[{\"forward\": 1.0}]"
    if text[:1] in "[{":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    return text


def parse_kwargs(pairs: Optional[list[str]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--arg expects name=value, got {pair!r}")
        key, value = pair.split("=", 1)
        out[key.strip()] = _coerce(value)
    return out


def print_catalogue() -> None:
    say.banner(f"可用动作（{len(ACTIONS)} 个）")
    for name in list_actions():
        spec = ACTIONS[name]
        flag = "  [危险]" if spec.dangerous else ""
        say.bullet(f"{name}{flag}")
        say.bullet(f"    {spec.description}")
        schema = spec.signature()
        if schema:
            for pname, info in schema.items():
                limits = ""
                if "minimum" in info:
                    limits = f"  范围 {info['minimum']}..{info['maximum']}"
                default = f"  默认 {info['default']}" if "default" in info else ""
                say.bullet(f"      {pname}: {info.get('description', '')}"
                           f"{default}{limits}")


async def main() -> int:
    ap = argparse.ArgumentParser(
        prog="do_action",
        description="Run a registered Go2 action from the command line.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("action", nargs="?", help="action name (see --list)")
    ap.add_argument("--arg", action="append", metavar="NAME=VALUE",
                    help="action parameter, repeatable")
    ap.add_argument("--list", action="store_true", help="list available actions and exit")
    ap.add_argument("--schema", action="store_true",
                    help="print the LLM tool schema for every action and exit")
    ap.add_argument("--mode", choices=["ap", "sta", "dry"], default="ap")
    ap.add_argument("--ip", default=AP_ROBOT_IP)
    ap.add_argument("--dry-run", action="store_true", help="no robot; log commands only")
    ap.add_argument("--yes", action="store_true",
                    help="skip the confirmation prompt for dangerous actions")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    if args.schema:
        schemas = [ACTIONS[n].tool_schema() for n in list_actions()]
        say.line(json.dumps(schemas, ensure_ascii=False, indent=2))
        return 0

    if args.list or not args.action:
        print_catalogue()
        return 0 if args.list else 2

    if args.action not in ACTIONS:
        say.bullet(f"未知动作 {args.action!r}")
        say.bullet(f"可用：{', '.join(list_actions())}")
        return 2

    params = parse_kwargs(args.arg)
    spec = ACTIONS[args.action]

    async def confirm(s: Any, p: dict) -> bool:
        if args.yes:
            return True
        say.line("")
        log.warning("%s 被标记为危险动作（%s）", s.name, s.description)
        say.bullet(f"参数：{p}")
        say.bullet("请确认周围有足够空间、狗状态正常。")
        try:
            answer = await asyncio.to_thread(input, "输入 yes 继续，其它任意键取消: ")
        except (EOFError, KeyboardInterrupt):
            return False
        return answer.strip().lower() in ("yes", "y")

    mode = "dry" if args.dry_run else args.mode
    ctl = Go2Controller(Go2Target(mode=mode,
                                  ip=args.ip if mode == "sta" else AP_ROBOT_IP))
    try:
        if mode != "dry":
            await ctl.connect(timeout=20.0)
        else:
            say.bullet("dry-run：不会连接机器人，只记录将要发送的指令")

        say.bullet(f"执行动作 {args.action}  参数 {params}")
        result: ActionResult = await run_action(ctl, args.action, params, confirm=confirm)
        say.line("")
        say.line(f"{result}")
        if result.measured:
            say.bullet(json.dumps(result.measured, ensure_ascii=False))
        return 0 if result.ok else 1
    finally:
        if mode != "dry":
            await ctl.disconnect()


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        print("\ninterrupted by user")
        sys.exit(130)
