"""
apps.agent -- the DeepSeek/LangGraph agent that turns text into robot actions.

Runs on **Windows**, next to the browser. The robot itself is driven by
`apps/driver/robot_driver.py` inside WSL, which owns the single WebRTC session; this
package only ever talks to that driver over HTTP.

    browser (React)  ->  apps.agent (this)  ->  apps.driver (WSL)  ->  Go2

Files:

    config.py       every knob, from environment variables / .env (no secrets in code)
    robot_tools.py  async HTTP client for the driver + the tool schemas
    safety.py       deterministic guards: link, telemetry freshness, limits, confirm
    agent_graph.py  the LangGraph state machine (MessagesState + tool node)
    mock_llm.py     a keyword-driven stand-in so the pipeline works without an API key
    main.py         FastAPI service + a plain HTML page for testing

Start it with:

    python -m apps.agent.main

Environment (put these in `.env` at the project root):

    DEEPSEEK_API_KEY     required for real reasoning; without it the mock model runs
    DEEPSEEK_BASE_URL    default https://api.deepseek.com
    DEEPSEEK_MODEL       default deepseek-chat
    ROBOT_DRIVER_URL     default http://127.0.0.1:8800
"""

from __future__ import annotations

__all__ = ["CONFIG"]

from .config import CONFIG  # noqa: F401
