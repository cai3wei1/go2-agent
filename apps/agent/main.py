#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main.py -- the agent backend HTTP service (runs on Windows).

The browser talks only to this service. It, in turn, talks to the robot driver
in WSL over HTTP. Keeping that split means the WebRTC session stays owned by one
process, and the agent can be restarted without disturbing the live video feed.

Endpoints
---------
  GET  /health                 service + dependency status (no secrets)
  GET  /agent                  model, tools, safety limits
  POST /chat                   one conversational turn
  GET  /history                stored conversation for a session
  POST /reset                  forget a session's conversation
  GET  /robot/*                thin proxy to the driver (status, actions, ...)
  GET  /                       a plain HTML chat page for testing without the
                               React frontend

Speech: the reply text is returned as-is; the browser speaks it with the Web
Speech API. That keeps TTS optional, offline and dependency-free -- it is a
toggle in the UI, not a server-side audio pipeline.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import itertools
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import (FastAPI, HTTPException, Query,  # noqa: F401
                    Request, WebSocket)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

from .agent_graph import RobotAgent
from .auth import ANONYMOUS, AuthStore, Identity
from .config import CONFIG
from .workspace import WorkspaceManager

# 允许直接运行： python apps/agent/main.py
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)-16s %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("go2.agent.server")


# --------------------------------------------------------------------------
# request/response models
# --------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="用户说的话")
    session_id: str = Field("default", description="会话 id，用于区分对话历史")
    # Set this only after the user has answered a confirmation prompt for a
    # dangerous action. It applies to this turn alone.
    confirm_dangerous: bool = Field(
        False, description="用户已确认执行危险动作（仅本轮生效）")


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)


class UserRequest(BaseModel):
    username: str = Field(..., min_length=1)
    password: str = Field(..., min_length=1)
    role: str = Field("operator", description="operator 或 admin")


class ChatResponse(BaseModel):
    reply: str
    steps: list[dict[str, Any]] = []
    session_id: str = "default"
    elapsed_s: float = 0.0
    needs_confirmation: bool = False


# --------------------------------------------------------------------------
# app
# --------------------------------------------------------------------------

app = FastAPI(title="Go2 agent backend", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CONFIG.server.cors_origins or ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

AGENT: Optional[RobotAgent] = None
AUTH: Optional[AuthStore] = None
WORKSPACES: Optional[WorkspaceManager] = None


# Turns currently running, per session. Used by /chat/steer to interrupt one.
_ACTIVE_TURNS: dict[str, asyncio.Task] = {}


def agent() -> RobotAgent:
    if AGENT is None:
        raise HTTPException(status_code=503, detail="agent not started")
    return AGENT


def auth() -> AuthStore:
    if AUTH is None:
        raise HTTPException(status_code=503, detail="auth store not ready")
    return AUTH


def workspaces() -> WorkspaceManager:
    if WORKSPACES is None:
        raise HTTPException(status_code=503, detail="workspaces not ready")
    return WORKSPACES


def bearer_token(request: Request) -> Optional[str]:
    """The token from the Authorization header, if it looks like a bearer token."""
    header = request.headers.get("authorization") or ""
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    return None


def identity_of(request: Request) -> Identity:
    """Resolve the caller. Unknown, expired or absent token -> anonymous.

    Never raises: an anonymous request is a supported state, not an error.
    """
    return auth().identity_for(bearer_token(request))


def workspace_of(ident: Identity):
    """The storage for this identity, created on first use."""
    return workspaces().get(ident.workspace_id)


@app.on_event("startup")
async def _startup() -> None:
    global AGENT, AUTH, WORKSPACES
    AUTH = AuthStore(CONFIG.workspace.auth_file)
    if AUTH.ensure_default_admin():
        log.warning("no accounts existed -- created %s / %s (change it)",
                    "admin", "admin")
    AUTH.purge_expired()
    WORKSPACES = WorkspaceManager(CONFIG.workspace.root)
    log.info("workspaces: root=%s persist_memory=%s memory_ttl=%.0fs",
             CONFIG.workspace.root, CONFIG.workspace.persist_memory,
             CONFIG.workspace.memory_ttl_s)
    AGENT = RobotAgent(CONFIG)
    await AGENT.start()
    log.info("agent backend ready on %s:%d", CONFIG.server.host, CONFIG.server.port)
    log.info("robot driver: %s", CONFIG.robot.driver_url)
    if not CONFIG.llm.configured and not CONFIG.use_mock_llm:
        log.warning("DEEPSEEK_API_KEY is not set -- running with the MOCK model. "
                    "Put the key in .env to use the real DeepSeek API.")


@app.on_event("shutdown")
async def _shutdown() -> None:
    if AGENT is not None:
        await AGENT.stop()


@app.get("/health")
async def health() -> dict[str, Any]:
    a = agent()
    driver = await a.client.health()
    return {
        "ok": True,
        "agent": a.describe(),
        "driver_reachable": driver.ok,
        "driver": driver.data if driver.ok else {"error": driver.error},
    }


@app.get("/agent")
async def describe_agent() -> dict[str, Any]:
    return agent().describe()


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    a = agent()
    ident = identity_of(request)
    started = time.monotonic()
    log.info("chat[%s] <- %r (user=%s, confirm_dangerous=%s)",
             req.session_id, req.message[:120], ident.username or "anonymous",
             req.confirm_dangerous)
    task = asyncio.current_task()
    if task is not None:
        _ACTIVE_TURNS[req.session_id] = task
    try:
        result = await a.chat(req.message, session_id=req.session_id,
                              confirm_dangerous=req.confirm_dangerous,
                              workspace=workspace_of(ident))
    except Exception as exc:  # noqa: BLE001
        # Full traceback to the log; a short, non-leaking summary to the client.
        # Without this the only signal was a 500 with an opaque provider string.
        log.exception("chat[%s] failed", req.session_id)
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {str(exc)[:400]}",
        ) from exc

    finally:
        if _ACTIVE_TURNS.get(req.session_id) is task:
            _ACTIVE_TURNS.pop(req.session_id, None)

    steps = result.get("steps") or []
    # Surface a pending dangerous-action confirmation as a flag, so a UI does not
    # have to parse the model's prose or dig through tool payloads to notice it.
    needs_confirmation = any(
        s.get("kind") == "tool_result" and "needs_confirmation" in str(s.get("result"))
        for s in steps
    )
    log.info("chat[%s] -> %d chars, %d steps, %.1fs%s",
             req.session_id, len(result.get("reply") or ""), len(steps),
             time.monotonic() - started,
             " [needs confirmation]" if needs_confirmation else "")
    return ChatResponse(
        reply=result.get("reply") or "(模型没有返回文本)",
        steps=steps,
        session_id=req.session_id,
        elapsed_s=round(time.monotonic() - started, 2),
        needs_confirmation=needs_confirmation,
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    """One Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
    """The same turn as `/chat`, streamed as it happens.

    Emits, in order:

        event: start    {session_id, interrupted}
        event: step     {kind, tool, args|result, seq, t}   -- repeated
        event: reply    {text, seq, t}
        event: canceled {reason}       -- the turn was interrupted by /chat/steer/stream
        event: done     {reply, all_replies, elapsed_s, needs_confirmation, steps, interrupted}
        event: error    {detail}
    """
    return await _run_sse_turn(req, request, interrupt=False)


@app.post("/chat/steer/stream")
async def chat_steer_stream(req: ChatRequest, request: Request) -> StreamingResponse:
    """Interrupt the running turn and run the new instruction, streamed.

    Same event stream as `/chat/stream`. The difference is what happens first:
    the robot is stopped, the running turn is cancelled, and only then does the new
    turn begin -- otherwise a walk started by the old instruction would carry on
    while the model is already thinking about the new one.
    """
    return await _run_sse_turn(req, request, interrupt=True)


async def _wait_until_stopped(a: Any, timeout_s: float = 10.0) -> bool:
    """Poll telemetry until the commanded velocity is ~0. True when it settled."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while loop.time() < deadline:
        try:
            res = await a.client.status()
            telem = (res.data or {}).get("telemetry") or {}
            vel = telem.get("velocity")
            if isinstance(vel, (list, tuple)) and len(vel) >= 2:
                if (abs(float(vel[0])) + abs(float(vel[1]))) < 0.03:
                    return True
            else:
                return True          # no velocity published: nothing to wait on
        except Exception:  # noqa: BLE001
            return True
        await asyncio.sleep(0.2)
    return False


async def _run_sse_turn(req: ChatRequest, request: Request,
                        *, interrupt: bool) -> StreamingResponse:
    a = agent()
    ident = identity_of(request)
    started = time.monotonic()
    queue: asyncio.Queue = asyncio.Queue()
    tag = "chat/steer/stream" if interrupt else "chat/stream"
    log.info("%s[%s] <- %r (user=%s, confirm_dangerous=%s)",
             tag, req.session_id, req.message[:120], ident.username or "anonymous",
             req.confirm_dangerous)

    running = _ACTIVE_TURNS.get(req.session_id) if interrupt else None
    interrupted = running is not None and not running.done()

    counter = itertools.count(1)

    def on_event(event: dict[str, Any]) -> None:
        payload = dict(event)
        payload["seq"] = next(counter)
        payload["t"] = round(time.monotonic() - started, 2)
        queue.put_nowait(payload)

    async def run_turn(message: str, extra_note: Optional[str]) -> None:
        try:
            result = await a.chat(message, session_id=req.session_id,
                                  on_event=on_event,
                                  confirm_dangerous=req.confirm_dangerous,
                                  workspace=workspace_of(ident),
                                  store_text=req.message,
                                  extra_note=extra_note)
            queue.put_nowait({"__done__": True, "result": result})
        except asyncio.CancelledError:
            queue.put_nowait({"__canceled__": True})
            raise
        except Exception as exc:  # noqa: BLE001
            log.exception("%s[%s] turn failed", tag, req.session_id)
            queue.put_nowait({"__error__": f"{type(exc).__name__}: {str(exc)[:400]}"})

    async def generate():
        # `start` goes out FIRST. The interrupt phase can wait up to ~25 s (stop the
        # robot, wait for it to settle, cancel the old turn); sending nothing until it
        # finished left the user staring at a frozen panel.
        yield _sse("start", {"session_id": req.session_id,
                             "interrupted": interrupted,
                             "at": time.strftime("%H:%M:%S")})
        message = req.message
        extra_note: Optional[str] = None
        if interrupted and running is not None:
            yield _sse("steer_status", {"stage": "stop_robot",
                                        "text": "正在停止机器人…"})
            try:
                await a.client.stop()
            except Exception as exc:  # noqa: BLE001
                log.warning("%s[%s] stop failed: %s", tag, req.session_id, exc)
            yield _sse("steer_status", {"stage": "wait_stopped",
                                        "text": "等待机器人停稳…"})
            settled = await _wait_until_stopped(a)
            if not settled:
                log.warning("%s[%s] robot still moving after 10 s; going on",
                            tag, req.session_id)
            yield _sse("steer_status", {"stage": "cancel_turn",
                                        "text": "正在中止上一条任务…"})
            running.cancel()
            with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError,
                                     Exception):
                await asyncio.wait_for(asyncio.shield(running), timeout=15.0)
            if _ACTIVE_TURNS.get(req.session_id) is running:
                _ACTIVE_TURNS.pop(req.session_id, None)
            extra_note = ("用户在机器狗执行上一条任务的过程中打断，并提出了新的要求。"
                          "上一条任务已被中止；请就新要求重新判断，不要继续原来的步骤。"
                          "如果上一条已经产生部分结果，只用一句话说明中止，不要复述。")

        task = asyncio.create_task(run_turn(message, extra_note))
        _ACTIVE_TURNS[req.session_id] = task
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue

                if item.get("__canceled__"):
                    yield _sse("canceled", {"reason": "interrupted"})
                    break

                if item.get("__done__"):
                    result = item["result"]
                    steps = result.get("steps") or []
                    needs_confirmation = any(
                        s.get("kind") == "tool_result"
                        and "needs_confirmation" in str(s.get("result"))
                        for s in steps)
                    elapsed = round(time.monotonic() - started, 2)
                    reply = result.get("reply") or "(模型没有返回文本)"
                    log.info("%s[%s] -> %d chars, %d steps, %.1fs%s",
                             tag, req.session_id, len(reply), len(steps), elapsed,
                             " [needs confirmation]" if needs_confirmation else "")
                    yield _sse("done", {
                        "reply": reply,
                        "all_replies": result.get("all_replies") or reply,
                        "steps": steps,
                        "session_id": req.session_id,
                        "elapsed_s": elapsed,
                        "needs_confirmation": needs_confirmation,
                        "interrupted": interrupted,
                    })
                    break

                if item.get("__error__"):
                    yield _sse("error", {"detail": item["__error__"]})
                    break

                kind = item.get("kind") or "step"
                known = ("tool_call", "tool_result", "reply", "reasoning")
                yield _sse(kind if kind in known else "step", item)
        finally:
            if not task.done():
                task.cancel()
            if _ACTIVE_TURNS.get(req.session_id) is task:
                _ACTIVE_TURNS.pop(req.session_id, None)
            with contextlib.suppress(Exception):
                await task

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/chat/steer")
async def chat_steer(req: ChatRequest, request: Request) -> ChatResponse:
    """Interrupt the turn running for this session and continue with a new request.

    A task in progress -- a long walk, a survey -- used to own the session until it
    finished; the only way to change the plan was to wait it out. This stops the
    robot, cancels the running turn and starts a fresh one carrying the new
    instruction, so "go to the door" can be replaced mid-walk by "stop, come back".

    Stopping is part of interrupting on purpose: cancelling the agent turn does not
    cancel a motion the driver is already executing, so without this the robot would
    keep walking after the user had changed their mind.
    """
    a = agent()
    ident = identity_of(request)
    started = time.monotonic()
    running = _ACTIVE_TURNS.get(req.session_id)
    interrupted = running is not None and not running.done()

    if interrupted:
        log.info("chat/steer[%s] interrupting a running turn", req.session_id)
        try:
            await a.client.stop()
        except Exception as exc:  # noqa: BLE001
            # The turn still gets cancelled; a failed stop is reported in the reply
            # rather than aborting the steer, which would leave the old turn running.
            log.warning("chat/steer[%s] stop failed: %s", req.session_id, exc)
        running.cancel()
        try:
            await asyncio.wait_for(asyncio.shield(running), timeout=15.0)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            pass
        except Exception as exc:  # noqa: BLE001
            log.warning("chat/steer[%s] interrupted turn ended with %s",
                        req.session_id, exc)
        _ACTIVE_TURNS.pop(req.session_id, None)

    message = req.message
    extra_note = None
    if interrupted:
        extra_note = ("用户在机器狗执行上一条任务的过程中打断，并提出了新的要求。"
                      "上一条任务已被中止；请就新要求重新判断，不要继续原来的步骤。")

    task = asyncio.current_task()
    if task is not None:
        _ACTIVE_TURNS[req.session_id] = task
    try:
        result = await a.chat(message, session_id=req.session_id,
                              confirm_dangerous=req.confirm_dangerous,
                              workspace=workspace_of(ident),
                              store_text=req.message,
                              extra_note=extra_note)
    except Exception as exc:  # noqa: BLE001
        log.exception("chat/steer[%s] failed", req.session_id)
        raise HTTPException(
            status_code=500,
            detail=f"{type(exc).__name__}: {str(exc)[:400]}",
        ) from exc
    finally:
        if _ACTIVE_TURNS.get(req.session_id) is task:
            _ACTIVE_TURNS.pop(req.session_id, None)

    steps = result.get("steps") or []
    needs_confirmation = any(
        s.get("kind") == "tool_result" and "needs_confirmation" in str(s.get("result"))
        for s in steps
    )
    reply = result.get("reply") or "(模型没有返回文本)"
    if interrupted:
        reply = "已中断上一条任务。\n\n" + reply
    log.info("chat/steer[%s] -> interrupted=%s, %d chars, %.1fs",
             req.session_id, interrupted, len(reply), time.monotonic() - started)
    return ChatResponse(
        reply=reply,
        steps=steps,
        session_id=req.session_id,
        elapsed_s=round(time.monotonic() - started, 2),
        needs_confirmation=needs_confirmation,
    )


@app.post("/auth/login")
async def login(req: LoginRequest) -> dict[str, Any]:
    """Exchange a username and password for a bearer token."""
    store = auth()
    token = store.login(req.username, req.password)
    if token is None:
        log.warning("login failed for %r", req.username)
        raise HTTPException(status_code=401, detail="用户名或密码不对")
    ident = store.identity_for(token)
    ws = workspaces().get(ident.workspace_id)
    log.info("login ok: %s (workspace created=%s)", ident.username, ws.created)
    return {"ok": True, "token": token, "identity": ident.public(),
            "workspace": ws.describe()}


@app.post("/auth/logout")
async def logout(request: Request) -> dict[str, Any]:
    token = bearer_token(request)
    if token:
        auth().logout(token)
    return {"ok": True}


@app.get("/auth/me")
async def whoami(request: Request) -> dict[str, Any]:
    """Who the caller is.

    Always 200, including for anonymous callers, because "not logged in" is a
    normal state here rather than an error -- the UI needs to know which it is
    without treating one of them as a failure.
    """
    ident = identity_of(request)
    out: dict[str, Any] = {"ok": True, "identity": ident.public()}
    if ident.authenticated:
        out["workspace"] = workspace_of(ident).describe()
    else:
        out["workspace"] = {
            "owner": None, "persistent": False,
            "notes": ["未登录：可以用狗，但不会写入磁盘，重启后不保留。"],
        }
    return out


@app.get("/auth/users")
async def list_users(request: Request) -> dict[str, Any]:
    ident = identity_of(request)
    if ident.role != "admin":
        # Deliberately the same shape as a successful empty list is not used here;
        # an explicit 403 is clearer than pretending there are no users.
        raise HTTPException(status_code=403, detail="只有管理员可以查看用户列表")
    return {"ok": True, "users": auth().list_users()}


@app.post("/auth/users")
async def create_user(req: UserRequest, request: Request) -> dict[str, Any]:
    ident = identity_of(request)
    if ident.role != "admin":
        raise HTTPException(status_code=403, detail="只有管理员可以新增用户")
    try:
        user = auth().create_user(req.username, req.password, req.role)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    workspaces().get(user.username)     # create their directories now
    return {"ok": True, "user": user.public()}


@app.delete("/auth/users/{username}")
async def delete_user(username: str, request: Request) -> dict[str, Any]:
    ident = identity_of(request)
    if ident.role != "admin":
        raise HTTPException(status_code=403, detail="只有管理员可以删除用户")
    if username == ident.username:
        raise HTTPException(status_code=400, detail="不能删除自己")
    removed = auth().delete_user(username)
    if not removed:
        raise HTTPException(status_code=404, detail=f"用户 {username} 不存在")
    return {"ok": True, "deleted": username,
            "note": "工作区文件保留在磁盘上，需要时用 /workspace 接口删除。"}


@app.post("/auth/password")
async def change_password(req: LoginRequest, request: Request) -> dict[str, Any]:
    """Change your own password. Changing someone else's is an admin action."""
    ident = identity_of(request)
    if not ident.authenticated:
        raise HTTPException(status_code=401, detail="请先登录")
    auth().set_password(ident.username, req.password)
    # Tokens are invalidated by set_password, so hand back a fresh one.
    token = auth().login(ident.username, req.password)
    return {"ok": True, "token": token,
            "note": "密码已修改，其他设备上的登录已失效。"}


# --------------------------------------------------------------------------
# workspaces
# --------------------------------------------------------------------------

@app.get("/workspace")
async def my_workspace(request: Request) -> dict[str, Any]:
    ident = identity_of(request)
    ws = workspace_of(ident)
    return {"ok": True, "workspace": ws.describe(), "usage": ws.usage()}


@app.get("/workspace/list")
async def list_workspaces(request: Request) -> dict[str, Any]:
    ident = identity_of(request)
    if ident.role != "admin":
        raise HTTPException(status_code=403, detail="只有管理员可以查看所有工作区")
    return {"ok": True, "workspaces": workspaces().list_all(),
            "root": str(workspaces().root)}


# --------------------------------------------------------------------------
# the agent's memory of the user
# --------------------------------------------------------------------------

class NoteRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=200,
                      description="要记住的一句话，不要长")
    kind: str = Field("preference", description="preference 或 fact")


def _notes_scope(request: Request, session_id: str):
    """Resolve (agent-bound workspace) for note operations.

    Binds the agent to the caller's workspace first, because the agent's
    `_note_ident()` derives from it -- reading the notes without binding would use
    the previous caller's workspace.
    """
    a = agent()
    ident = identity_of(request)
    a.use_workspace(workspace_of(ident))
    a._session_id = session_id
    return a, ident


@app.get("/notes")
async def list_notes(request: Request,
                     session_id: str = Query("default")) -> dict[str, Any]:
    """What the agent remembers about this user."""
    a, ident = _notes_scope(request, session_id)
    return {
        "ok": True,
        "workspace": ident.workspace_id,
        **a.notes.describe(a._note_ident(), session_id, a._workspace),
    }


@app.post("/notes")
async def add_note(req: NoteRequest, request: Request,
                   session_id: str = Query("default")) -> dict[str, Any]:
    a, ident = _notes_scope(request, session_id)
    res = a.notes.add(a._note_ident(), session_id, a._workspace,
                      req.text, kind=req.kind, source="用户在前端手动添加")
    if not res.ok:
        raise HTTPException(status_code=400, detail=res.reason)
    body: dict[str, Any] = {"ok": True, "workspace": ident.workspace_id,
                            "reason": res.reason}
    if res.note is not None:
        body["note"] = res.note.to_dict()
    if res.evicted is not None:
        body["evicted"] = res.evicted.text
    return body


@app.delete("/notes/{note_id}")
async def delete_note(note_id: str, request: Request,
                      session_id: str = Query("default")) -> dict[str, Any]:
    a, ident = _notes_scope(request, session_id)
    removed = a.notes.forget(a._note_ident(), session_id, a._workspace, note_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"没有 id 为 {note_id} 的记忆")
    return {"ok": True, "workspace": ident.workspace_id,
            "removed": [n.to_dict() for n in removed]}


@app.delete("/notes")
async def clear_notes(request: Request,
                      session_id: str = Query("default")) -> dict[str, Any]:
    a, ident = _notes_scope(request, session_id)
    n = a.notes.clear(a._note_ident(), session_id, a._workspace)
    return {"ok": True, "cleared": n, "workspace": ident.workspace_id}


@app.get("/debug/history")
async def debug_history(session_id: str = Query("default")) -> dict[str, Any]:
    """Inspect the raw stored messages for a session, for troubleshooting.

    Exists because a broken message sequence is invisible from the outside: the
    UI only sees a 500. This shows the roles, tool call ids and whether any
    assistant tool_call lacks a matching tool result.
    """
    a = agent()
    raw = []
    try:
        state = a._graph.get_state({"configurable": {"thread_id": session_id}})
        msgs = (state.values.get("messages") if state and state.values else []) or []
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500,
                            detail=f"cannot read state: {type(exc).__name__}: {exc}") from exc

    for m in msgs:
        kind = type(m).__name__
        content = m.content if isinstance(m.content, str) else str(m.content)
        entry: dict[str, Any] = {
            "type": kind,
            "content": content[:400],
            "content_len": len(content),
        }
        calls = getattr(m, "tool_calls", None)
        if calls:
            entry["tool_calls"] = [
                {"name": c.get("name"), "id": c.get("id")} for c in calls
            ]
        cid = getattr(m, "tool_call_id", None)
        if cid:
            entry["tool_call_id"] = cid
        raw.append(entry)

    return {
        "session_id": session_id,
        "count": len(raw),
        "messages": raw,
    }


@app.get("/history")
async def history(request: Request,
                  session_id: str = Query("default")) -> dict[str, Any]:
    """This caller's conversation only.

    The thread is namespaced the same way `chat()` namespaces it, so a logged-in
    user cannot read someone else's history by asking for their session name.
    """
    a = agent()
    ident = identity_of(request)
    a.use_workspace(workspace_of(ident))
    # Raw session id: `history()` applies the workspace namespace itself, and only
    # where it is needed (the in-memory checkpointer). Passing the namespaced thread
    # here made the transcript lookup miss.
    return {"session_id": session_id, "workspace": ident.workspace_id,
            "messages": a.history(session_id)}


@app.get("/memory")
async def memory(request: Request) -> dict[str, Any]:
    """What THIS caller's robot has seen, and where.

    Exposed because the spatial memory is what stops a search from looping, so
    when a search misbehaves this is the first thing worth looking at.

    Scoped to the caller: per-user memory would be pointless if the reader handed
    out everyone's map.
    """
    a = agent()
    ident = identity_of(request)
    a.use_workspace(workspace_of(ident))
    return {
        "workspace": ident.workspace_id,
        "persistent": ident.persistent,
        "remembered": a.memory.summary(),
        "observations": [o.to_dict() for o in a.memory.observations[-40:]],
        "total_sightings": len(a.memory.observations),
    }


@app.post("/memory/clear")
async def memory_clear(request: Request) -> dict[str, Any]:
    a = agent()
    ident = identity_of(request)
    a.use_workspace(workspace_of(ident))
    n = len(a.memory.observations)
    a.memory.clear()
    a.persist_memory()
    return {"ok": True, "cleared": n, "workspace": ident.workspace_id}


@app.post("/reset")
async def reset(session_id: str = Query("default")) -> dict[str, Any]:
    """Forget a session. Implemented by dropping the checkpointer state."""
    a = agent()
    try:
        # MemorySaver keeps state per thread_id; deleting the entries is the
        # documented-ish way to clear a thread.
        storage = getattr(a._graph, "checkpointer", None)
        removed = 0
        if storage is not None and hasattr(storage, "storage"):
            for key in list(storage.storage.keys()):
                if session_id in str(key):
                    storage.storage.pop(key, None)
                    removed += 1
        if hasattr(storage, "writes"):
            for key in list(storage.writes.keys()):
                if session_id in str(key):
                    storage.writes.pop(key, None)
                    removed += 1
        log.info("reset session %s (%d entries removed)", session_id, removed)
        return {"ok": True, "session_id": session_id, "removed": removed}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500,
                            detail=f"{type(exc).__name__}: {exc}") from exc


# -- thin robot proxy, so the UI can read state without going through a turn --

@app.get("/robot/status")
async def robot_status() -> dict[str, Any]:
    res = await agent().client.status()
    if not res.ok:
        raise HTTPException(status_code=502, detail=res.error)
    return res.data


@app.get("/robot/actions")
async def robot_actions() -> dict[str, Any]:
    res = await agent().client.actions()
    if not res.ok:
        raise HTTPException(status_code=502, detail=res.error)
    return res.data


@app.post("/robot/action")
async def robot_action(payload: dict[str, Any]) -> dict[str, Any]:
    """Run an action directly, for the on-screen gamepad.

    This deliberately bypasses the language model: an operator pressing
    "forward" wants the robot to move, not a conversation about moving. It does
    NOT bypass safety -- the driver runs `run_action`, which applies the same
    parameter clamping and refuses dangerous actions without confirmation.
    """
    name = payload.get("name") or payload.get("action")
    if not name:
        raise HTTPException(status_code=400, detail="body needs 'name'")
    res = await agent().client.do_action(name, payload.get("params") or {},
                                         confirm=bool(payload.get("confirm")))
    if not res.ok and res.error and "unknown action" in res.error:
        raise HTTPException(status_code=400, detail=res.error)
    return {"ok": res.ok, "error": res.error, **(res.data or {})}


@app.post("/robot/stop")
async def robot_stop(session_id: Optional[str] = Query(None)) -> dict[str, Any]:
    """Emergency stop: stop the motion AND cancel the running turn.

    StopMove alone does not end the agent's turn, so the model kept thinking and
    could issue the next motion a second later -- an emergency stop that did not
    really stop anything.
    """
    res = await agent().client.stop()
    interrupted = False
    if session_id:
        running = _ACTIVE_TURNS.get(session_id)
        if running is not None and not running.done():
            interrupted = True
            log.info("robot/stop[%s] cancelling the running turn", session_id)
            running.cancel()
            with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError,
                                     Exception):
                await asyncio.wait_for(asyncio.shield(running), timeout=10.0)
            if _ACTIVE_TURNS.get(session_id) is running:
                _ACTIVE_TURNS.pop(session_id, None)
    return {"ok": res.ok, "error": res.error, "interrupted": interrupted}


@app.get("/robot/frame")
async def robot_frame() -> Response:
    jpeg = await agent().client.frame_jpeg()
    if jpeg is None:
        raise HTTPException(status_code=503, detail="no camera frame available")
    return Response(content=jpeg, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})


@app.websocket("/ws/video")
async def ws_video_proxy(ws: WebSocket) -> None:
    """Relay the driver's video WebSocket to the browser.

    The browser should not have to know that the robot driver lives on another
    port (and in another operating system). Proxying here means the UI talks to
    one origin for everything -- chat, status and video -- which also sidesteps
    cross-origin rules for WebSockets, where CORS headers do not apply.
    """
    import websockets

    await ws.accept()
    driver_ws_url = CONFIG.robot.driver_url.replace("http://", "ws://").replace(
        "https://", "wss://") + "/ws/video"

    try:
        async with websockets.connect(driver_ws_url, max_size=8 * 1024 * 1024) as upstream:
            async def browser_to_driver() -> None:
                try:
                    while True:
                        msg = await ws.receive_text()
                        await upstream.send(msg)
                except Exception:  # noqa: BLE001
                    return

            async def driver_to_browser() -> None:
                try:
                    async for message in upstream:
                        if isinstance(message, bytes):
                            await ws.send_bytes(message)
                        else:
                            await ws.send_text(str(message))
                except Exception:  # noqa: BLE001
                    return

            await asyncio.gather(browser_to_driver(), driver_to_browser())
    except Exception as exc:  # noqa: BLE001
        log.info("video proxy ended: %s: %s", type(exc).__name__, exc)
        with contextlib.suppress(Exception):
            await ws.close(code=1011)


# --------------------------------------------------------------------------
# minimal test page (the real UI is the React app)
# --------------------------------------------------------------------------

TEST_PAGE = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>Go2 agent test</title>
<style>
 body{font-family:system-ui,sans-serif;margin:16px;background:#111;color:#eee}
 h2{font-size:15px;color:#9cf;margin:6px 0}
 #wrap{display:flex;gap:16px;align-items:flex-start}
 #left{flex:1;min-width:0}
 #right{width:380px;display:flex;flex-direction:column}
 img{width:100%;border:1px solid #333;border-radius:6px;background:#000;display:block}
 #log{background:#1b1b1b;border-radius:6px;padding:10px;height:380px;overflow:auto;
      font-size:13px;line-height:1.5}
 .u{color:#7cf}.a{color:#dfd}.t{color:#a86;font-size:12px}
 #row{display:flex;gap:8px;margin-top:8px}
 input{flex:1;padding:8px;border-radius:5px;border:1px solid #444;background:#222;color:#eee}
 button{background:#2a6;border:0;color:#fff;padding:8px 14px;border-radius:5px;cursor:pointer}
 button.stop{background:#c33}
 pre{background:#1b1b1b;padding:8px;border-radius:6px;font-size:11px;max-height:150px;overflow:auto}
 label{font-size:12px;color:#aaa}
</style></head><body>
<h2>Go2 Agent 测试页</h2>
<div id="wrap">
  <div id="left">
    <img id="v" alt="camera">
    <div id="row">
      <button onclick="cam('start')">开摄像头</button>
      <button onclick="cam('stop')">关摄像头</button>
      <button class="stop" onclick="estop()">急停</button>
    </div>
    <h2>机器人状态</h2>
    <pre id="s">-</pre>
  </div>
  <div id="right">
    <h2>对话</h2>
    <div id="log"></div>
    <div id="row">
      <input id="m" placeholder="例如：往前走 1 米" onkeydown="if(event.key==='Enter')send()">
      <button onclick="send()">发送</button>
    </div>
    <label><input type="checkbox" id="tts"> 朗读回复</label>
  </div>
</div>
<script>
const logEl=document.getElementById('log');
function add(cls,text){const d=document.createElement('div');d.className=cls;
  d.textContent=text;logEl.appendChild(d);logEl.scrollTop=logEl.scrollHeight;}
function speak(t){if(!document.getElementById('tts').checked)return;
  try{speechSynthesis.cancel();const u=new SpeechSynthesisUtterance(t);
      u.lang='zh-CN';speechSynthesis.speak(u);}catch(e){}}
async function send(confirmDangerous){
  const inp=document.getElementById('m');const msg=inp.value.trim();if(!msg)return;
  inp.value='';add('u','你：'+msg);
  try{
    const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({message:msg,session_id:'web',
                           confirm_dangerous: !!confirmDangerous})});
    const d=await r.json();
    for(const s of (d.steps||[])){
      if(s.kind==='tool_call')add('t','→ 调用 '+s.tool+' '+JSON.stringify(s.args||{}));
      if(s.kind==='tool_result')add('t','← '+s.tool+': '+String(s.result).slice(0,200));
    }
    add('a','狗：'+d.reply);speak(d.reply);
    if(d.needs_confirmation){
      add('t','⚠ 该动作需要确认。');
      if(confirm('这是危险动作，确认要执行吗？')) send(true);
    }
  }catch(e){add('a','出错：'+e);}
}
async function cam(a){await fetch('/robot/'+(a==='start'?'frame':'stop'),{method:'POST'}).catch(()=>{});
  await fetch('http://127.0.0.1:8800/camera/'+a,{method:'POST'}).catch(()=>{});}
async function estop(){await fetch('/robot/stop',{method:'POST'});add('t','已急停');}
function pollVideo(){const i=document.getElementById('v');
  i.src='http://127.0.0.1:8800/camera/frame?t='+Date.now();}
async function pollStatus(){try{const r=await fetch('/robot/status');const d=await r.json();
  document.getElementById('s').textContent=JSON.stringify(
    {link:d.link,telemetry:d.telemetry,media_health:d.media_health},null,2);}catch(e){}
}
setInterval(pollVideo,300);setInterval(pollStatus,1500);
pollVideo();pollStatus();
</script></body></html>
"""


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return TEST_PAGE


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Go2 agent backend (runs on Windows)")
    ap.add_argument("--host", default=CONFIG.server.host)
    ap.add_argument("--port", type=int, default=CONFIG.server.port)
    args = ap.parse_args()

    log.info("=" * 62)
    log.info("  Go2 agent backend")
    log.info("  listening   : http://%s:%d", args.host, args.port)
    log.info("  test page   : http://127.0.0.1:%d/", args.port)
    log.info("  robot driver: %s", CONFIG.robot.driver_url)
    log.info("  model       : %s%s", CONFIG.llm.model,
             "" if CONFIG.llm.configured else "  (NO KEY -> mock model)")
    log.info("=" * 62)

    uvicorn.run(app, host=args.host, port=args.port,
                log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
