"""
mock_llm.py -- a stand-in "model" that makes the pipeline testable without an API key.

It is NOT a language model. It is a small keyword-driven script that produces the
same message shapes a real model would (tool calls, then a final answer), so the
whole chain -- graph, tools, safety guard, driver HTTP, UI streaming -- can be
exercised before a DeepSeek key exists.

Three rules learned the hard way while building it, each of which caused a silent
no-op when violated:

* **Turns must be scoped.** Conversation history persists across turns, so
  "has this tool already run?" has to mean "in *this* turn". Checking the whole
  history made the mock believe turn 1's motion had already happened, so every
  later turn did nothing and fell through to "I did not understand".
* **A status check is not the job.** Finishing as soon as any tool returns means
  answering right after `get_robot_status` and never issuing the motion. The job
  is done when the *action* tool has returned.
* **Keywords must match how people actually speak.** "往前走" was missing from an
  early keyword list that only had "前进", so the most natural phrasing fell
  through silently. The word sets live in module constants shared by the decision
  code and the "is there work left" checks so the two cannot drift apart.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

log = logging.getLogger("go2.agent.mock")


# --------------------------------------------------------------------------
# keyword sets, shared by the decision code and the "work left?" checks
# --------------------------------------------------------------------------

STATUS_WORDS = ("状态", "怎么样", "站着", "站着吗", "连接", "能不能走", "准备好")

MOTION_WORDS = (
    "走", "前进", "往前", "向前", "后退", "退后", "前", "后", "左", "右",
    "转", "圈", "跑", "站起来", "站起", "起身", "趴下", "停", "别动",
    "动一下", "跳舞", "舞蹈", "打招呼", "招呼", "招手", "挥手",
    "伸懒腰", "伸展", "比心", "倒立", "平衡站",
)

LOOK_WORDS = ("看", "画面", "前面有", "摄像头", "视野")

# Gesture keywords -> (action, params). Ordered: first match wins, so the more
# specific phrases come before the general ones.
GESTURES: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("招呼", "hello", {}),
    ("招手", "hello", {}),
    ("挥手", "hello", {}),
    ("伸懒腰", "stretch", {}),
    ("伸展", "stretch", {}),
    ("比心", "heart", {}),
    ("跳舞", "dance", {"which": 1}),
    ("舞蹈", "dance", {"which": 1}),
    ("倒立", "handstand", {"enable": True}),
    ("平衡站", "balance_stand", {}),
    ("站起来", "stand_up", {}),
    ("站起", "stand_up", {}),
    ("起身", "stand_up", {}),
    ("趴下", "stand_down", {}),
    ("停下", "stop", {}),
    ("停止", "stop", {}),
)


def _needs_motion(text: str) -> bool:
    return any(w in text for w in MOTION_WORDS)


def _needs_look(text: str) -> bool:
    return any(w in text for w in LOOK_WORDS)


def _last_human_text(messages: Sequence[BaseMessage]) -> str:
    for m in reversed(messages):
        if type(m).__name__ == "HumanMessage":
            content = m.content
            return content if isinstance(content, str) else str(content)
    return ""


def _turn_messages(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Messages belonging to the current turn: everything after the last human."""
    for i in range(len(messages) - 1, -1, -1):
        if type(messages[i]).__name__ == "HumanMessage":
            return list(messages[i + 1:])
    return list(messages)


def _returned_this_turn(messages: Sequence[BaseMessage], tool: str) -> bool:
    """Did `tool` return a result within the current turn?"""
    return any(isinstance(m, ToolMessage) and getattr(m, "name", "") == tool
               for m in _turn_messages(messages))


def _number_after(text: str, *words: str) -> Optional[float]:
    """Pull the number following one of `words`, e.g. "前进 2 米" -> 2.0."""
    for word in words:
        m = re.search(rf"{word}\s*([0-9]+(?:\.[0-9]+)?)", text)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                continue
    return None


class MockToolCallingModel(BaseChatModel):
    """Keyword-driven fake chat model with real tool-calling behaviour."""

    cfg: Any = None

    @property
    def _llm_type(self) -> str:
        return "go2-mock"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "MockToolCallingModel":
        """Accept tools and ignore them -- the mock decides from keywords.

        Tools may arrive as LangChain tool objects, OpenAI-style schema dicts, or
        bare names; all three shapes are handled so a caller cannot trip here.
        """
        def name_of(t: Any) -> Optional[str]:
            n = getattr(t, "name", None)
            if isinstance(n, str):
                return n
            if isinstance(t, str):
                return t
            if isinstance(t, dict):
                fn = t.get("function")
                if isinstance(fn, dict):
                    return fn.get("name")
                if isinstance(t.get("name"), str):
                    return t["name"]
            return None

        self._bound_tool_names = [n for n in (name_of(t) for t in (tools or [])) if n]
        return self

    # -- decision logic ---------------------------------------------------

    def _decide(self, messages: Sequence[BaseMessage]) -> AIMessage:
        text = _last_human_text(messages)

        # What is already done *this turn*? History from earlier turns must not
        # count, or later turns do nothing.
        motion_done = _returned_this_turn(messages, "do_robot_action")
        stop_done = _returned_this_turn(messages, "emergency_stop")
        camera_done = _returned_this_turn(messages, "look_through_camera")
        status_done = _returned_this_turn(messages, "get_robot_status")

        # If the last message is a tool result and the job is finished, answer.
        if isinstance(messages[-1], ToolMessage):
            if motion_done or stop_done or camera_done:
                return AIMessage(content=self._summarise(messages[-1]))

        wants_status = any(k in text for k in STATUS_WORDS)
        wants_motion = _needs_motion(text)
        wants_look = _needs_look(text)

        # 1. Look at something: camera on, then grab a frame.
        if wants_look and not camera_done:
            calls: list[dict[str, Any]] = []
            if not status_done:
                calls.append({"name": "get_robot_status", "args": {}, "id": "mock-status"})
            calls.append({"name": "camera_control",
                          "args": {"action": "start"}, "id": "mock-cam"})
            calls.append({"name": "look_through_camera", "args": {}, "id": "mock-look"})
            return AIMessage(content="", tool_calls=calls)

        # 2. Status first, then act. Scoped to this turn.
        if (wants_status or wants_motion) and not (status_done or motion_done):
            return AIMessage(content="", tool_calls=[
                {"name": "get_robot_status", "args": {}, "id": "mock-status"}])

        # 3. Read the status and nothing more was asked: describe it in prose
        #    rather than dumping JSON at the user.
        if (isinstance(messages[-1], ToolMessage)
                and getattr(messages[-1], "name", "") == "get_robot_status"
                and not wants_motion and not wants_look):
            return AIMessage(content=self._describe_status(messages[-1]))

        # 4. Emergency stop outranks everything else.
        if any(k in text for k in ("急停", "马上停", "立刻停", "别动", "危险", "停下")):
            return AIMessage(content="", tool_calls=[
                {"name": "emergency_stop", "args": {}, "id": "mock-stop"}])

        # 5. Named gestures.
        if not motion_done:
            for keyword, action, params in GESTURES:
                if keyword in text:
                    return AIMessage(content="", tool_calls=[
                        {"name": "do_robot_action",
                         "args": {"name": action, "params": params},
                         "id": f"mock-{action}"}])

        # 6. Motion with an optional distance or angle.
        if not motion_done:
            distance = _number_after(text, "前进", "走", "后退", "退")
            degrees = _number_after(text, "左转", "右转", "转")
            turns = _number_after(text, "圈")

            action: Optional[str] = None
            params: dict[str, Any] = {}
            if "后退" in text or "退后" in text:
                action, params = "walk_backward", {"distance": distance or 0.5}
            elif "前进" in text or "往前" in text or "向前" in text or "走" in text:
                action, params = "walk_forward", {"distance": distance or 1.0}
            elif "左转" in text:
                action, params = "turn_left", {"degrees": degrees or 90.0}
            elif "右转" in text:
                action, params = "turn_right", {"degrees": degrees or 90.0}
            elif "转圈" in text:
                action, params = "spin", {"turns": turns or 1.0}
            elif "左" in text:
                action, params = "strafe", {"distance": 0.5, "direction": "left"}
            elif "右" in text:
                action, params = "strafe", {"distance": 0.5, "direction": "right"}

            if action:
                return AIMessage(content="", tool_calls=[
                    {"name": "do_robot_action",
                     "args": {"name": action, "params": params},
                     "id": f"mock-{action}"}])

        # 7. Fall back to an answer that admits it is a stand-in.
        return AIMessage(content=(
            "（当前是模拟模型，没有接入 DeepSeek。）我没听懂要做什么具体动作。"
            "可以试试：\"站起来\"、\"往前走 1 米\"、\"左转 90 度\"、\"打个招呼\"、\"停\"。"
        ))

    # -- result rendering -------------------------------------------------

    def _describe_status(self, tool_msg: ToolMessage) -> str:
        import json
        content = tool_msg.content if isinstance(tool_msg.content, str) else str(tool_msg.content)
        try:
            d = json.loads(content)
        except Exception:  # noqa: BLE001
            return f"（模拟模型）状态：{content[:200]}"
        height = d.get("body_height")
        standing = isinstance(height, (int, float)) and height > 0.15
        bits = [
            f"链路 {d.get('link_state')}",
            f"机体高度 {height} 米（{'站着' if standing else '趴着'}）",
            f"error_code {d.get('error_code')}",
        ]
        if d.get("temperature") is not None:
            bits.append(f"温度 {d['temperature']}")
        return "（模拟模型）机器狗当前：" + "，".join(bits) + "。"

    def _summarise(self, tool_msg: ToolMessage) -> str:
        """Turn a tool result into one short, honest sentence."""
        tool = getattr(tool_msg, "name", "?")
        content = tool_msg.content if isinstance(tool_msg.content, str) else str(tool_msg.content)

        if tool == "look_through_camera":
            return "（模拟模型）已取到当前画面，请看视频区。"
        if tool == "emergency_stop":
            return "已发送急停。"
        if tool == "camera_control":
            return "摄像头操作已完成。"
        if tool == "do_robot_action":
            import json
            try:
                data = json.loads(content)
            except Exception:  # noqa: BLE001
                return f"（模拟模型）动作返回：{content[:200]}"
            if data.get("refused"):
                return f"动作被安全策略拒绝：{data.get('reason')}"
            if not data.get("ok"):
                return f"动作失败：{data.get('error') or data.get('message')}"
            measured = data.get("measured") or {}
            bits = []
            if measured.get("distance_moved") is not None:
                bits.append(f"实际位移 {measured['distance_moved']} 米")
            if measured.get("duration_s") is not None:
                bits.append(f"耗时 {measured['duration_s']} 秒")
            tail = ("，" + "，".join(bits)) if bits else ""
            return f"（模拟模型）{data.get('message') or '动作已完成'}{tail}"
        if tool == "get_robot_status":
            return self._describe_status(tool_msg)
        return f"（模拟模型）{tool} 返回：{content[:200]}"

    # -- required BaseChatModel plumbing ---------------------------------

    def _generate(self, messages: Sequence[BaseMessage], stop: Optional[list[str]] = None,
                  run_manager: Optional[CallbackManagerForLLMRun] = None,
                  **kwargs: Any) -> ChatResult:
        msg = self._decide(messages)
        return ChatResult(generations=[ChatGeneration(message=msg)])
