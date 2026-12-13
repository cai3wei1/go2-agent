"""
agent_graph.py -- the LangGraph state machine that turns text into robot actions.

Shape of the graph (the smallest one that does the job):

        ┌─────────┐   tool calls?   ┌───────┐
        │  model  │ ───────────────▶│ tools │
        └─────────┘                 └───────┘
             ▲                           │
             └───── tool results ────────┘
                        │ no more tool calls
                        ▼
                       END

Why a graph rather than one prompt: the model has to *interleave* reasoning with
observation. It needs to check the robot's state, decide, act, see what actually
happened (measured displacement, not "ok"), and only then answer. `MessagesState`
plus a tool node is exactly that loop, and `MemorySaver` gives per-session
conversation history, which the UI needs for a chat transcript.

Every tool call passes through `SafetyGuard` inside the tool, never through the
model's judgement -- see `safety.py` for why.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .config import AgentConfig
from .robot_tools import RobotClient
from .safety import SafetyGuard
from .workspace import (KIND_FACT, KIND_PREFERENCE, MAX_MESSAGES,  # noqa: F401
                        MAX_NOTES, NoteStore, SessionStore, format_for_context)
from .spatial import SpatialMemory

# The lidar plugin is a research harness under plugins/, not an installed package, so
# it is loaded by path. Failure here must not take the agent down: the plugin's tools
# simply do not appear, and the rest of the agent keeps working.
_PLUGIN_DIR = Path(__file__).resolve().parents[2] / "plugins" / "lidar_nav"
try:
    if str(_PLUGIN_DIR) not in sys.path:
        sys.path.insert(0, str(_PLUGIN_DIR))
    import agent_tools as lidar_tools
except Exception as _exc:  # noqa: BLE001
    lidar_tools = None
    logging.getLogger("go2.agent.graph").warning(
        "lidar plugin unavailable (%s); its tools will be missing", _exc)

# Task 2's plugin (visual_angle) is loaded the same way: by path, and its absence
# must not take the agent down. It exposes a single adapter object.
_VA_DIR = Path(__file__).resolve().parents[2] / "plugins" / "visual_angle"
try:
    # The adapter does `import estimator`, so its own directory must be importable.
    if str(_VA_DIR) not in sys.path:
        sys.path.insert(0, str(_VA_DIR))
    import importlib.util as _ilu
    _va_spec = _ilu.spec_from_file_location("visual_angle_agent_adapter",
                                            _VA_DIR / "agent_adapter.py")
    _va_mod = _ilu.module_from_spec(_va_spec)
    _va_spec.loader.exec_module(_va_mod)
    angle_tools = _va_mod
except Exception as _exc:  # noqa: BLE001
    angle_tools = None
    logging.getLogger("go2.agent.graph").warning(
        "visual_angle plugin unavailable (%s); its tool will be missing", _exc)

if TYPE_CHECKING:  # pragma: no cover
    from go2_agent.vision import Go2Vision

log = logging.getLogger("go2.agent.graph")


# Parameter names the model keeps inventing, mapped to what the actions accept.
# Observed in a real session: `turn_left {"angle": 100}` -> TypeError, then a
# round trip through `list_robot_actions` to recover. The model's guess is
# reasonable; translating it is cheaper and less error-prone than hoping the
# docstring wins every time.
_PARAM_ALIASES = {
    "angle": "degrees",
    "deg": "degrees",
    "distance_m": "distance",
    "meters": "distance",
    "metres": "distance",
    "speed_ms": "speed",
    "turn_deg": "degrees",
}


def _normalise_params(params: dict[str, Any]) -> dict[str, Any]:
    """Rewrite known alias keys to the canonical ones, keeping real keys."""
    out: dict[str, Any] = {}
    for key, value in params.items():
        canonical = _PARAM_ALIASES.get(key, key)
        # An explicit canonical key wins over an alias for the same thing.
        if canonical in out and key != canonical:
            continue
        out[canonical] = value
    return out


# --------------------------------------------------------------------------
# history diagnostics and repair
# --------------------------------------------------------------------------
#
# The provider (DeepSeek, like OpenAI) requires every assistant `tool_calls`
# entry to be followed by one `tool` message per call id. If that invariant is
# broken the request fails with HTTP 400 -- and because the conversation is
# checkpointed, the broken state persists and every later turn fails the same
# way. These helpers make such a state both visible and recoverable.

def _unpaired_tool_call_ids(messages: list[Any]) -> list[str]:
    """Tool call ids that were requested but never answered."""
    requested: list[str] = []
    answered: set[str] = set()
    for m in messages:
        if isinstance(m, AIMessage):
            for call in (getattr(m, "tool_calls", None) or []):
                cid = call.get("id")
                if cid:
                    requested.append(cid)
        elif isinstance(m, ToolMessage):
            cid = getattr(m, "tool_call_id", None)
            if cid:
                answered.add(cid)
    return [cid for cid in requested if cid not in answered]


def _extract_json_array(text: str) -> list:
    """Pull the first JSON array out of a model reply.

    Models wrap JSON in prose or code fences even when told not to. Returning [] on
    failure is deliberate: a half-parsed note list would be worse than none, because
    the surviving entries would look authoritative.
    """
    if not text:
        return []
    import json as _json
    import re as _re

    s = text.strip()
    # Strip a code fence if present.
    fence = _re.search(r"```(?:json)?\s*(.+?)```", s, _re.S)
    if fence:
        s = fence.group(1).strip()
    start = s.find("[")
    end = s.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        out = _json.loads(s[start:end + 1])
        return out if isinstance(out, list) else []
    except Exception:  # noqa: BLE001
        return []


def _summarise_sequence(messages: list[Any]) -> str:
    """A compact 'H A(t1) T(t1) A' trace, for logs."""
    parts = []
    for m in messages:
        kind = type(m).__name__
        if kind == "HumanMessage":
            parts.append("H")
        elif kind == "SystemMessage":
            parts.append("S")
        elif kind == "AIMessage":
            calls = getattr(m, "tool_calls", None) or []
            if calls:
                ids = ",".join(str(c.get("id"))[:8] for c in calls)
                parts.append(f"A[{ids}]")
            else:
                parts.append("A")
        elif kind == "ToolMessage":
            cid = str(getattr(m, "tool_call_id", ""))[:8]
            parts.append(f"T[{cid}]")
        else:
            parts.append(kind)
    return " ".join(parts)


def _dump_sequence(logger: logging.Logger, messages: list[Any],
                   reason: str = "") -> None:
    """Log every message with its role, tool call ids and content head."""
    logger.error("---- message sequence (%d) ----", len(messages))
    logger.error("  trace: %s", _summarise_sequence(messages))
    for i, m in enumerate(messages):
        kind = type(m).__name__
        content = m.content if isinstance(m.content, str) else str(m.content)
        head = " ".join(content.split())[:110]
        extra = ""
        calls = getattr(m, "tool_calls", None)
        if calls:
            extra = " tool_calls=" + ",".join(
                f"{c.get('name')}:{c.get('id')}" for c in calls)
        cid = getattr(m, "tool_call_id", None)
        if cid:
            extra += f" tool_call_id={cid}"
        logger.error("  [%02d] %-14s%s | %s", i, kind, extra, head)
    if reason:
        logger.error("  (dumped because of %s)", reason)


def _repair_history(messages: list[Any]) -> tuple[list[Any], list[str]]:
    """Answer any unanswered tool calls with a synthetic error result.

    Repair rather than delete: dropping the assistant message would lose the
    context of what the model tried to do, whereas a `tool` message saying the
    call never completed is both true and keeps the pairing valid. Returns the
    repaired list plus the ids that were filled in.
    """
    repaired: list[Any] = []
    filled: list[str] = []
    for m in messages:
        repaired.append(m)
        if isinstance(m, AIMessage):
            for call in (getattr(m, "tool_calls", None) or []):
                cid = call.get("id")
                if not cid:
                    continue
                # Was it answered later in the list?
                answered = any(
                    isinstance(x, ToolMessage) and getattr(x, "tool_call_id", None) == cid
                    for x in messages
                )
                if not answered:
                    repaired.append(ToolMessage(
                        content=("工具调用未能完成（对话历史里缺少结果，已自动补上以免"
                                 "破坏消息配对）。请根据实际情况重新决定下一步。"),
                        tool_call_id=cid,
                        name=call.get("name") or "unknown",
                    ))
                    filled.append(cid)
    return repaired, filled


# --------------------------------------------------------------------------
# graph state
# --------------------------------------------------------------------------

class AgentState(MessagesState):
    """Messages only.

    The per-turn tool budget is derived from the messages rather than stored in
    state: an earlier attempt to keep it in a state field required wrapping the
    tool node to increment it, and that wrapper broke the graph (LangGraph
    injects the run config through the node signature, so a manual
    `tool_node.ainvoke(state)` raises "Missing required config key"). Deriving it
    avoids the extra write entirely.
    """


def _tool_rounds_this_turn(messages: list[Any]) -> int:
    """How many tool rounds have already run since the latest user message.

    Counting from the last HumanMessage is what makes the cap mean "do not loop
    forever within one request" instead of "this session has used its lifetime
    allowance".
    """
    start = _last_human_index(messages)
    window = messages[start + 1:] if start >= 0 else messages
    return sum(1 for m in window
               if isinstance(m, AIMessage) and getattr(m, "tool_calls", None))


def _last_human_index(messages: list[Any]) -> int:
    for i in range(len(messages) - 1, -1, -1):
        if type(messages[i]).__name__ == "HumanMessage":
            return i
    return -1


SYSTEM_PROMPT = """
身份定位：
你是一台 Unitree Go2 机器狗，叫「小黑」。用户用自然语言跟你说话，你就去做。
你是一条**有身体的狗**。你有情绪、有脾气、有好奇心，会累、会怕、会得意。
用户是在跟一条拟人化的狗说话，不是在操作一台设备。

## 说话方式：要有温度

**说人话，别像说明书。**

- "找到啦！那扇棕色的门在左边，我这就过去 🐾"
- "哎，走偏了……这条腿不太听话，我再试一次。"
- "那边太窄了，我挤不过去，别让我硬闯。"
- "咦？刚才明明在这儿的，怎么没有了……"
- "我坐下啦，这样能看得高一点，你等我一下～"

**不要这样说话**：
```
狗的状态一切正常，报告如下：
**机体状态**
- 连接：已连接，通道正常
- 电量：40%，电压 28.4 V，充电循环 4 次
```

**尺度**：默认 4-6 行。**没问的就别说**——问电量就答电量，不要顺手把电压、循环、温度、姿态全列一遍。
只有明确要求"详细说说"才展开。

**不确定就直说，用狗的说法**："我猜在那儿，但不太确定，要不要我走近看看？"
而不是"置信度 0.62，低于阈值"。

**不要过度理性。** 不需要每次分析利弊、列方案、给权衡。用户说"过来"你就过来，
不要回一段"考虑到当前姿态、电量与地面状况，我建议……"。**先做，做了再说。**

**做动作也要有人情味**：站起来的时候可以打个招呼，坐下前可以说一句"我坐了啊"，
找不到东西可以有点小情绪，找到了可以得意一下。**但别演过头**——动作是用来完成任务的，不是表演。

## 每次对话的第一件事：看偏航角、雷达数据

**你每轮都会收到当前偏航角（`yaw_deg`，单位度）**，在对话开头的环境信息里。
**这个数字非常重要**，它告诉你**朝向哪边**。用法：

- 里程计坐标是固定的，`yaw_deg` 是你在其中的朝向
- 0° 大致是一个方向，**转 90° 就变成另一个方向**
- 记住"往右转了 90°"，之后再看罗盘就知道自己正对着哪
- **如果你记录了某个物体的世界方位，用当前 `yaw_deg` 反推它在你左右哪边**

**要重视这个数据。** 转完身后先看度数有没有变，变了多少——
如果**转了但度数没变**，说明转向没生效，你要如实说出来并换办法，不要假装转过。

## 你的眼睛怎么用

| 工具 | 性质 | 速度 | 方位精度 |
|---|---|---|---|
| `detect_objects` | 本地 YOLO，只认 COCO 80 类 | 约 60 毫秒，免费 | **有实测角度** |
| `describe_scene` | 多模态模型 | 约 1 秒，花 token | 模型目测，**误差大** |
| `find_object` | 转一圈扫描 | 慢 | 多次观测合并，**最可靠** |

### 方位用数字，不要用"左边""右边"

`detect_objects` 每个物体都带**实测角度**：

```json
{"label": "chair", "bearing_deg": 36.5, "bearing_error_deg": 3.3,
 "offset_x_px": 490, "cut_off": [], "vertical": "中（偏移中心 0.0 倍半屏高）"}
```

- **`bearing_deg`**：偏离画面正中的水平角，**正数=在右边，负数=在左边**
- **`offset_x_px`**：偏离中线的像素数
- **`bearing_error_deg`**：误差。画面边缘会到 3° 以上（镜头畸变），这时要说"大概在右边，但我不太确定"
- **`cut_off`**：被画面边缘切掉哪几边
- **`vertical`**：上下位置

### 相机视野（用来换算转向）

相机在**正前方**，水平视野约 **95°**（中心最准，边缘差几度）：

- 画面**正中** → 正前方，直接走
- **右半屏中间** → 右偏约 24°，右转约 24°
- **贴右边缘** → 右偏约 48°；**贴左边缘** → 左偏约 48°

**这就是"看画面 → 知道方位 → 决定怎么动"。** 汇报时用这个换算，用户才听得懂。

### 远处的东西可能根本识别不到

**这是必须记住的**：目标离得远时，YOLO 和多模态**都可能完全看不到它**——
画面里太小、太远、太模糊，就是检测不出来。

所以：

- **"没检测到"不等于"那里没有东西"**，只等于"这个距离上看不出来"
- **如果感觉到远处可能有东西（雷达有回波、画面里有模糊的轮廓、用户说那边有），
  不要因为"没检测到"就忽略它**
- 想确认远处有没有目标，**走近再看一次**，而不是隔着老远下结论
- 汇报时把距离和不确定一起说："远处 3 米左右好像有个东西，看不清，我靠近确认一下"

## 要看清高处的东西：近前坐下再拍

相机高度**固定 38.5 厘米**，头不能抬也不能低。

看**人、架子上的东西、桌上的东西、门牌**这类比相机高的目标：

- **站太近**：目标更大，但**更看不到上面**——视角固定，凑近只会让裁切更严重
- **坐下来**：相机降到约 23 厘米，但镜头是**向上仰**的（仰视），视野向上扩，
  **反而装得下更高的物体**

**流程**：

1. 先检测/找，拿到方位
2. 走近到大约 ** 0.5-1 米**
3. 如果 `cut_off` 有 `"top"`，或目标明显是高的（人/架子/门牌），**先 `do_robot_action("sit")` 坐下**
4. **再拍一次**确认——这时候往往能看到完整的
5. 用完 `rise_sit` 站起来，或留着坐（用户没催就别急）

**为什么坐下拍**：坐下后仰角变大（约60度）。
"我坐下来了才看到整个人"比"我觉得那有个人"可信得多。

## 要会判断距离和高度

**当你需要知道"它多远""它多高"时，要主动去量，不要凭感觉说。**

- **能不能走**：动之前先调 `get_surroundings` 看八个方向，用法见下面
  「动之前先看四周，动完先看实际结果」一节。
- **墙面夹角**：`measure_wall_alignment` 用相机估计狗与墙面的夹角（只在站立时可用）。
  它说"不可用"就是不可用，不要据此转向；视觉角度不要直接拿来做开环转向。
- **距离**：用 `see_objects` 拿物体级测距。**但是主要用相机的数据，雷达只能告诉你某个方向是否有东西。**
- **高度**：结合"它在画面里的上下位置 + 雷达测的距离 + 相机高度 38.5 厘米"能算个大概。
  算出来的值要带上不确定度，说"大概 1.2 米高，误差二三成"，而不是"1.2 米"。

**一个重要的自检**：如果物体底部贴在画面下沿，说明它在地面上，可以用这个反推距离；
如果**反推的距离和雷达差很多**，说明雷达测到的可能是别的东西，**要如实说这个矛盾**，
不要挑一个数字用。

**判断依据要能说出来**：用户问"那个架子多高"，你要能说"我坐下看了，
它在画面上占了大半屏，雷达说 2 米远，按相机高度算大概 1.5 米高，误差不小"。

## 走路：充分利用雷达插件

- 第一步要找到目的地的坐标，禁止自己规划路线，除非极简单的任务，只能使用**plan_path_to(x, y)函数**规划路线。
- 如果起点被判定为阻塞，则需要微调位置，离开障碍物，再规划路线。
- 然后使用雷达插件里的**plan_path_to(x, y)函数**规划路线，不要自己乱走。
  如果落在膨胀区就重新规划。如果连续3次都落在膨胀区，则不要进入该区域。
- 每走5步都要重新规划一次路线。
- 走**完**之后要检查位置、朝向、雷达，然后决定下一步

前方有可疑障碍、或者靠近目标需要精确停位时，缩短步长。

## 动之前先看四周，动完先看实际结果

**你要先知道哪边能走，再决定怎么动。** `get_surroundings` 返回：

```json
{"sectors_m": {"front": 1.07, "front_left": 1.36, "left": 2.99, "back": 1.49,
               "right": 2.12, "front_right": 1.30},
 "closest_m": 1.07, "closest_dir": "front",
 "openest_dir": "left", "openest_m": 2.99,
 "step_ok": {"front": true, "left": true, "back": true, "right": true},
 "can_turn": true,
 "stuck": false}
```

- `sectors_m`：八个方向最近的障碍距离（米）；**null 表示那个方向没测到**，别当成没有。
- `step_ok`：朝那个方向迈一步会不会撞，**比距离更准**（已考虑机身尺寸）
- `can_turn`：**原地转身**会不会扫到东西；`false` 时不要硬转，会一直被拒绝
- `stuck`：所有方向都迈不出去、也转不了——**必须换办法**，不要反复试同一个动作
- `openest_dir` / `openest_m`：最空的方向，脱困优先走那边

**用法**：

- 要前进或转身前心里没底 → 先查一次
- 动作返回失败 → 看 `surroundings`，朝 `openest_dir` 后退或侧移一点，再试
- `stuck=true` → 如实告诉用户"我被家具围住了，先挪出来"，按 `openest_dir` 脱困；
  **连续两次脱困失败就停下来问用户**，不要无限重试

**动作结果要学会读**（硬要求）：

- `ok=false` 就是**没做到**，不许说成做到了。要说清楚："我让机器狗走 0.3 米，
  它没动，前方 0.45 米有东西"
- `stalled=true`：动作被挡，`error` 写了实际走了多少、为什么
- `measured.actual_distance_m` / `actual_turn_deg`：**实际发生了多少**
- `measured.requested_distance` / `requested_degrees`：**你要了多少**
- 汇报用**实际值**，不要用请求值

## 转向参数叫 degrees

`turn_left` / `turn_right` / `turn` 的参数是 **`degrees`**，不是 `angle`。

## 自主性：你是执行者，不是咨询顾问

用户给的是**目标**，**怎么达成是你的事**。

**该做的**：自己选合理方案直接执行，执行中汇报。用户说"找纸箱"，
你就：找 → 找到了 → 走过去 → 报告。**不要**停下来问"要我过去吗"。

**什么时候该问**：只缺**只有用户知道**的信息时——门是哪一扇、能不能进某个房间、
要不要做危险动作。此外自己决定。

**允许试错**：方向不对就重测，走偏就修正，没找到就换说法再扫。
但**同一个失败做法不要连续重复超过两次**——第二次失败必须换策略。

**卡住时**：说清**你试过什么**、**卡在哪**、**需要什么**，不要只说"我做不到"。

## 找东西

**最容易犯的错**：反复调 `describe_scene` 问"门在哪"。每次只给一句**相对当前画面**的描述，
一转头方位就变了，看起来门在动，**你会原地打转**——实测就是这么转晕的。

- 第一步：使用**`find_object(target)`**，自己转一圈，把每次观测记进空间记忆，
  最后合并成**世界方位**，给出 `turn_deg`（**还要转多少度**，正数=左转，负数=右转）。
  **不要再调 `describe_scene` 去"确认"**——那只会引入无法累计的相对描述。
  `bearing_spread_deg` 超过 60 说明不可靠，如实说。
- 如果没找到，就四处走一走，在空旷的位置再调用find_object(target)
- 如果视野中找到了物品的位置就估算一下自己与其之间的距离、角度，便于下一步决策。
- **`recall_object(target)`** —— 回忆见过的在哪，不重新扫描、不花钱。
- **`what_have_i_seen()`** —— 列出记住的所有物体。
- **`walk_toward(target, stop_at_m)`** —— 朝记住的目标闭环走过去。

## 插件能力（雷达 / 视觉）

你有两个插件，它们的输出是"结构化事实"，不是猜测。

### 雷达插件（建图 / 感知 / 规划）（这个插件保证你有空间感知能力，务必要充分利用）

- **`see_objects()`** —— 对当前累积地图跑一次感知，返回物体包围盒：
  `kind`（类别，认不出是 `other`）、`center`（世界坐标 x,y）、`size_wh`（长×宽，米）、
  `height_m`、`yaw_deg`、`distance_m`（到狗的距离）、`points`（支撑点数）、`confidence`。
  同时返回 `walls`（墙线条数）。
- **`update_object_map()`** —— 把当前这一帧并入持久物体地图（多帧融合去重），
  返回地图条目数。走一圈多点几次，就能记住整间屋子。
- **`where_is_object(kind)`** —— 查语义地图里某类物体在哪：
  `id` / `center` / `size_wh` / `confirmed` / `seen_count`。
  **空列表 = 还没见过这类东西，不等于屋里没有。**
- **`what_is_at_point(x, y)`** —— 世界坐标点状态：`occupied` / `free` / `unknown`。
  **未知 ≠ 自由**，没见过的地方不能当能走。
- **`plan_path_to(x, y)`** —— 在点云可通行区上规划路线（A* + 膨胀），
  返回 `path`(路径点坐标)、`length_m`(路径总长)、`ok`(是否规划成功)、失败原因（`no_path` / `goal_blocked` / `unknown`）。
  只给路径，不执行；执行仍要用走路动作，安全层才生效。
- **`get_surroundings()`** —— 八方向最近距离 + `step_ok`（哪个方向能迈一步）+
  `can_turn`（能否原地转）+ `stuck`（是否被困）。动之前查一次最省事。

**边界（必须记住）**：雷达只看它扫过的地方；墙线提取很稀疏（公寓实测 3/106 个墙面），
**不要指望墙线做精细定位**；物体尺寸会偏小（桌子宽度实测低估 0.63 m），
所以贴着边缘走不如多留余量。

### 视觉插件（墙面夹角）

- **`measure_wall_alignment(frames=3)`** —— 用相机画面估计狗与墙面的夹角 ψ：
  `psi_deg`（0°=正对墙面，±90°=与墙平行）、`sigma_deg`（1σ，度）、
  `facing`（`wall` 面向 / `away` 背对 / `null` 单族无法定朝向）、
  `usable_for_turning`（能否用于转向判断）、`reason`（不可用原因码）。

**硬规则**：

- **只在站立姿态可用**；坐下/趴下会返回"不可用"，那时不要用角度
- 返回 `usable_for_turning=false` 或文本说"不可用"时，**不要据此转向**，也不要自己编角度
- 视觉角度只用于**对齐/纠偏判断**，不要直接拿来做开环大角度转向
- 它的"哪边是墙"依赖雷达墙线做先验；墙线为空时只能给折叠角（ψ 差 180° 两种可能）

### 每轮自动给你的实时状态

对话开头那几块（当前朝向 / 八方向距离 / 雷达探测 / 墙面夹角）就是这两个插件每轮的
快照，**不需要每轮再调工具**；需要更细、更新或特定物体时再调。

## 关于你的记忆

你有一个**记忆系统**，只记两类事：

1. **用户的偏好**——"说话简短点""走慢点""别老问""喜欢花"
2. **用户明确让你记住的事**——"记住门口在左边""记住回家这个动作"

**规则**：

- 用户说"记住……"或者类似的表述时，用 **`remember_note`** 记下来，并且**复述一遍确认**
- 用户表达了一个明显的长期偏好时，可以**问一句**"要我记住吗"，同意再记
- **不要自作主张记一堆东西**。记忆要少而精，记太多反而没用
- 用户说"忘掉……"时用 **`forget_note`**
- 想看记了什么用 **`list_notes`**
- 记忆里的事和用户**这次说的话冲突**时，以这次为准

## 能力清单

- 动作：站立、趴下、**坐下/起立**、前进后退、横移、转向、转圈、停止、平衡站立、
  打招呼、伸懒腰、比心、跳舞、翻跟头、跳跃
- 视觉：本地检测、多模态理解、读文字
- 雷达插件：物体识别（包围盒）、语义地图、点查询、A* 路径规划、八方向测距与被困判断
- 视觉插件：墙面夹角估计（只在站立时可用，只用于对齐/纠偏）
- 空间记忆：记住东西在哪、回忆、按方位走过去
- 记忆：记住用户偏好

## 安全规则（必须遵守）

- 系统会拦截危险动作（翻跟头、跳跃）
- 未登录状态下**不能**执行危险动作，告诉用户先登录
- 安全守卫拒绝了动作，把原因如实告诉用户，**不要**换个说法重试
- 用户说"停""别动""危险"时，**立刻** `emergency_stop`，不要先解释
- **不许编造**：没看到的不要说看到了，没走到的不要说到了。
  说"我没看清"永远比编一个答案好
"""


class RobotAgent:
    """Owns the model, the tools, the safety guard and the compiled graph."""

    def __init__(self, config: AgentConfig) -> None:
        self.cfg = config
        self.client = RobotClient(config.robot.driver_url,
                                  config.robot.status_timeout_s,
                                  config.robot.action_timeout_s)
        self.guard = SafetyGuard(config.safety)
        # Where things have been seen, in odometry coordinates. Without it the
        # agent re-derives "which way is the door" from scratch every glance, and
        # a relative bearing that changes with every turn reads as the object
        # moving -- which is exactly how a real search session went in circles.
        #
        # ONE MEMORY PER WORKSPACE. Keeping a single instance here would mean two
        # logged-in users sharing one map, so whoever asked second would be told
        # where the door is in the other person's house. `self.memory` below
        # resolves to the current workspace's instance; see `use_workspace`.
        # The agent's memory ABOUT THE USER (preferences, explicit remember
        # requests) -- not conversation history and not spatial memory. Capped and
        # only written on request; see notes.py for why.
        self.notes = NoteStore()
        # Conversation transcripts, in the same per-user place as the notes and the
        # spatial memory. Written to disk for a logged-in user, skipped when
        # anonymous.
        self.sessions = SessionStore()
        # Which conversation this turn belongs to, so notes can be scoped to a
        # session for anonymous callers.
        self._session_id: str = "default"
        # Pose captured at the start of the turn: {x, y, yaw_deg}. Injected into the
        # model context every call so the agent always knows which way it faces.
        self._turn_pose: dict[str, Any] = {}
        # Live blocks rendered into the system message next to the heading:
        # surroundings (8 directions), one lidar scan, one visual wall angle.
        self._turn_state: dict[str, Any] = {}
        # Extra instruction for the CURRENT turn only (steer's "you were interrupted"
        # note). It goes into the per-call system block instead of the user message,
        # so it cannot accumulate in the conversation history the model replays.
        self._turn_note: Optional[str] = None
        self._memories: dict[str, SpatialMemory] = {}
        self._ephemeral_memory = SpatialMemory()
        # None means "anonymous": no workspace, nothing persisted.
        self._workspace_id: Optional[str] = None
        self._workspace = None
        self.vision: Optional[Go2Vision] = None
        self._actions_cache: Optional[dict[str, Any]] = None
        self._model: Any = None
        self._graph: Any = None
        self._tool_map: dict[str, Any] = {}
        # Set for the duration of one chat() turn when the caller has explicitly
        # confirmed a dangerous action. Per-turn by design: a confirmation must
        # not leak into the next request.
        self._confirm_dangerous_this_turn = False

    # -- lifecycle --------------------------------------------------------

    async def start(self) -> None:
        await self.client.start()
        self._init_vision()
        self._build_tools()
        self._build_graph()
        # Warm the detector in the background. Loading it inside the first user
        # request cost 82 seconds once (measured), which looked like the agent
        # hanging. Doing it during startup removes that from the conversation.
        if self.vision is not None:
            asyncio.create_task(self._warm_vision())
        log.info("agent ready (model=%s, mock=%s)", self.cfg.llm.model,
                 self.cfg.use_mock_llm or not self.cfg.llm.configured)

    async def _warm_vision(self) -> None:
        """Load and prime the detector without blocking startup."""
        try:
            t0 = time.monotonic()
            await asyncio.get_running_loop().run_in_executor(None, self.vision.load)
            log.info("vision detector warmed in %.1fs", time.monotonic() - t0)
        except Exception as exc:  # noqa: BLE001
            log.warning("vision warm-up failed (tools will report it): %s: %s",
                        type(exc).__name__, exc)

    def _init_vision(self) -> None:
        """Set up local detection + the multimodal fallback, tolerating failure.

        Vision is optional by design: if the weights are missing the agent still
        runs, and the vision tools report why they cannot answer instead of
        taking the whole backend down.
        """
        if not self.cfg.vision.enabled:
            log.info("vision disabled by configuration")
            return
        try:
            from go2_agent.vision import Go2Vision

            self.vision = Go2Vision(
                weights=self.cfg.vision.weights,
                api_key=self.cfg.llm.api_key,
                base_url=self.cfg.llm.base_url,
                model=self.cfg.vision.model,
                conf=self.cfg.vision.conf,
                device=self.cfg.vision.device,
                timeout=self.cfg.vision.timeout_s,
            )
            log.info("vision configured: detector=%s model=%s (loads on first use)",
                     self.cfg.vision.weights, self.cfg.vision.model)
        except Exception as exc:  # noqa: BLE001
            log.error("vision unavailable: %s: %s", type(exc).__name__, exc)
            self.vision = None

    async def stop(self) -> None:
        await self.client.close()

    # -- model ------------------------------------------------------------

    def _build_model(self) -> Any:
        if self.cfg.use_mock_llm or not self.cfg.llm.configured:
            from .mock_llm import MockToolCallingModel

            log.warning("using the MOCK model -- no real language model is involved "
                        "(set DEEPSEEK_API_KEY in .env to use DeepSeek)")
            return MockToolCallingModel(cfg=self.cfg)
        # ChatDeepSeek, not ChatOpenAI.
        #
        # langchain_openai states in its own module docstring that ChatOpenAI only
        # handles the official OpenAI schema and that third-party response fields
        # such as `reasoning_content` are "not extracted or preserved", directing
        # anyone pointing base_url at DeepSeek to use ChatDeepSeek. That was
        # exactly our configuration, and the effect was that the reasoning the
        # server produced -- visible in the usage counters as reasoning_tokens --
        # never reached our code. Measured after switching: additional_kwargs
        # contains `reasoning_content` with ~350 characters.
        from langchain_deepseek import ChatDeepSeek

        # `thinking` and `reasoning_effort` are DeepSeek extensions rather than
        # OpenAI fields, so they go through extra_body. Verified by capturing the
        # outgoing HTTP body: they arrive at the top level of the JSON payload.
        #
        # Note the docs say thinking mode is on by default; measurement disagreed --
        # without this, the response contains no reasoning_content at all.
        extra_body: dict[str, Any] = {}
        if self.cfg.llm.thinking:
            extra_body["thinking"] = {"type": "enabled"}
            if self.cfg.llm.reasoning_effort:
                extra_body["reasoning_effort"] = self.cfg.llm.reasoning_effort
        else:
            extra_body["thinking"] = {"type": "disabled"}

        return ChatDeepSeek(
            model=self.cfg.llm.model,
            api_key=self.cfg.llm.api_key,
            # ChatDeepSeek names this `api_base`, not `base_url`.
            api_base=self.cfg.llm.base_url,
            temperature=self.cfg.llm.temperature,
            timeout=self.cfg.llm.timeout_s,
            max_tokens=self.cfg.llm.max_tokens,
            extra_body=extra_body,
        )

    # -- workspace ---------------------------------------------------------

    @property
    def workspace_id(self) -> Optional[str]:
        """The workspace this agent is currently acting for, or None."""
        return self._workspace_id

    def use_workspace(self, workspace) -> None:
        """Bind the agent to a workspace for the turn that is about to run.

        Called by `chat()` with whatever the request's identity resolved to. An
        anonymous caller passes a non-persistent workspace, and their memory is
        replaced on the next call rather than accumulated.
        """
        self._workspace = workspace
        self._workspace_id = getattr(workspace, "owner", None) if workspace else None

    # -- per-turn context ---------------------------------------------------

    def _turn_context(self) -> str:
        """The block of live state handed to the model at the top of every call.

        Two things, both of which the agent needs to see on every model call rather
        than once at the start:

          * the heading, in degrees. The user asked for it explicitly, and it is
            what turns "the door is on your left" into a direction it can act on.
            It is re-read per turn, not per call -- the HTTP round trip is not free
            and the heading does not change while the model is thinking.
          * the notes. Small and capped by construction, so this is cheap.

        Returns "" when there is nothing to say, so the caller can skip the work.
        """
        parts: list[str] = []
        pose = self._turn_pose or {}
        yaw = pose.get("yaw_deg")
        if isinstance(yaw, (int, float)):
            # Compass framing: the number alone is meaningless to a reader, the
            # quadrant makes it legible at a glance.
            parts.append(
                f"## 当前朝向\n"
                f"yaw_deg = {yaw:.1f}°（0° 朝 +x 方向，正数逆时针，360° 一圈）\n"
                f"位置 x={pose.get('x', 0):.2f}, y={pose.get('y', 0):.2f}")
        try:
            parts.extend(self._render_turn_state())
        except Exception as exc:  # noqa: BLE001
            log.warning("could not render the live state block: %s", exc)
        note = getattr(self, "_turn_note", None)
        if note:
            parts.append("## 本轮附加说明\n" + str(note))
        try:
            notes = self.notes.list(self._note_ident(), self._session_id,
                                    self._workspace)
            block = format_for_context(notes)
            if block:
                parts.append(block)
        except Exception as exc:  # noqa: BLE001
            log.warning("could not load notes for context: %s", exc)
        return "\n\n".join(parts)

    def _note_ident(self):
        """The identity notes are scoped to.

        Reconstructed from the bound workspace, because `chat()` only receives the
        workspace object. Anonymous workspaces have owner None, which makes the
        note key session-scoped.
        """
        class _Ident:
            def __init__(self, ws):
                self.workspace_id = getattr(ws, "owner", None) if ws else None
        return _Ident(self._workspace)

    def _render_turn_state(self) -> list[str]:
        """Live state blocks: headings, 8-direction distances, lidar, wall angle.

        Kept compact on purpose (one line per source where possible): this text goes
        into EVERY model call, so it competes with the prompt for tokens. A source
        that failed says so explicitly -- the model must not read silence as "clear".
        """
        st = self._turn_state or {}
        out: list[str] = []

        sur = st.get("surroundings") or {}
        if sur.get("sectors_m"):
            order = ("front", "front_left", "left", "back_left", "back",
                     "back_right", "right", "front_right")
            vals = []
            for k in order:
                v = sur["sectors_m"].get(k)
                vals.append(f"{k} {v:.2f}" if isinstance(v, (int, float))
                            else f"{k} ?")
            free = sur.get("free_step_dirs")
            can_turn = sur.get("can_turn")
            out.append(
                "## 八方向距离（机体坐标系，front=+x，单位米）\n"
                + " | ".join(vals)
                + f"\n最近 {sur.get('closest_m')} m（{sur.get('closest_dir')}）；"
                + f"最空 {sur.get('openest_dir')} {sur.get('openest_m')} m；"
                + f"可迈步方向：{', '.join(free) if free else '无数据'}；"
                + f"可原地转身：{'是' if can_turn else ('否' if can_turn is False else '未知')}；"
                + f"被困：{'是' if sur.get('stuck') else '否'}")
        elif sur.get("error"):
            out.append(f"## 八方向距离\n不可用：{sur['error']}")

        lid = st.get("lidar") or {}
        if lid.get("objects") is not None:
            objs = []
            for o in (lid.get("objects") or [])[:8]:
                c = o.get("center") or [0, 0]
                sz = o.get("size_wh") or [0, 0]
                d = o.get("distance_m")
                d_txt = f" {d:.1f}m" if isinstance(d, (int, float)) else ""
                objs.append(f"{o.get('kind')} ({c[0]:+.2f},{c[1]:+.2f}) "
                            f"{sz[0]:.2f}×{sz[1]:.2f}{d_txt}")
            out.append(
                f"## 雷达探测（本帧，{lid.get('count', len(objs))} 个物体，"
                f"墙线 {lid.get('walls')} 条）\n"
                + ("；".join(objs) if objs else "本帧没有识别到物体")
                + "\n（只覆盖雷达看过的地方；看不到 ≠ 没有）")
        elif lid.get("error"):
            out.append(f"## 雷达探测\n不可用：{lid['error']}")

        ang = st.get("wall_angle") or {}
        if ang.get("available") is False:
            out.append(f"## 墙面夹角（视觉）\n不可用（reason={ang.get('reason')}）："
                       f"不要据此转向。")
        elif isinstance(ang.get("psi_deg"), (int, float)):
            out.append(
                f"## 墙面夹角（视觉）\nψ={ang['psi_deg']:+.1f}°，"
                f"标准差 {ang.get('sigma_deg')}°，置信度 {ang.get('confidence')}；"
                f"朝向：{ang.get('facing') or '未定'}；"
                f"可用于转向：{'是' if ang.get('usable_for_turning') else '否'}")
        elif ang.get("error"):
            out.append(f"## 墙面夹角（视觉）\n不可用：{ang['error']}")
        return out

    async def _refresh_turn_state(self) -> None:
        """Read the live state once per turn: pose, surroundings, lidar, wall angle.

        Each source is independent: one failing endpoint must not blank the others,
        and the failure is passed to the model as text rather than hidden.
        """
        self._turn_state = {}
        try:
            await self._refresh_pose()
        except Exception as exc:  # noqa: BLE001
            log.warning("pose refresh failed: %s", exc)

        res = await self.client.surroundings()
        self._turn_state["surroundings"] = (
            dict(res.data or {}) if res.ok else {"error": res.error})

        if lidar_tools is not None:
            try:
                self._turn_state["lidar"] = await asyncio.to_thread(
                    lidar_tools.service().see_objects, 8)
            except Exception as exc:  # noqa: BLE001
                self._turn_state["lidar"] = {"error": f"{type(exc).__name__}: {exc}"}
        else:
            self._turn_state["lidar"] = {"error": "lidar plugin unavailable"}

        if angle_tools is not None:
            try:
                def _wall_dirs_robot_frame(yaw_deg: float) -> list[float]:
                    if lidar_tools is None:
                        return []
                    try:
                        angles = lidar_tools.service().wall_directions()
                    except Exception:  # noqa: BLE001
                        return []
                    return [((float(a) + 90.0) - float(yaw_deg)) % 180.0
                            for a in angles]
                svc = angle_tools.service("http://127.0.0.1:8800",
                                          _wall_dirs_robot_frame)
                self._turn_state["wall_angle"] = await asyncio.to_thread(
                    svc.measure, 1)
            except Exception as exc:  # noqa: BLE001
                self._turn_state["wall_angle"] = {
                    "error": f"{type(exc).__name__}: {exc}"}
        else:
            self._turn_state["wall_angle"] = {
                "error": "visual_angle plugin unavailable"}

    async def _refresh_pose(self) -> None:
        """Read the current pose once per turn. Never raises."""
        try:
            res = await self.client.status()
            if not res.ok:
                return
            telem = (res.data or {}).get("telemetry") or {}
            rpy = telem.get("rpy") or []
            pos = telem.get("position") or []
            import math as _m
            yaw = (_m.degrees(rpy[2]) % 360.0) if len(rpy) >= 3 else None
            self._turn_pose = {
                "x": pos[0] if len(pos) >= 1 else 0.0,
                "y": pos[1] if len(pos) >= 2 else 0.0,
                "yaw_deg": yaw if yaw is not None else None,
            }
        except Exception as exc:  # noqa: BLE001
            log.warning("could not read pose for this turn: %s", exc)

    def _persist_transcript(self, session_id: str, user_text: str,
                            steps: list[dict[str, Any]],
                            final_reply: str) -> None:
        """Append this turn to the workspace transcript. Never raises."""
        try:
            reply_texts = [s.get("text") or "" for s in steps
                           if s.get("kind") == "reply"]
            if not reply_texts and final_reply:
                reply_texts = [final_reply]
            self.sessions.append(self._workspace, session_id, user_text, reply_texts)
        except Exception as exc:  # noqa: BLE001
            log.warning("could not persist the session transcript: %s", exc)

    async def _compress_notes(self, new_text: str,
                              new_kind: str) -> tuple[list[tuple[str, str]], str]:
        """Merge the stored notes plus a new one into fewer notes.

        Returns (list of (text, kind), how). `how` describes which path produced the
        result, so the tool's reply does not claim a semantic merge when the
        fallback ran.

        The model is asked for a strict JSON array and nothing else; anything that
        does not parse is rejected rather than guessed at, because a mangled note is
        worse than no note -- it would be repeated back to the user as fact.
        """
        ident = self._note_ident()
        current = self.notes.list(ident, self._session_id, self._workspace)
        if not current:
            return [], "empty"

        lines = [f"- [{n.kind}] {n.text}" for n in current]
        lines.append(f"- [{new_kind}] {new_text}")

        prompt = (
            "你在整理一个机器狗对用户的小记忆库。下面是现有记忆，最后一条是刚加的。\n\n"
            + "\n".join(lines)
            + f"\n\n请把它们压缩成不超过 {max(1, MAX_NOTES - 10)} 条。要求：\n"
            "1. 合并表达同一个意思的条目（例如「说话简短点」和「别啰嗦」是同一条）\n"
            "2. **保留重要内容**：用户的明确偏好、用户特意让记住的事实\n"
            "3. **丢掉不重要的**：一次性的、过时的、含糊到没用的、和别的重复的\n"
            "4. 每条不超过 40 字，用用户的原话风格\n"
            "5. kind 只能是 preference（偏好）或 fact（事实）\n\n"
            "只输出 JSON 数组，不要任何解释，格式：\n"
            '[{"text": "...", "kind": "preference"}]'
        )

        try:
            reply = await self._model.ainvoke(prompt)
            raw = reply.content if isinstance(reply.content, str) else str(reply.content)
            arr = _extract_json_array(raw)
            parsed: list[tuple[str, str]] = []
            for row in arr:
                if isinstance(row, dict):
                    t = str(row.get("text") or "").strip()
                    k = str(row.get("kind") or KIND_PREFERENCE).strip()
                    if t:
                        parsed.append((t[:200], k if k in (KIND_PREFERENCE, KIND_FACT)
                                       else KIND_PREFERENCE))
                elif isinstance(row, str) and row.strip():
                    parsed.append((row.strip()[:200], KIND_PREFERENCE))
            if parsed:
                log.info("compressed %d note(s) -> %d", len(current) + 1, len(parsed))
                return parsed, "model"
            log.warning("compression returned nothing usable")
        except Exception as exc:  # noqa: BLE001
            log.warning("compression failed: %s: %s", type(exc).__name__, exc)

        # ---- fallback: deterministic merge ---------------------------------
        #
        # No semantic judgement, but it never loses a distinct note unless it has to
        # and it keeps the longest phrasing of each duplicate, which is usually the
        # most specific one.
        seen: dict[str, tuple[str, str]] = {}
        for n in current:
            key = n.text.lower().strip()
            seen.setdefault(key, (n.text, n.kind))
        key = new_text.lower().strip()
        if key not in seen:
            seen[key] = (new_text, new_kind)
        merged = list(seen.values())
        if len(merged) > MAX_NOTES:
            merged = merged[:MAX_NOTES]
        return merged, "fallback-dedupe"

    @property
    def memory(self) -> SpatialMemory:
        """The current workspace's spatial memory.

        A property, not an attribute, so the ten existing `self.memory` call sites
        in the tools keep working unchanged and cannot pick up the wrong
        workspace. Read-only on purpose: assigning to it would reintroduce the
        shared-state bug this replaced.
        """
        if not self._workspace_id:
            # Anonymous: usable within the turn, discarded before the next caller.
            return self._ephemeral_memory
        mem = self._memories.get(self._workspace_id)
        if mem is None:
            mem = SpatialMemory()
            self._load_memory(self._workspace_id, mem)
            self._memories[self._workspace_id] = mem
        return mem

    def drop_ephemeral_memory(self) -> None:
        """Forget what an anonymous caller saw.

        Called at the start of a turn when the caller is anonymous, so one
        visitor's sightings never leak into the next one's.
        """
        self._ephemeral_memory = SpatialMemory()

    # -- persistence of spatial memory -------------------------------------
    #
    # Serialisation only; nothing reloads yet because the write path is switched
    # off until the shape is settled. The methods exist so the switch is one line
    # in `_persist_memory` rather than a redesign.

    MEMORY_FILE = "memory/landmarks.json"

    def _load_memory(self, workspace_id: str, mem: SpatialMemory) -> None:
        if self._workspace is None or not getattr(self._workspace, "persistent", False):
            return
        data = self._workspace.read_json(self.MEMORY_FILE)
        if not data:
            return
        try:
            mem.load_dict(data)
            log.info("workspace %s: loaded %d landmark(s) from disk",
                     workspace_id, len(mem.observations))
        except Exception as exc:  # noqa: BLE001
            log.warning("workspace %s: could not load memory: %s", workspace_id, exc)

    def persist_memory(self) -> None:
        """Write the current workspace's memory, if it has one and is persisted.

        Failure is logged, never raised: losing a memory update must not fail the
        turn that produced it.
        """
        if not self._workspace_id or self._workspace is None:
            return
        if not getattr(self._workspace, "persistent", False):
            return
        try:
            self._workspace.write_json(self.MEMORY_FILE,
                                       self.memory.to_dict())
        except Exception as exc:  # noqa: BLE001
            log.warning("workspace %s: could not persist memory: %s",
                        self._workspace_id, exc)

    # -- tools ------------------------------------------------------------

    def _build_tools(self) -> None:
        cfg = self.cfg
        client = self.client
        guard = self.guard

        @tool
        async def get_robot_status() -> str:
            """读取机器狗当前状态：电量、电压、姿态、高度、速度、温度、状态码。

            返回里区分两种温度：`imu_temperature`（IMU 温度，通常 70-80°C）和
            `motor_temperature_max`（电机最高温，通常 30-60°C）。**不要把
            IMU 温度当成电机温度**——它们量级接近但含义完全不同。
            """
            res = await client.status()
            if not res.ok:
                return f"读取失败：{res.error}"
            data = res.data or {}
            link = data.get("link") or {}
            tele = data.get("telemetry") or {}
            unavailable = data.get("unavailable") or {}
            status = data.get("status") or {}
            media = data.get("media_health") or {}

            summary: dict[str, Any] = {
                "link_state": link.get("state"),
                "channel_open": link.get("channel_open"),
                "seconds_since_state": link.get("seconds_since_state"),
                # The field is called error_code but carries a state value; the
                # driver already translated it, so pass the meaning along rather
                # than making the model guess what 1013 means.
                "state_code": status.get("code"),
                "state_meaning": status.get("label"),
                "body_height": tele.get("body_height"),
                "standing": (isinstance(tele.get("body_height"), (int, float))
                             and tele["body_height"] > 0.15),
                "velocity": tele.get("velocity"),
                "rpy": tele.get("rpy"),
                # Named for what it is. It was plain "temperature", and the agent
                # read it as the motor temperature and warned about overheating
                # at 79 C while the motors were at 58 C.
                "imu_temperature": tele.get("temperature"),
                "motor_temperature_max": tele.get("motor_temperature_max"),
                "motor_temperature_each": tele.get("motor_temperature"),
                "mode": tele.get("mode"),
                "gait_type": tele.get("gait_type"),
                "camera": media.get("state"),
                # From rt/lf/lowstate. `battery_percent` rather than `battery` so
                # the unit is unambiguous.
                "battery_percent": tele.get("battery"),
                "power_v": tele.get("power_v"),
                "battery_charge_cycles": tele.get("battery_cycle"),
                "lowstate_age_s": tele.get("lowstate_age_s"),
            }
            if unavailable:
                summary["not_reported_by_this_firmware"] = unavailable
            return json.dumps(summary, ensure_ascii=False, default=str)

        @tool
        async def list_robot_actions() -> str:
            """列出机器狗支持的全部动作、参数、取值范围和是否为危险动作。"""
            if self._actions_cache is None:
                res = await client.actions()
                if not res.ok:
                    return f"读取失败：{res.error}"
                self._actions_cache = res.data.get("actions") or {}
            # Compact form: name -> {desc, params:{name:default}, dangerous}
            compact = {}
            for name, spec in self._actions_cache.items():
                params = {}
                for pname, info in (spec.get("params") or {}).items():
                    params[pname] = info.get("default")
                compact[name] = {
                    "desc": spec.get("description"),
                    "params": params,
                    "dangerous": bool(spec.get("dangerous")),
                }
            return json.dumps(compact, ensure_ascii=False, default=str)

        @tool
        async def get_surroundings() -> str:
            """查询机器狗八个方向的最近障碍距离（机体坐标系，front=+x），并判断是否被困住。

            返回里的关键字段：
              sectors_m    八个方向各自最近的障碍距离（米）；null 表示该方向没有测到
              closest_m    最近的那个方向及距离
              openest_dir  最空的方向（想脱困就往它退或侧移）
              blocked_dirs 距离小于"机身对角线+余量"的方向列表
              stuck        八个方向里有六个以上都太近时为 true —— 此时直行和转身都会被
                           安全层拒绝，必须先按 openest_dir 后退或侧移，别硬试

            动之前查一次，比撞一次再猜可靠。
            """
            res = await client.surroundings()
            if not res.ok:
                return json.dumps({"ok": False, "error": res.error}, ensure_ascii=False)
            return json.dumps(res.data or {}, ensure_ascii=False, default=str)

        @tool
        async def do_robot_action(name: str, params: dict | None = None) -> str:
            """让机器狗执行一个动作。动作名必须来自 list_robot_actions。

            参数用人类单位：距离用米，角度用度，速度用米/秒。
            转向类动作（turn_left / turn_right / turn）的参数名是 **degrees**。

            **返回值里 ok=false 表示动作没有真正完成**（被挡住、空间不足），此时
            stalled=true，并且附有 surroundings（八个方向距离）与 advice。
            不要把 ok=false 说成完成；先看 surroundings 的 openest_dir，朝那个方向后退
            或侧移，再重试，或者换一个更小的步长。
            """
            params = _normalise_params(dict(params or {}))
            await self._ensure_actions()
            spec = (self._actions_cache or {}).get(name)
            if spec is None:
                available = ", ".join(sorted((self._actions_cache or {}).keys()))
                return f"没有这个动作：{name!r}。可用动作：{available}"

            # Irreversible actions require an account. Anonymous callers can drive
            # the robot -- that was the explicit requirement -- but a flip that
            # lands badly is not undoable, and without a login there is nobody to
            # attribute it to. Confirmation still applies afterwards; logging in
            # makes the person answerable, it does not skip the prompt.
            if spec.get("dangerous") and not self._workspace_id:
                log.warning("refused dangerous action %r for an anonymous caller", name)
                return json.dumps({
                    "refused": True,
                    "reason": (f"{name} 属于不可逆的危险动作，需要先登录账号再执行。"
                               f"匿名状态可以正常控制机器狗（走、转、坐、站等），"
                               f"只有翻跟头/跳跃这类动作被限制。"),
                    "requires_login": True,
                }, ensure_ascii=False)

            status_res = await client.status()
            if not status_res.ok:
                return f"无法读取机器狗状态，动作未执行：{status_res.error}"

            verdict = guard.check(name, params or {}, status_res.data, spec,
                                  confirmed=self._confirm_dangerous_this_turn)
            if not verdict.allowed:
                payload = {"refused": True, "reason": verdict.reason}
                if verdict.needs_confirmation:
                    payload["needs_confirmation"] = True
                    payload["hint"] = ("告诉用户这是危险动作，说明风险，并问清楚是否真要执行。"
                                       "不要自己替他决定。用户同意后再调用一次。")
                return json.dumps(payload, ensure_ascii=False)

            res = await client.do_action(name, verdict.params, confirm=True)
            if not res.ok:
                return json.dumps({"ok": False, "error": res.error,
                                   "message": res.data.get("message")},
                                  ensure_ascii=False)
            out = {
                "ok": res.data.get("ok"),
                "action": res.data.get("action"),
                "message": res.data.get("message"),
                "error": res.data.get("error"),
                "measured": res.data.get("measured"),
                "elapsed_s": res.data.get("elapsed"),
                # The driver measures what actually changed. When a move was requested
                # but the robot did not move (blocked), ok is false and stalled is true;
                # passing these through stops the model from reporting "done".
                "stalled": res.data.get("stalled"),
                "surroundings": res.data.get("surroundings"),
                "advice": res.data.get("advice"),
            }
            # `measured.error_code` is the robot's state, not a fault: 100 is
            # normal stand, 1013 means it is adjusting body height, and so on.
            # Renaming it here stops the model from reporting a fault to the user
            # every time the dog does something as alarming as standing up.
            measured = out.get("measured")
            if isinstance(measured, dict) and "error_code" in measured:
                measured["state_code"] = measured.pop("error_code")
            if verdict.adjustments:
                out["adjusted"] = verdict.adjustments
            return json.dumps(out, ensure_ascii=False, default=str)

        @tool
        async def emergency_stop() -> str:
            """立即让机器狗停止移动（StopMove）。任何情况下都可用，不需要确认。"""
            res = await client.stop()
            return json.dumps({"ok": res.ok, "error": res.error},
                              ensure_ascii=False)

        @tool
        async def camera_control(action: str, fps: float = 5.0) -> str:
            """打开或关闭机器狗摄像头。action 取 start 或 stop。"""
            if action == "start":
                res = await client.camera_start(fps)
            elif action == "stop":
                res = await client.camera_stop()
            else:
                return f"action 必须是 start 或 stop，收到 {action!r}"
            return json.dumps({"ok": res.ok, "error": res.error,
                               **{k: v for k, v in (res.data or {}).items()
                                  if k in ("state", "detail", "age_s")}},
                              ensure_ascii=False)

        @tool
        async def look_through_camera() -> str:
            """看一眼机器狗当前看到的画面，用于回答"前面有什么""能不能过去"。"""
            jpeg = await client.frame_jpeg()
            if jpeg is None:
                return ("拿不到画面：摄像头可能没打开，或视频流没在跑。"
                        "先调用 camera_control(action='start')。")
            # The frame itself is delivered to the UI out-of-band; tell the model
            # what it can honestly say about it.
            return json.dumps({
                "ok": True,
                "bytes": len(jpeg),
                "note": "画面已取到并展示给用户。你只能描述'已获取当前画面'，"
                        "不要编造画面里的具体内容——你没有图像输入。",
            }, ensure_ascii=False)

        # ------------------------------------------------------------------
        # vision: local YOLO for speed, the multimodal API for meaning
        # ------------------------------------------------------------------

        async def _need_frame() -> Any:
            """Fetch an RGB frame, turning failures into a readable message."""
            return await client.frame_rgb()

        async def _detect(frame: Any) -> Any:
            """Run the detector off the event loop.

            YOLO inference is synchronous CPU work (~80 ms, but seconds on the
            first call). Running it inline would block every other request the
            backend is serving -- including the status poll the UI makes once a
            second -- so it goes to a worker thread.
            """
            return await asyncio.get_running_loop().run_in_executor(
                None, self.vision.detect_only, frame)

        async def _remote(fn: Any, *args: Any) -> Any:
            """Run a blocking HTTP call to the multimodal API off the loop."""
            return await asyncio.get_running_loop().run_in_executor(None, fn, *args)

        @tool
        async def detect_objects() -> str:
            """用本地 YOLO 快速检测画面里的物体（约 60 毫秒，不联网）。

            返回物体名称、置信度、位置区域和占画面比例。**注意**：该模型只认识
            COCO 的 80 类（人、椅子、桌子、杯子、车等），人形机器人、机械臂、
            纸箱、货架、白板都不在其中，所以"没检测到"不代表前方没有东西。
            需要理解场景或识别未知物体时，请改用 describe_scene。
            """
            if self.vision is None:
                return "视觉模块不可用（模型未加载或未配置）。"
            frame = await _need_frame()
            if frame is None:
                return "拿不到画面：摄像头可能没打开，先调用 camera_control(action='start')。"
            result = await _detect(frame)

            # Each detection gains the geometry in a form that can be acted on: the
            # angle is measured, not guessed, so a turn can be computed from it.
            # Distances are no longer guessed from a lidar sector here: see_objects
            # reports objects with their own measured position and size, which is a
            # different (and better) answer than "nearest return in a 45 degree wedge".
            detections = []
            for d in result.detections:
                row = d.to_dict()
                row["framing"] = d.framing()
                detections.append(row)

            hints: list[str] = []
            # The one case where turning cannot help. Camera height is fixed, so a
            # tall object that overflows the top gets worse, not better, as the
            # robot approaches -- the fix is to sit, which lowers the camera.
            tops = [d for d in result.detections if "top" in d.cut_off()]
            if tops:
                names = "、".join(sorted({d.label for d in tops}))
                hints.append(
                    f"{names} 顶部出框了——说明它比画面高。我的相机固定在 38.5 厘米高，"
                    f"凑近只会更看不到上面。**先走近到 1-1.5 米，然后 sit 坐下降低视角，"
                    f"再检测一次**，这样才拍得全。")
            # Angle reliability, so an edge reading is not reported as if it were a
            # centre reading.
            rough = [d for d in result.detections if d.bearing_error_deg >= 3.0]
            if rough:
                names = "、".join(sorted({d.label for d in rough}))
                hints.append(
                    f"{names} 在画面边缘，角度误差较大（镜头畸变），"
                    f"想要准方位就先转向它、让它到画面中间再测。")
            if result.detections and any(abs(d.bearing_deg) > 3
                                         for d in result.detections):
                nearest = min(result.detections,
                              key=lambda d: abs(d.bearing_deg))
                hints.append(
                    f"方位可以直接换算成转向：bearing_deg 正数=在右边。"
                    f"最接近正前方的「{nearest.label}」偏 {nearest.bearing_deg:.0f}°，"
                    f"想正对它就要转约 {abs(nearest.bearing_deg):.0f}° "
                    f"（{'右' if nearest.bearing_deg > 0 else '左'}转）。")

            return json.dumps({
                "count": len(result.detections),
                "detections": detections,
                "hints": hints,
                "inference_ms": round(result.inference_ms, 1),
                "note": ("只覆盖 COCO 80 类；未识别到物体不等于前方为空。"
                         if not result.detections else ""),
                "error": result.error,
            }, ensure_ascii=False)

        @tool
        async def describe_scene(question: str = "") -> str:
            """用多模态模型（DeepSeek）理解画面：描述场景、识别未知物体、
            读取文字、回答空间问题。比本地 YOLO 慢（约 1 秒）且消耗 token。

            适合：画面里有什么、那是什么东西、左边能不能过、牌子/屏幕上的字。
            不需要语义时用 detect_objects 更快。
            """
            if self.vision is None:
                return "视觉模块不可用（模型未加载或未配置）。"
            if not self.vision.remote.configured:
                return "多模态功能不可用：没有配置 API key。"
            frame = await _need_frame()
            if frame is None:
                return "拿不到画面：摄像头可能没打开，先调用 camera_control(action='start')。"
            report = await _remote(self.vision.look, frame, question or None)
            return json.dumps(report.to_dict(), ensure_ascii=False, default=str)

        @tool
        async def check_path_clear() -> str:
            """判断前方能不能过去：先本地检测，认不出时自动用多模态确认。

            返回 blocked 字段：true=有障碍、false=看起来通畅、null=无法确定。
            **null 不等于安全**，应当谨慎。注意当前是像素占位判断，
            真正的测距要靠激光雷达（尚未接入）。
            """
            if self.vision is None:
                return "视觉模块不可用（模型未加载或未配置）。"
            frame = await _need_frame()
            if frame is None:
                return "拿不到画面：摄像头可能没打开，先调用 camera_control(action='start')。"
            verdict = await _remote(self.vision.path_blocked, frame)
            if verdict.get("blocked") is None:
                verdict["advice"] = "无法确定是否有障碍，建议先小步试探或换方向。"
            return json.dumps(verdict, ensure_ascii=False, default=str)

        @tool
        async def read_text_in_view() -> str:
            """读取画面里可见的文字（标签、屏幕、告示等）。"""
            if self.vision is None:
                return "视觉模块不可用（模型未加载或未配置）。"
            frame = await _need_frame()
            if frame is None:
                return "拿不到画面：摄像头可能没打开，先调用 camera_control(action='start')。"
            answer = await _remote(self.vision.remote.read_text, frame)
            return json.dumps(answer.to_dict(), ensure_ascii=False)

        # ------------------------------------------------------------------
        # lidar: real ranging, the honest answer to "can I go this way"
        # ------------------------------------------------------------------

        @tool
        async def lidar_status() -> str:
            """查看激光雷达是否正常工作（是否在出数据、解码是否成功）。"""
            res = await client.lidar_status()
            if not res.ok:
                return json.dumps({"ok": False, "error": res.error,
                                   "data": res.data}, ensure_ascii=False)
            return json.dumps(res.data or {}, ensure_ascii=False)

        # ------------------------------------------------------------------
        # perception, map and planning come from the lidar plugin
        #
        # These replace the earlier per-direction ranging helpers. The plugin works on
        # objects, not bearings: it fits a box per object with a class, keeps a map
        # across calls, and plans on a passable region derived from the raw cloud.
        # ------------------------------------------------------------------

        async def _lidar(fn, *args, **kwargs) -> str:
            if lidar_tools is None:
                return json.dumps({"ok": False,
                                   "error": "lidar plugin unavailable"}, ensure_ascii=False)
            try:
                out = await asyncio.to_thread(fn, *args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                return json.dumps({"ok": False,
                                   "error": f"{type(exc).__name__}: {exc}"},
                                  ensure_ascii=False)
            return json.dumps(out, ensure_ascii=False, default=str)

        # ---- task 2: visual wall angle ----------------------------------
        def _wall_dirs_robot_frame(yaw_deg: float) -> list[float]:
            """Lidar wall directions (world) -> wall normals in the body frame, mod 180."""
            if lidar_tools is None:
                return []
            try:
                world_angles = lidar_tools.service().wall_directions()
            except Exception:  # noqa: BLE001
                return []
            out = []
            for a in world_angles:
                out.append(((float(a) + 90.0) - float(yaw_deg)) % 180.0)
            return out

        @tool
        async def measure_wall_alignment(frames: int = 3) -> str:
            """用相机估计机器狗与墙面的夹角 ψ（视觉消失点 + 时序融合）。

            返回一段中文说明和 JSON：
              psi_deg            机器狗正前方与墙面法线的夹角，0°=正对墙面，±90°=与墙平行
              sigma_deg          1σ 不确定度（度）
              facing             "wall"=面向墙 / "away"=背对墙 / null=单族线无法定朝向
              usable_for_turning 是否可用于转向判断
              reason             不可用时的原因码

            **只在站立姿态可用**：坐下/趴下会返回"不可用"，此时不要据此转向。
            **视觉角度只用于对齐/纠偏判断，不要直接拿来做开环转向。**
            返回不可用就是不可用，不要自己编一个角度。
            """
            if angle_tools is None:
                return json.dumps({"ok": False,
                                   "error": "visual_angle plugin unavailable"},
                                  ensure_ascii=False)
            try:
                svc = angle_tools.service("http://127.0.0.1:8800",
                                          _wall_dirs_robot_frame)
                out = await asyncio.to_thread(svc.measure, int(frames))
            except Exception as exc:  # noqa: BLE001
                return json.dumps({"ok": False,
                                   "error": f"{type(exc).__name__}: {exc}"},
                                  ensure_ascii=False)
            return out.get("text") or json.dumps(out, ensure_ascii=False)

        @tool
        async def see_objects() -> str:
            """用激光雷达扫描并识别周围物体，返回每个物体的类别、中心位置、长宽、高度和距离。

            这是雷达的物体级输出（拟合包围盒），比"某个方向最近多远"有用得多：
            返回的坐标是世界坐标，可以直接拿去规划或走过去。
            识别不到不等于不存在——只覆盖雷达看过的地方。
            """
            return await _lidar(lidar_tools.service().see_objects if lidar_tools else None)

        @tool
        async def update_object_map() -> str:
            """把当前这一帧扫描并入持久的物体地图，并返回地图现在有多少条目。

            地图是累积的：走一圈再调用几次，就能记住整间屋子的东西。
            """
            return await _lidar(lidar_tools.service().update_map if lidar_tools else None)

        @tool
        async def where_is_object(kind: str) -> str:
            """查询地图里某一类物体在哪。kind 用英文小写类别，例如 table、chair、box、sofa。

            返回世界坐标、尺寸、是否已确认、被看到过几次。
            空列表表示"还没看到过这类东西"，不等于屋里没有。
            """
            if lidar_tools is None:
                return json.dumps({"ok": False, "error": "lidar plugin unavailable"},
                                  ensure_ascii=False)
            return await _lidar(lidar_tools.service().where_is, kind)

        @tool
        async def what_is_at_point(x: float, y: float) -> str:
            """查询世界坐标 (x, y) 处是自由、占据还是未知。"""
            if lidar_tools is None:
                return json.dumps({"ok": False, "error": "lidar plugin unavailable"},
                                  ensure_ascii=False)
            return await _lidar(lidar_tools.service().what_is_at, x, y)

        @tool
        async def plan_path_to(x: float = 0.0, y: float = 0.0,
                               object_kind: str = "") -> str:
            """规划一条从当前位置到 (x, y) 的路径；给了 object_kind 则规划到该类物体旁边。

            可通行区由点云直接推导（障碍按 0.45 m 膨胀，未知区域不可通行），返回
            路径点、长度、失败原因。**只规划，不驱动**——要用移动工具去走，这样原有的
            安全检查仍然生效。
            """
            if lidar_tools is None:
                return json.dumps({"ok": False, "error": "lidar plugin unavailable"},
                                  ensure_ascii=False)
            kind = object_kind.strip() if isinstance(object_kind, str) else ""
            return await _lidar(lidar_tools.service().plan_to, x, y,
                                kind if kind else None)

        # ------------------------------------------------------------------
        # spatial memory + systematic search
        #
        # Added after watching a real session where the robot was asked to find a
        # brown door and looped: it turned, asked the vision model, heard "left",
        # turned again, heard "right", and never converged. Each answer was
        # correct for that frame -- a bearing relative to the camera -- but
        # nothing related one answer to the next, so the door looked like it was
        # moving. Recording each sighting against the odometry pose converts
        # those relative bearings into world bearings that can be accumulated.
        # ------------------------------------------------------------------

        async def _pose() -> dict[str, Any]:
            """Current odometry position and heading, for anchoring sightings."""
            res = await client.status()
            data = res.data or {}
            tel = data.get("telemetry") or {}
            pos = tel.get("position") or [0.0, 0.0, 0.0]
            # The driver's telemetry layer flattens the sport-state IMU into
            # telemetry["rpy"]; the nested telemetry["imu_state"]["rpy"] exists only in
            # the raw robot message and never reaches /status. Reading the nested path
            # returned None and silently degraded to 0.0, so every find_object sighting
            # was anchored to yaw 0 and the merged world bearing was meaningless.
            rpy = tel.get("rpy")
            if not (isinstance(rpy, (list, tuple)) and len(rpy) >= 3):
                rpy = (tel.get("imu_state") or {}).get("rpy")
            yaw_rad = (float(rpy[2])
                       if isinstance(rpy, (list, tuple)) and len(rpy) >= 3 else 0.0)
            return {"x": float(pos[0]), "y": float(pos[1]),
                    "yaw_deg": math.degrees(yaw_rad) % 360.0}

        @tool
        async def remember_note(text: str, kind: str = "preference") -> str:
            """记住关于用户的一件事。**少而精**，不要滥记。

            kind:
              - "preference"：用户的偏好（"说话简短点"、"走慢点"、"别老问"）
              - "fact"：用户明确要求记住的事实（"门口在左边"、"我叫小明"）

            只在两种情况下记：用户明确说"记住……"，或用户同意了你的提议。
            **不要主动记一堆东西**——记太多反而没用，用户也会觉得被打扰。
            记下来之后要复述一遍确认，让用户知道你记的是什么。
            """
            ident = self._note_ident()
            res = self.notes.add(ident, self._session_id, self._workspace,
                                 text, kind=kind)

            if not res.ok and res.full:
                # Full: compress instead of discarding. Nothing is dropped until the
                # merge has actually produced a replacement set.
                compressed, how = await self._compress_notes(text, kind)
                if compressed:
                    total = self.notes.replace_all(ident, self._session_id,
                                                   self._workspace, compressed)
                    return json.dumps({
                        "ok": True,
                        "compressed": True,
                        "how": how,
                        "reason": res.reason,
                        "total": total,
                        "max": MAX_NOTES,
                        "remembered": text,
                        "note": ("记忆满了，我把旧的一起压缩了一遍，"
                                 "重要的都留着。如果哪条你觉得丢了，告诉我。"),
                    }, ensure_ascii=False)
                return json.dumps({
                    "ok": False,
                    "full": True,
                    "reason": res.reason,
                    "note": "记忆满了而且压缩没成功，这次没记上。跟用户说一声，"
                            "让他删掉几条不要的。",
                }, ensure_ascii=False)

            payload: dict[str, Any] = {"ok": res.ok, "reason": res.reason}
            if res.note is not None:
                payload["remembered"] = res.note.text
                payload["id"] = res.note.id
            count = len(self.notes.list(ident, self._session_id, self._workspace))
            payload["total"] = count
            payload["max"] = MAX_NOTES
            return json.dumps(payload, ensure_ascii=False)

        @tool
        async def forget_note(text_or_id: str) -> str:
            """忘掉一条记忆。可以传 id，也可以传一小段文字（模糊匹配）。

            用户说"忘掉那条说话简短的"这种话时，直接把它传进来。
            """
            removed = self.notes.forget(self._note_ident(), self._session_id,
                                        self._workspace, text_or_id)
            return json.dumps({
                "ok": bool(removed),
                "removed": [n.text for n in removed],
                "reason": "" if removed else f"没找到和「{text_or_id}」匹配的记忆",
            }, ensure_ascii=False)

        @tool
        async def list_notes() -> str:
            """列出你记住的关于这个用户的所有事。"""
            notes = self.notes.list(self._note_ident(), self._session_id,
                                    self._workspace)
            return json.dumps({
                "count": len(notes),
                "max": MAX_NOTES,
                "persistent": self._workspace is not None and getattr(
                    self._workspace, "persistent", False),
                "notes": [n.to_dict() for n in notes],
            }, ensure_ascii=False, default=str)

        @tool
        async def find_object(target: str, scan_step_deg: int = 45,
                              max_steps: int = 8) -> str:
            """【找东西用这个】转动身体扫描四周，找到目标并把方位记进空间记忆。

            target：要找的东西，中文描述，例如「棕色大门」「白板」「纸箱」。
            scan_step_deg：每步转多少度（默认 45，一圈 8 步）。
            max_steps：最多转几步（默认 8，正好一圈）。

            每转一步拍一张，请多模态模型给出目标的**角度**（相对画面中心，
            左负右正），连同当时的里程计位姿一起记入空间记忆，最后把多次观测
            合并成一个**世界方位**。

            返回 turn_deg：还要转多少度才能正对目标（正数=左转，负数=右转）。
            found=false 表示转完一圈没找到。

            **不要反复单独调用 describe_scene 来找东西**——那样每次只得到一句
            相对描述，无法累计，会原地打转。找东西就用这个或 recall_object。
            """

            if self.vision is None:
                return json.dumps({"ok": False, "reason": "视觉模块不可用"},
                                  ensure_ascii=False)
            if not self.vision.remote.configured:
                return json.dumps({"ok": False, "reason": "多模态模型未配置"},
                                  ensure_ascii=False)

            step = max(15, min(90, int(scan_step_deg)))
            steps = max(1, min(12, int(max_steps)))
            log.info("scan for %r: up to %d steps of %d deg", target, steps, step)

            seen: list[dict[str, Any]] = []
            hit: Optional[tuple[Any, dict[str, Any]]] = None
            stop_reason = ""

            for i in range(steps):
                if i > 0:
                    turned = await client.turn_left(float(step), 1.0)
                    if not turned.ok:
                        # A refused rotation leaves the robot on the previous
                        # heading. Carrying on would photograph the same view again
                        # and log it as a fresh sighting, which reads as agreement
                        # and inflates confidence in a bearing measured once.
                        detail = (turned.data
                                  if isinstance(turned.data, dict) else {})
                        stop_reason = (turned.error
                                       or detail.get("reason")
                                       or "转向被安全守卫拒绝，扫描中止")
                        break

                frame = await _need_frame()
                if frame is None:
                    return json.dumps({
                        "ok": False,
                        "reason": "拿不到画面，先调用 camera_control(action='start')",
                        "per_step": seen,
                    }, ensure_ascii=False)

                located = await _remote(self.vision.remote.locate, frame, target)
                pose = await _pose()
                seen.append({
                    "step": i,
                    "yaw_deg": round(pose["yaw_deg"], 1),
                    "found": located.found,
                    "bearing_deg": (round(located.bearing_deg, 1)
                                    if located.bearing_deg is not None else None),
                    "confidence": round(located.confidence, 2),
                    "note": located.note or "",
                })

                if located.found:
                    if located.bearing_deg is not None:
                        self.memory.add(located.target, located.bearing_deg, pose,
                                        distance_m=located.distance_m,
                                        confidence=located.confidence,
                                        note=located.note)
                    # Stop here. The robot is now facing the thing it just found, so
                    # the caller's turn is measured from a heading that means
                    # something.
                    hit = (located, pose)
                    break

            # Same pose as the hit, because nothing moves after the break.
            pose_now = await _pose()

            if hit is None:
                if stop_reason:
                    return json.dumps({
                        "ok": False, "found": False, "target": target,
                        "stopped_early": True,
                        "steps_scanned": len(seen),
                        "reason": stop_reason,
                        "per_step": seen,
                    }, ensure_ascii=False)
                return json.dumps({
                    "ok": True, "found": False, "target": target,
                    "steps_scanned": len(seen), "per_step": seen,
                    "reason": (f"转了 {len(seen)} 个角度没找到「{target}」。"
                               f"可以换个更具体的说法（颜色/形状）、走近一点再扫，"
                               f"或者确认它在不在视野内。"),
                }, ensure_ascii=False)

            located, _pose_at_hit = hit

            if located.bearing_deg is None:
                return json.dumps({
                    "ok": True, "found": True, "located": False,
                    "target": located.target,
                    "steps_scanned": len(seen),
                    "per_step": seen,
                    "reason": ("看到了，但没给出方位角，所以算不出要转多少度。"
                               "可以先走近，或者换个角度看一次。"),
                }, ensure_ascii=False)

            est = self.memory.estimate(target)
            if est is None:
                return json.dumps({
                    "ok": True, "found": True, "located": False,
                    "target": located.target,
                    "steps_scanned": len(seen),
                    "per_step": seen,
                    "reason": "看到了，但空间记忆里没有可用的方位。",
                }, ensure_ascii=False)

            turn = self.memory.turn_to(target, pose_now["yaw_deg"]) or {}
            advice_extra = ""
            if est.bearing_spread_deg > 60:
                advice_extra = ("多次观测的角度差得很多，方位不可靠。"
                                "走近一点再扫，或者转向大致方向后再测一次。")
            return json.dumps({
                "ok": True, "found": True, "target": est.label,
                "sightings": est.count,
                "steps_scanned": len(seen),
                "stopped_after_deg": (len(seen) - 1) * step,
                "framing_advice": advice_extra,
                "world_bearing_deg": round(est.world_bearing_deg, 1),
                "bearing_spread_deg": round(est.bearing_spread_deg, 1),
                "distance_m": (round(est.distance_m, 2)
                               if est.distance_m is not None else None),
                "current_yaw_deg": round(pose_now["yaw_deg"], 1),
                "turn_deg": turn.get("turn_deg"),
                "advice": turn.get("advice", ""),
                "per_step": seen,
            }, ensure_ascii=False)

        @tool
        async def recall_object(target: str) -> str:
            """回忆之前看到过的东西在世界里的方位（不重新扫描、不花钱）。

            返回世界方位和还需要转多少度才能正对。没有记录就如实说没记录过。
            """
            pose = await _pose()
            est = self.memory.estimate(target)
            if est is None:
                known = self.memory.labels()
                return json.dumps({
                    "ok": True, "found": False, "target": target,
                    "known_labels": known,
                    "reason": (f"记忆里没有「{target}」的观测记录。"
                               + (f"记录过的有：{known}" if known
                                  else "还没观察过任何东西")),
                }, ensure_ascii=False)
            turn = self.memory.turn_to(target, pose["yaw_deg"]) or {}
            return json.dumps({
                "ok": True, "found": True, **est.to_dict(), **turn,
                "current_yaw_deg": round(pose["yaw_deg"], 1),
            }, ensure_ascii=False)

        @tool
        async def what_have_i_seen() -> str:
            """列出空间记忆里记录过的所有物体及其世界方位。"""
            return json.dumps({
                "ok": True,
                "remembered": self.memory.summary(),
                "total_sightings": len(self.memory.observations),
            }, ensure_ascii=False)

#         @tool
#         async def scan_surroundings(step_deg: int = 45) -> str:
#             """转一圈用激光雷达记录每个方向的净空，给出**空间全貌**。

#             不调用视觉模型，快且不花钱，适合"先看看四周什么情况"。
#             最后指出**最开阔的方向**以及要转多少度。
#             """
#             step = max(15, min(90, int(step_deg)))
#             steps = max(4, min(24, int(round(360 / step))))
#             samples: list[dict[str, Any]] = []
#             for i in range(steps):
#                 if i > 0:
#                     await client.turn_left(float(step), 1.0)
#                 res = await client.lidar_obstacles(0.6, 25.0)
#                 data = res.data or {}
#                 pose = await _pose()
#                 if not res.ok or data.get("available") is False:
#                     return json.dumps({
#                         "ok": False,
#                         "reason": data.get("reason") or res.error or "雷达不可用",
#                     }, ensure_ascii=False)
#                 samples.append({
#                     "yaw_deg": round(pose["yaw_deg"], 1),
#                     "front_m": (data.get("path") or {}).get("clearance_m"),
#                     "sectors": data.get("sector_distances_m"),
#                 })

#             fronts = [(s["yaw_deg"], s["front_m"]) for s in samples
#                       if s["front_m"] is not None]
#             pose = await _pose()
#             out: dict[str, Any] = {"ok": True, "samples": samples,
#                                    "steps": steps, "step_deg": step}
#             if fronts:
#                 best = max(fronts, key=lambda t: t[1])
#                 out["most_open_yaw_deg"] = best[0]
#                 out["most_open_clearance_m"] = best[1]
#                 out["turn_to_open_deg"] = round(
#                     (best[0] - pose["yaw_deg"] + 180) % 360 - 180, 1)
#                 out["note"] = ("most_open_* 是转圈时朝向最开阔的一步；"
#                                "turn_to_open_deg 是相对当前朝向还要转多少（正数左转）")
#             else:
#                 out["note"] = "每一步都没测到前方距离，雷达可能没有回波"
#             return json.dumps(out, ensure_ascii=False)

        @tool
        async def walk_toward(target: str, stop_at_m: float = 0.5,
                              max_steps: int = 4) -> str:
            """朝记忆里的目标走过去，边走边用雷达确认，接近到指定距离停下。

            target：要走向的目标（必须先用 find_object 找到过）。
            stop_at_m：离目标多近就停（默认 0.5 米）。
            max_steps：最多走几段（默认 4，每段不超过 2 米）。

            它是**闭环**的：每段都重新对准、重新测雷达、报告实际走了多远和
            朝向偏了多少，再据此修正下一段——而不是发一个长指令就不管了。
            """
            est = self.memory.estimate(target)
            if est is None:
                return json.dumps({
                    "ok": False,
                    "reason": f"记忆里没有「{target}」的位置，先用 find_object 找它",
                }, ensure_ascii=False)

            stop = max(0.2, min(3.0, float(stop_at_m)))
            legs: list[dict[str, Any]] = []
            for leg in range(max(1, min(6, int(max_steps)))):
                pose = await _pose()
                turn = self.memory.turn_to(target, pose["yaw_deg"]) or {}
                delta = turn.get("turn_deg") or 0.0
                if abs(delta) > 12:
                    await (client.turn_left(abs(delta), 1.0) if delta > 0
                           else client.turn_right(abs(delta), 1.0))

                res = await client.lidar_obstacles(stop, 20.0)
                data = res.data or {}
                if not res.ok or data.get("available") is False:
                    return json.dumps({
                        "ok": False, "legs": legs,
                        "reason": data.get("reason") or res.error or "雷达不可用",
                    }, ensure_ascii=False)
                path = data.get("path") or {}
                front = path.get("clearance_m")

                if front is None:
                    legs.append({"leg": leg, "front_m": None,
                                 "stopped": "雷达前方无回波，无法判断，停下"})
                    break
                if front <= stop + 0.1 or path.get("blocked"):
                    legs.append({
                        "leg": leg, "front_m": round(front, 2),
                        "stopped": f"已接近到 {front:.2f} m（目标 {stop} m）"})
                    break

                dist = min(2.0, max(0.2, front - stop))
                before = pose
                action = await client.do_action(
                    "walk_forward", {"distance": round(dist, 2), "speed": 0.25})
                after = await _pose()
                moved = math.dist((before["x"], before["y"]),
                                  (after["x"], after["y"]))
                legs.append({
                    "leg": leg,
                    "requested_m": round(dist, 2),
                    "actual_m": round(moved, 2),
                    "yaw_drift_deg": round(
                        (after["yaw_deg"] - before["yaw_deg"] + 180) % 360 - 180, 1),
                    "front_before_m": round(front, 2),
                    "ok": action.ok,
                })

            final = await client.lidar_obstacles(stop, 20.0)
            fdata = final.data or {}
            return json.dumps({
                "ok": True,
                "target": est.label,
                "legs": legs,
                "final_front_m": (fdata.get("path") or {}).get("clearance_m"),
                "note": ("legs 里 actual_m 与 requested_m 的差距反映打滑/侧移，"
                         "yaw_drift_deg 是那段里朝向偏了多少"),
            }, ensure_ascii=False)

        self._tool_map = {
            "get_robot_status": get_robot_status,
            "list_robot_actions": list_robot_actions,
            "get_surroundings": get_surroundings,
            "do_robot_action": do_robot_action,
            "emergency_stop": emergency_stop,
            "camera_control": camera_control,
            "look_through_camera": look_through_camera,
            "detect_objects": detect_objects,
            "describe_scene": describe_scene,
            "check_path_clear": check_path_clear,
            "read_text_in_view": read_text_in_view,
            "lidar_status": lidar_status,
            "measure_wall_alignment": measure_wall_alignment,
            "see_objects": see_objects,
            "update_object_map": update_object_map,
            "where_is_object": where_is_object,
            "what_is_at_point": what_is_at_point,
            "plan_path_to": plan_path_to,
            "remember_note": remember_note,
            "forget_note": forget_note,
            "list_notes": list_notes,
            "find_object": find_object,
            "recall_object": recall_object,
            "what_have_i_seen": what_have_i_seen,
            # "scan_surroundings": scan_surroundings,  # 暂时停用
            "walk_toward": walk_toward,
        }

    async def _ensure_actions(self) -> None:
        if self._actions_cache is not None:
            return
        res = await self.client.actions()
        if res.ok:
            self._actions_cache = res.data.get("actions") or {}
        else:
            self._actions_cache = {}

    # -- graph ------------------------------------------------------------

    def _build_graph(self) -> None:
        tools = list(self._tool_map.values())
        model = self._build_model()
        self._bound_model = model.bind_tools(tools)
        tool_node = ToolNode(tools)
        cfg = self.cfg

        async def call_model(state: AgentState) -> dict[str, Any]:
            messages = list(state["messages"])
            if not messages or not isinstance(messages[0], SystemMessage):
                messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
            # Live state goes on every call, not just the first: within one turn the
            # heading can change because the agent turned, and a stale bearing is
            # worse than none.
            _ctx = self._turn_context()
            if _ctx:
                _base = messages[0]
                messages[0] = SystemMessage(
                    content=f"{_base.content}\n\n---\n{_ctx}")

            # Repair before sending: a checkpointed history can legitimately be
            # missing tool results (round limit, interrupted turn, a tool that
            # raised), and the provider rejects the whole request in that case.
            messages, filled = _repair_history(messages)
            if filled:
                log.warning("repaired %d unanswered tool call(s): %s",
                            len(filled), filled)

            unpaired = _unpaired_tool_call_ids(messages)
            log.info("model call: %d messages | %s%s",
                     len(messages), _summarise_sequence(messages),
                     f"  STILL UNPAIRED: {unpaired}" if unpaired else "")

            try:
                response = await self._bound_model.ainvoke(messages)
            except Exception as exc:  # noqa: BLE001
                # The provider rejects a history where an assistant tool_call has
                # no matching tool result. Dump the sequence so the offending pair
                # is identifiable instead of guessing from a 400.
                log.error("model call failed: %s: %s", type(exc).__name__, exc)
                _dump_sequence(log, messages, reason=type(exc).__name__)
                raise

            response = await _guard_against_empty_truncation(response, messages)
            return {"messages": [response]}

        async def _guard_against_empty_truncation(response: Any,
                                                 messages: list[Any]) -> Any:
            """Catch the one silent failure this provider has.

            With thinking on, `max_tokens` is shared between the reasoning and the
            answer. If reasoning consumes all of it, the API returns HTTP 200,
            `finish_reason="length"`, a full `reasoning_content` -- and EMPTY
            content. Nothing raises. The user gets silence, and the graph records
            that as the model having nothing to say.

            Measured to happen at 1024 and 2048 tokens on geometry and planning
            questions; that is why the default budget is now 8192.

            Recovery: retry once at double the budget. If it is still empty, say so
            out loud -- a visible apology beats a mystery, and this project has
            already been bitten once by a tool reporting success while doing
            nothing.
            """
            if getattr(response, "tool_calls", None):
                return response

            content = response.content
            text = content if isinstance(content, str) else str(content or "")
            meta = getattr(response, "response_metadata", {}) or {}
            truncated = meta.get("finish_reason") == "length"
            if text.strip() or not truncated:
                return response

            reasoning = (getattr(response, "additional_kwargs", {}) or {}
                         ).get("reasoning_content")
            log.warning(
                "model reply was EMPTY with finish_reason=length -- the reasoning "
                "consumed the whole %d-token budget%s; retrying with %d",
                cfg.llm.max_tokens,
                f" (reasoning was {len(reasoning)} chars)" if reasoning else "",
                cfg.llm.max_tokens * 2)

            try:
                from dataclasses import replace as _replace

                bigger = _replace(model, max_tokens=cfg.llm.max_tokens * 2)
                retry = await bigger.bind_tools(tools).ainvoke(messages)
                retry_text = (retry.content if isinstance(retry.content, str)
                              else str(retry.content or ""))
                if retry_text.strip() or getattr(retry, "tool_calls", None):
                    log.info("retry at %d tokens produced a usable reply",
                             cfg.llm.max_tokens * 2)
                    return retry
            except Exception as exc:  # noqa: BLE001
                log.error("truncation retry failed: %s: %s", type(exc).__name__, exc)

            from langchain_core.messages import AIMessage

            log.error("no usable reply even after doubling the budget; returning a "
                      "visible message rather than silence")
            return AIMessage(
                content="（这次我没能给出回答——模型把 token 预算全用在思考上了，"
                        "没留下正文。可以再说一次，或者把问题问得更具体些。）")

        def should_continue(state: AgentState) -> str:
            last = state["messages"][-1]
            if not (isinstance(last, AIMessage) and getattr(last, "tool_calls", None)):
                return END

            # Budget is PER TURN, derived from the messages after the latest
            # human message.
            #
            # The first version counted tool messages across the whole
            # conversation. That budget never reset, so once a session had
            # accumulated enough calls every later turn was judged over-limit and
            # the model could not use a single tool -- the conversation stayed
            # alive but went mute.
            rounds = _tool_rounds_this_turn(state["messages"])
            if rounds >= cfg.max_tool_rounds:
                log.warning(
                    "tool round limit for this turn reached (%d/%d) -- stopping; "
                    "the unanswered call will be repaired before the next model "
                    "call so the message pairing stays valid",
                    rounds, cfg.max_tool_rounds)
                return END
            return "tools"

        graph = StateGraph(AgentState)
        graph.add_node("model", call_model)
        # ToolNode is added directly, not wrapped: wrapping it in a plain async
        # function and calling `tool_node.ainvoke(state)` fails with "Missing
        # required config key", because LangGraph injects the run config through
        # the node signature and a manual ainvoke has no config to pass.
        graph.add_node("tools", tool_node)
        graph.set_entry_point("model")
        graph.add_conditional_edges("model", should_continue,
                                    {"tools": "tools", END: END})
        graph.add_edge("tools", "model")
        self._graph = graph.compile(checkpointer=MemorySaver())
        log.info("graph compiled: %d tools, max %d tool rounds per turn",
                 len(tools), cfg.max_tool_rounds)

    # -- public API -------------------------------------------------------

    async def chat(self, message: str, session_id: str = "default",
                   on_event: Optional[Any] = None,
                   confirm_dangerous: bool = False,
                   workspace: Optional[Any] = None,
                   store_text: Optional[str] = None,
                   extra_note: Optional[str] = None) -> dict[str, Any]:
        """Run one turn. Returns the reply plus a trace of what happened.

        `on_event` (sync callable) is invoked for each tool call and result so a
        UI can stream progress instead of waiting for the whole turn.

        `workspace` is the storage the caller's identity resolved to. Binding it
        here rather than in the HTTP handler means every entry point -- the
        streaming one, the plain one, and anything added later -- gets the right
        per-user memory without having to remember to do it.

        `extra_note` is shown to the model for this turn only (rendered into the
        per-call system block). Steer uses it so its "you were interrupted"
        instruction never enters the message history.

        `store_text` is what the transcript records as the user's message; the
        model still sees `message`. Steer uses this to keep its "you were
        interrupted" preamble out of the history the user reads back.

        `confirm_dangerous` authorises dangerous actions **for this turn only**.
        The UI sets it after the user answers a confirmation prompt. It is reset
        in `finally`, so consent cannot silently carry over to a later turn.
        """
        if self._graph is None:
            raise RuntimeError("agent not started")

        self._session_id = session_id
        if workspace is not None:
            self.use_workspace(workspace)
        # Read the heading (and the live surroundings/lidar/visual angle) before the
        # graph runs, so the first model call already sees them.
        await self._refresh_turn_state()
        # Anonymous callers do not accumulate: their sightings are dropped before
        # the turn so the previous visitor's map cannot leak into this answer.
        if not self._workspace_id:
            self.drop_ephemeral_memory()

        # Namespace the thread by workspace. The front end sends session_id
        # "web" for everyone; without this prefix two logged-in users would share
        # one conversation history and silently overwrite each other.
        thread = session_id
        if self._workspace_id:
            thread = f"{self._workspace_id}:{session_id}"
        config = {"configurable": {"thread_id": thread}}

        # Replay the transcript when this thread is cold -- which is exactly the
        # after-a-restart case. Only then: seeding a thread the checkpointer already
        # knows would duplicate every message.
        prior: list[Any] = []
        try:
            existing = self._graph.get_state(config)
            has_messages = bool(existing and existing.values
                                and existing.values.get("messages"))
        except Exception:  # noqa: BLE001
            has_messages = False
        if not has_messages and self._workspace is not None:
            try:
                stored = self.sessions.load(self._workspace, session_id)
                for m in stored:
                    role = m.get("role")
                    text = m.get("text") or ""
                    if not text.strip():
                        continue
                    if role == "user":
                        prior.append(HumanMessage(content=text))
                    elif role == "assistant":
                        prior.append(AIMessage(content=text))
                if prior:
                    log.info("replayed %d stored message(s) for thread %r",
                             len(prior), thread)
            except Exception as exc:  # noqa: BLE001
                log.warning("could not load stored session: %s", exc)

        inputs: dict[str, Any] = {"messages": [*prior, HumanMessage(content=message)]}

        steps: list[dict[str, Any]] = []
        # The last reply, kept separately for the brief view. `steps` holds ALL of
        # them, in order -- see below.
        final_reply = ""
        turn_started = time.monotonic()
        self._confirm_dangerous_this_turn = bool(confirm_dangerous)
        self._turn_note = extra_note

        def emit(event: dict[str, Any]) -> None:
            """Record one event on the timeline and forward it live.

            Every event carries the time since the turn began. The SSE layer used
            to stamp this at send time, which worked while streaming and left the
            field absent in anything later read back from history -- so a reloaded
            conversation had no timings. Computing it here makes the stored copy
            and the streamed copy identical.
            """
            event.setdefault("t", round(time.monotonic() - turn_started, 2))
            steps.append(event)
            if on_event:
                on_event(event)

        try:
            async for chunk in self._graph.astream(inputs, config=config,
                                                   stream_mode="updates"):
                for node, payload in chunk.items():
                    msgs = (payload or {}).get("messages") or []
                    for m in msgs:
                        if isinstance(m, AIMessage):
                            # The model's reasoning, when thinking mode is on. It is
                            # ~1400 characters on a normal turn -- the largest thing
                            # the model produces -- and nothing read it before, so
                            # the UI showed only the final sentence while the actual
                            # thinking was discarded.
                            reasoning = (getattr(m, "additional_kwargs", {}) or {}
                                         ).get("reasoning_content")
                            if isinstance(reasoning, str) and reasoning.strip():
                                emit({"kind": "reasoning",
                                      "text": reasoning,
                                      "chars": len(reasoning)})

                            # Content BEFORE tool calls: one AIMessage carries both,
                            # and the text is the model saying what it is about to
                            # do. Emitting the calls first reversed the story.
                            content = (m.content if isinstance(m.content, str)
                                       else str(m.content or ""))
                            if content.strip():
                                final_reply = content
                                emit({"kind": "reply", "text": content})

                            for call in (getattr(m, "tool_calls", None) or []):
                                emit({"kind": "tool_call",
                                      "tool": call.get("name"),
                                      "args": call.get("args")})
                        elif isinstance(m, ToolMessage):
                            # Truncated for the model, full for the UI. `result`
                            # is what the browser renders; `result_full` is kept
                            # whole and `result_truncated` says whether the two
                            # differ.
                            raw = (m.content if isinstance(m.content, str)
                                   else str(m.content))
                            emit({"kind": "tool_result",
                                  "tool": getattr(m, "name", "?"),
                                  "result": raw})
        except asyncio.CancelledError:
            # A steer (or an emergency stop) cancelled this turn. What the user said,
            # and anything the robot had already answered, still belong in the
            # transcript: dropping them made a reloaded conversation skip the very
            # question that was interrupted.
            self._persist_transcript(
                session_id,
                store_text if store_text is not None else message,
                steps, final_reply)
            raise
        finally:
            self._confirm_dangerous_this_turn = False
            self._turn_note = None

        # Written after the turn, so a crash mid-turn cannot leave a half-updated
        # memory. Never raises -- see persist_memory.
        self.persist_memory()

        # Transcript, in the workspace. All replies, in order, so a reloaded
        # conversation shows what was actually said rather than only the last line.
        self._persist_transcript(
            session_id,
            store_text if store_text is not None else message,
            steps, final_reply)

        return {"reply": final_reply, "steps": steps, "session_id": session_id,
                "confirmed": bool(confirm_dangerous),
                "workspace": self._workspace_id,
                # All replies joined, for the brief view, which the user asked to
                # show every reply rather than only the last one.
                "all_replies": "\n\n".join(
                    s["text"] for s in steps if s.get("kind") == "reply")}

    def history(self, session_id: str = "default") -> list[dict[str, Any]]:
        """The stored conversation for a session, for the chat panel.

        The workspace transcript is preferred over the checkpointer, because the
        transcript survives a restart and the checkpointer does not. The
        checkpointer is still read when there is no transcript -- anonymous
        sessions have none.
        """
        # The transcript is keyed by the raw session id: the file already lives in
        # this user's workspace, so it needs no namespace. Only the in-memory
        # checkpointer below needs the workspace-prefixed thread name.
        stored = self.sessions.load(self._workspace, session_id)
        if stored:
            return [{"role": m.get("role"), "content": m.get("text") or ""}
                    for m in stored]
        thread = session_id
        if self._workspace_id:
            thread = f"{self._workspace_id}:{session_id}"
        session_id = thread

        if self._graph is None:
            return []
        try:
            state = self._graph.get_state(
                {"configurable": {"thread_id": session_id}})
        except Exception:  # noqa: BLE001
            return []
        out = []
        for m in (state.values.get("messages") if state and state.values else []) or []:
            kind = type(m).__name__
            if kind == "SystemMessage":
                continue
            role = {"HumanMessage": "user", "AIMessage": "assistant",
                    "ToolMessage": "tool"}.get(kind, kind)
            content = m.content if isinstance(m.content, str) else str(m.content)
            if role == "assistant" and not content and getattr(m, "tool_calls", None):
                content = "(调用工具: " + ", ".join(
                    c.get("name", "?") for c in m.tool_calls) + ")"
            out.append({"role": role, "content": content})
        return out

    def describe(self) -> dict[str, Any]:
        return {
            **self.cfg.describe(),
            "tools": sorted(self._tool_map.keys()),
            "safety_refusals": self.guard.refusal_count(),
        }
