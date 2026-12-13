"""
deepseek_vision.py -- ask DeepSeek to look at a frame and answer in Chinese.

Measured facts about the account this was built for, so nobody re-derives them:

  * The models a key can see are `deepseek-flash` and `deepseek-v4-pro`.
    `deepseek-vl2` / `deepseek-vl` do **not** exist and return HTTP 400.
  * **`deepseek-chat` accepts images** and routes to `deepseek-flash`. A test
    image of a lab came back with an accurate Chinese description naming the
    robotic arms and humanoid robots that YOLO could not detect at all.
  * `deepseek-reasoner` accepts the image but returns empty `content` (the text
    lands in `reasoning_content`), so it is not useful as a vision answerer.

Why this exists next to the local YOLO detector: the two answer different
questions.

    YOLO              "is there a chair / person / tv in front of me?"  ~60 ms, free, offline
    DeepSeek vision   "how many robots are there, what does the sign say,
                       is the path on the left clear?"        a few seconds, costs tokens

So detection runs often, description runs when semantics are actually needed.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional

log = logging.getLogger("go2.vision.deepseek")

# Prompts that keep answers short and grounded. A vision model asked an open
# question will happily write three paragraphs; a robot control loop wants one
# sentence it can act on.
PROMPT_DESCRIBE = (
    "你是机器狗的视觉系统。用一句简洁的中文描述这张图里最重要的内容，"
    "重点说明前方有什么物体、大概距离远近。不要客套话。"
)
PROMPT_OBSTACLES = (
    "你是机器狗的避障系统。判断图中前方（画面下半部分中央）是否有可能挡住"
    "去路的物体。回答格式：第一行只写「有」或「没有」，第二行用一句话说明"
    "是什么物体、在哪个方位、看起来多远。不要客套话。"
)
PROMPT_OCR = (
    "读出图中所有可见的文字，按位置从上到下、从左到右列出。"
    "只输出文字本身，不要解释。"
)

# Structured output for search. A free-form answer ("the door is to the left,
# background") cannot be accumulated across glances, which is exactly what made
# the robot loop while looking for a door: every frame reported a fresh
# relative direction and nothing tied them together. A number can be compared
# and averaged.
PROMPT_LOCATE = (
    "你是机器狗的视觉系统，画面就是机器狗正前方的视野。\n"
    "在画面中找出「{target}」。\n"
    "只输出一行 JSON，不要任何其他文字、不要代码块标记：\n"
    '{{"found": true 或 false, '
    '"bearing_deg": 相对画面正中线的水平角度，正中为 0，左侧为负，右侧为正，范围 -90 到 90, '
    '"distance_m": 与镜头的距离估计（米），无法判断则为 null, '
    '"confidence": 0 到 1 之间的置信度, '
    '"note": "一句话说明依据"}}\n'
    "bearing_deg 必须是数字，不要输出「左边」「右侧」这类文字。"
)


@dataclass
class VisionAnswer:
    ok: bool
    text: str = ""
    model: str = ""
    elapsed_s: float = 0.0
    image_bytes: int = 0
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ok": self.ok,
            "answer": self.text,
            "model": self.model,
            "elapsed_s": round(self.elapsed_s, 2),
        }
        if self.error:
            out["error"] = self.error
        return out


class DeepSeekVision:
    """Thin client for the OpenAI-compatible chat endpoint with an image part."""

    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com",
                 model: str = "deepseek-chat", timeout: float = 60.0,
                 max_tokens: int = 300, jpeg_quality: int = 80,
                 max_side: int = 1024) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.jpeg_quality = jpeg_quality
        # Sending a full 1280x720 JPEG costs tokens and latency for detail the
        # model does not need; downscaling is both cheaper and fast enough.
        self.max_side = max_side

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    # -- image prep -------------------------------------------------------

    def encode_frame(self, frame: Any) -> Optional[str]:
        """RGB numpy frame -> base64 JPEG, downscaled to `max_side`."""
        try:
            import cv2

            h, w = frame.shape[0], frame.shape[1]
            scale = min(1.0, self.max_side / max(h, w))
            if scale < 1.0:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)),
                                   interpolation=cv2.INTER_AREA)
            bgr = frame[:, :, ::-1]
            ok, buf = cv2.imencode(".jpg", bgr,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if not ok:
                return None
            return base64.b64encode(buf.tobytes()).decode("ascii")
        except Exception as exc:  # noqa: BLE001
            log.warning("could not encode frame: %s", exc)
            return None

    # -- request ----------------------------------------------------------

    def ask(self, frame: Any, question: Optional[str] = None,
            prompt: str = PROMPT_DESCRIBE) -> VisionAnswer:
        """Send one frame plus a question and return the answer text."""
        if not self.configured:
            return VisionAnswer(ok=False, error="DEEPSEEK_API_KEY 未配置")

        b64 = self.encode_frame(frame)
        if b64 is None:
            return VisionAnswer(ok=False, error="画面编码失败")

        text = question or prompt
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": 0.2,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }],
        }

        t0 = time.monotonic()
        try:
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {self.api_key}"},
                method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            return VisionAnswer(ok=False, elapsed_s=time.monotonic() - t0,
                                image_bytes=len(b64),
                                error=f"HTTP {exc.code}: {detail}")
        except Exception as exc:  # noqa: BLE001
            return VisionAnswer(ok=False, elapsed_s=time.monotonic() - t0,
                                image_bytes=len(b64),
                                error=f"{type(exc).__name__}: {exc}")

        elapsed = time.monotonic() - t0
        try:
            choice = body["choices"][0]["message"]
            content = (choice.get("content") or "").strip()
            # `deepseek-reasoner` puts the text in reasoning_content and leaves
            # content empty; surface that rather than returning a blank answer.
            if not content and choice.get("reasoning_content"):
                content = ("(该模型只返回了推理内容，没有正式回答) "
                           + str(choice["reasoning_content"])[:200])
            model = body.get("model", self.model)
        except Exception as exc:  # noqa: BLE001
            return VisionAnswer(ok=False, elapsed_s=elapsed, image_bytes=len(b64),
                                error=f"响应解析失败: {exc}: {str(body)[:200]}")

        return VisionAnswer(ok=bool(content), text=content, model=model,
                            elapsed_s=elapsed, image_bytes=len(b64),
                            error=None if content else "模型返回了空内容")

    # -- convenience wrappers, used by the agent tools --------------------

    def describe(self, frame: Any) -> VisionAnswer:
        return self.ask(frame, prompt=PROMPT_DESCRIBE)

    def check_obstacles(self, frame: Any) -> VisionAnswer:
        return self.ask(frame, prompt=PROMPT_OBSTACLES)

    def read_text(self, frame: Any) -> VisionAnswer:
        return self.ask(frame, prompt=PROMPT_OCR)

    def locate(self, frame: Any, target: str) -> "LocatedObject":
        """Find one named object and return its bearing as a number."""
        answer = self.ask(frame, prompt=PROMPT_LOCATE.format(target=target))
        return parse_located(answer, target)

    def answer(self, frame: Any, question: str) -> VisionAnswer:
        return self.ask(frame, question=question)


@dataclass
class LocatedObject:
    """A structured answer to "where is X in this frame"."""

    target: str
    found: bool
    bearing_deg: Optional[float] = None      # 0 ahead, negative left, positive right
    distance_m: Optional[float] = None
    confidence: float = 0.0
    note: str = ""
    raw: str = ""
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "target": self.target,
            "found": self.found,
            "confidence": round(self.confidence, 2),
        }
        if self.bearing_deg is not None:
            out["bearing_deg"] = round(self.bearing_deg, 1)
        if self.distance_m is not None:
            out["distance_m"] = round(self.distance_m, 2)
        if self.note:
            out["note"] = self.note
        if self.error:
            out["error"] = self.error
        return out


def _extract_json(text: str) -> Optional[dict[str, Any]]:
    """Pull the first JSON object out of an answer that may be wrapped in prose.

    The prompt asks for bare JSON, but models sometimes add a sentence or a code
    fence. Failing the whole sighting over that would be wasteful, so the first
    balanced {...} is taken instead.
    """
    import re

    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = []
    if fenced:
        candidates.append(fenced.group(1))
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:i + 1])
                    break
        break
    for cand in candidates:
        for attempt in (cand, cand.replace("'", '"')):
            try:
                obj = json.loads(attempt)
                if isinstance(obj, dict):
                    return obj
            except Exception:  # noqa: BLE001
                continue
    return None


def parse_located(answer: VisionAnswer, target: str) -> LocatedObject:
    """Turn a vision answer into a LocatedObject, tolerating model sloppiness."""
    if not answer.ok:
        return LocatedObject(target=target, found=False, raw=answer.text,
                             error=answer.error or "视觉模型调用失败")

    obj = _extract_json(answer.text)
    if obj is None:
        return LocatedObject(target=target, found=False, raw=answer.text,
                             error=f"回答不是 JSON：{answer.text[:120]}")

    def num(key: str) -> Optional[float]:
        v = obj.get(key)
        if v is None or isinstance(v, bool):
            return None
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None

    found = obj.get("found")
    if isinstance(found, str):
        found = found.strip().lower() in ("true", "yes", "1", "是")

    bearing = num("bearing_deg")
    if bearing is not None:
        # The prompt asks for -90..90; clamp rather than trust, and keep the
        # sign convention (negative = left) that the rest of the system uses.
        bearing = max(-90.0, min(90.0, bearing))

    return LocatedObject(
        target=target,
        found=bool(found) if found is not None else bearing is not None,
        bearing_deg=bearing,
        distance_m=num("distance_m"),
        confidence=num("confidence") or 0.0,
        note=str(obj.get("note") or "")[:200],
        raw=answer.text,
    )
