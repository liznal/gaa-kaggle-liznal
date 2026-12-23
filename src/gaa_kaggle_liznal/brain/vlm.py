"""VLM clients: OpenAI-compatible HTTP (vLLM / SGLang) and a mock for offline tests."""

from __future__ import annotations

import json
import random
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from ..config import VLMConfig
from ..perception.image import to_data_url


@dataclass
class VLMReply:
    text: str
    latency_s: float
    ok: bool
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


class VLMClient(Protocol):
    def chat(
        self, messages: list[dict], *, max_tokens: int, temperature: float, tag: str = ""
    ) -> VLMReply: ...


def image_part(img: Image.Image, quality: int = 80) -> dict:
    return {"type": "image_url", "image_url": {"url": to_data_url(img, quality)}}


def text_part(s: str) -> dict:
    return {"type": "text", "text": s}


class OpenAICompatClient:
    """Minimal stdlib client; thread-safe (one request per call)."""

    def __init__(self, cfg: VLMConfig):
        self.cfg = cfg
        self.url = cfg.base_url.rstrip("/") + "/chat/completions"

    def chat(
        self, messages: list[dict], *, max_tokens: int, temperature: float, tag: str = ""
    ) -> VLMReply:
        think = self.cfg.coach_thinking and tag == "coach"
        eff_max_tokens = int(max_tokens) + (int(self.cfg.coach_think_tokens) if think else 0)
        body = {
            **self.cfg.extra_body,
            "model": self.cfg.model,
            "messages": messages,
            "max_tokens": eff_max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": think},
        }
        if temperature <= 0.0:
            body["top_p"] = 1.0
            body["top_k"] = 1
        if tag == "actor":
            body["stop"] = ["\n\n", "\nNote", "\nExplanation"]
        req = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.cfg.api_key}"},
        )
        timeout = self.cfg.coach_timeout_s if tag == "coach" else self.cfg.timeout_s
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.load(r)
            msg = data["choices"][0]["message"]
            # With thinking on, only the final content counts (a reply cut off inside reasoning gives no JSON).
            text = (msg.get("content") or ("" if think else msg.get("reasoning_content")) or "")
            usage = data.get("usage") or {}
            pt_details = usage.get("prompt_tokens_details") or {}
            cached = int(pt_details.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0)
            return VLMReply(
                text=text,
                latency_s=time.monotonic() - t0,
                ok=True,
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
                cached_tokens=cached,
            )
        except Exception as e:  # noqa: BLE001
            return VLMReply("", time.monotonic() - t0, False, repr(e))

    def warmup(self) -> VLMReply:
        """Send one tiny multimodal request so CUDA graphs & vision tower warm up."""
        img = Image.new("RGB", (256, 256), (32, 32, 32))
        msgs = [
            {"role": "system", "content": "Reply with {}."},
            {"role": "user", "content": [image_part(img, 75), text_part("JSON:")]},
        ]
        return self.chat(msgs, max_tokens=16, temperature=0.0, tag="warmup")


class MockVLM:
    """Plausible random replies with configurable latency; never looks at images."""

    KEYS = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]

    def __init__(
        self,
        actor_latency_s: tuple[float, float] = (0.25, 0.5),
        coach_latency_s: tuple[float, float] = (0.8, 1.5),
        seed: int = 0,
    ):
        self.actor_latency_s = actor_latency_s
        self.coach_latency_s = coach_latency_s
        self._rng = random.Random(seed)
        self._lock = threading.Lock()
        self.calls = {"actor": 0, "coach": 0}

    def chat(
        self, messages: list[dict], *, max_tokens: int, temperature: float, tag: str = ""
    ) -> VLMReply:
        with self._lock:
            rng = random.Random(self._rng.random())
            self.calls[tag] = self.calls.get(tag, 0) + 1
        lat = rng.uniform(*(self.coach_latency_s if tag == "coach" else self.actor_latency_s))
        time.sleep(lat)
        if tag == "coach":
            obj = {
                "genre": "arcade", "goal": "reach the green target", "controls": "arrows move",
                "progress": "improving", "strategy": "Steer straight toward the target.",
                "avoid": "idling", "lesson": "Arrow keys usually move the player.",
            }
        else:
            prog = [{"op": "hold", "keys": [rng.choice(self.KEYS)], "ms": rng.randint(200, 900)}]
            if rng.random() < 0.3:
                prog.append({"op": "press", "key": "Space"})
            if rng.random() < 0.2:
                prog.append({"op": "click", "cell": rng.choice(["B2", "F4", "K7"])})
            obj = {"why": "mock", "program": prog}
        return VLMReply("```json\n" + json.dumps(obj) + "\n```", lat, True)
