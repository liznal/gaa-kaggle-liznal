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
        body = {
            "model": self.cfg.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **self.cfg.extra_body,
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.cfg.api_key}"},
        )
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as r:
                data = json.load(r)
            text = data["choices"][0]["message"].get("content") or ""
            return VLMReply(text, time.monotonic() - t0, True)
        except Exception as e:  # noqa: BLE001
            return VLMReply("", time.monotonic() - t0, False, repr(e))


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
