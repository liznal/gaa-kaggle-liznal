"""Launch a local OpenAI-compatible vLLM server inside the (offline) Kaggle notebook.

Actor and coach share one server; prefix caching makes the stable per-game
prompt header nearly free after the first call.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request


def launch_vllm(
    model_path: str,
    *,
    port: int = 8000,
    served_name: str = "policy",
    gpu_memory_utilization: float = 0.88,
    max_model_len: int = 16384,
    max_images: int = 4,
    extra_args: tuple[str, ...] = (),
    log_path: str | None = "vllm.log",
) -> subprocess.Popen:
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--served-model-name", served_name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--enable-prefix-caching",
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--limit-mm-per-prompt", json.dumps({"image": max_images}),
        *extra_args,
    ]
    out = open(log_path, "ab") if log_path else subprocess.DEVNULL
    return subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)


def wait_ready(base_url: str = "http://127.0.0.1:8000/v1", timeout_s: float = 840.0) -> None:
    """Block until /models answers. Default stays inside a ~15 min startup window (VERIFY)."""
    deadline = time.monotonic() + timeout_s
    url = base_url.rstrip("/") + "/models"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    raise TimeoutError(f"VLM server not ready after {timeout_s}s")
