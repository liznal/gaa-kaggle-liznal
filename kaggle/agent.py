"""Submission entry file (`agent.py`) for the Kaggle notebook.

Usage inside the official starter notebook (VERIFY against its serving cell):
  1. Attach this repo (as a Kaggle dataset) and the model weights (Kaggle Models/dataset).
  2. Copy this file as `agent.py` next to the `src/` folder of the repo.
  3. Let the starter notebook's GGAInferenceServer import `Agent` from it.

Env vars:
  GAA_MODEL_PATH   local weights dir (required unless GAA_MOCK_VLM=1)
  GAA_MOCK_VLM=1   no model: random-but-valid programs (pipeline smoke test)
  GAA_LAUNCH_VLLM  set 0 if the server is started elsewhere
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.join(_HERE, "src"), os.path.join(_HERE, "..", "src")):
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)

from gaa_kaggle_liznal.agent import Agent as _DualBrainAgent  # noqa: E402
from gaa_kaggle_liznal.config import AgentConfig  # noqa: E402
from gaa_kaggle_liznal.serving.vllm_server import launch_vllm, wait_ready  # noqa: E402


class Agent(_DualBrainAgent):
    def __init__(self) -> None:
        cfg = AgentConfig.from_env()
        self._server = None
        if not cfg.mock_vlm and os.environ.get("GAA_LAUNCH_VLLM", "1") == "1":
            self._server = launch_vllm(os.environ["GAA_MODEL_PATH"], served_name=cfg.vlm.model)
            wait_ready(cfg.vlm.base_url)
        super().__init__(cfg)
