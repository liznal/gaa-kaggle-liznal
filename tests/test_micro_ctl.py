from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from gaa_kaggle_liznal.agent import Agent
from gaa_kaggle_liznal.brain.vlm import VLMReply
from gaa_kaggle_liznal.config import AgentConfig
from gaa_kaggle_liznal.control.micro_ctl import (
    CtlState,
    compile_controller,
    ctl_view,
    describe_palette,
    extract_code,
    trial_controller,
)
from gaa_kaggle_liznal.sim.mock_env import run_mock


def _scene(target_xy=(120, 80)) -> np.ndarray:
    arr = np.full((120, 160, 3), (15, 18, 24), dtype=np.uint8)
    tx, ty = target_xy
    arr[ty - 6 : ty + 6, tx - 6 : tx + 6] = (240, 50, 40)  # bright red enemy
    arr[55:65, 35:45] = (40, 220, 90)  # green player
    return arr


def test_palette_and_ctl_state_primitives():
    v1 = _scene((120, 80))
    v2 = _scene((100, 70))
    pal = describe_palette(v2, v1)
    assert "PALETTE" in pal
    assert "MOVING BLOBS" in pal

    st = CtlState(cur=v2, prev=v1, mem={}, t=1.0, n=0)
    reds = st.find((240, 50, 40), tol=30)
    assert len(reds) == 1
    assert 550 <= reds[0].x <= 700 and 500 <= reds[0].y <= 660
    greens = st.find((40, 220, 90), tol=30)
    assert len(greens) == 1
    assert st.nearest(reds, greens[0]) == reds[0]
    assert st.dist(greens[0], reds[0]) > 200
    assert len(st.moving(tol=25)) >= 1


def test_sandbox_blocks_unsafe_code_and_infinite_loops():
    for bad in (
        "import os\ndef act(state):\n    return []",
        "def act(state):\n    return state.__class__",
        "def act(state):\n    while True:\n        pass",
    ):
        if "while True" in bad:
            ctl, err = trial_controller(bad, [(0.0, _scene())], episode=1, started_at=0.0)
            assert ctl is None and err is not None and "budget" in err.lower() or "exceeded" in (err or "").lower()
        else:
            ctl, err = trial_controller(bad, [(0.0, _scene())], episode=1, started_at=0.0)
            assert ctl is None and err is not None and "compile error" in err


def test_extract_code_and_trial_controller():
    src = """```python
def act(state):
    enemies = state.find((240, 50, 40), tol=40)
    if enemies:
        e = enemies[0]
        return [{"op": "hold", "keys": ["ArrowUp"], "button": "left", "x": e.x, "y": e.y, "ms": 200}]
    return [{"op": "hold", "keys": ["ArrowRight"], "ms": 200}]
```"""
    code = extract_code(src)
    assert code is not None and "def act(state):" in code
    samples = [(0.0, _scene((120, 80))), (0.2, _scene((100, 70)))]
    ctl, err = trial_controller(code, samples, episode=1, started_at=0.0)
    assert err is None and ctl is not None
    norm, serr = ctl.step(_scene((100, 70)), _scene((120, 80)), 0.5)
    assert serr is None and norm is not None and norm["program"][0]["button"] == "left"

    # Regression: dense foreground mask must not trip the <micro_ctl> user line budget inside find_blobs()
    dense = np.full((120, 160, 3), (30, 145, 253), dtype=np.uint8)
    dense[::2, ::2] = (10, 10, 10)
    ctl2, err2 = trial_controller(
        "def act(state):\n    b = state.find((30,145,253), tol=60)\n    return [{'op':'hold','keys':['ArrowLeft'],'ms':150}]",
        [(0.0, dense)], episode=1, started_at=0.0,
    )
    assert err2 is None and ctl2 is not None


def test_micro_controller_and_append_only_coach_e2e(tmp_path: Path):
    seen_coach_msgs: list[list[dict]] = []

    class CtlVLM:
        def __init__(self):
            self.coach_calls = 0

        def chat(self, messages, *, max_tokens, temperature, tag=""):
            if tag == "coach":
                seen_coach_msgs.append(list(messages))
                self.coach_calls += 1
                if self.coach_calls == 1:
                    obj = {
                        "genre": "arcade", "score": "10", "goal": "dodge", "controls": "arrows",
                        "progress": "improving", "mode": "live", "strategy": "Run reflex controller.",
                        "act": [],
                        "code": "def act(state):\n    k = 'ArrowRight' if state.n % 2 == 0 else 'ArrowLeft'\n    return [{'op': 'hold', 'keys': [k], 'ms': 150}]",
                        "avoid": "", "lesson": "",
                    }
                else:
                    obj = {
                        "genre": "arcade", "score": "25", "goal": "dodge", "controls": "arrows",
                        "progress": "improving", "mode": "live", "strategy": "Keep going.",
                        "act": [], "code": "keep", "avoid": "", "lesson": "",
                    }
                return VLMReply(json.dumps(obj), 0.02, True, prompt_tokens=1000, completion_tokens=80)
            return VLMReply(json.dumps({"why": "act", "program": [{"op": "wait", "ms": 150}]}), 0.02, True)

    trace_file = tmp_path / "ctl_trace.jsonl"
    cfg = AgentConfig(mock_vlm=False, trace_path=str(trace_file), seed=2)
    cfg.coach.first_delay_s = 0.05
    cfg.coach.period_s = 0.3
    cfg.coach.micro_ctl_period_s = 0.3
    cfg.coach.keyframe_every_s = 0.05

    agent = Agent(cfg, vlm=CtlVLM())
    try:
        res = run_mock(agent, n_games=1, seconds_per_game=1.2, fps=20, decision_every=4, seed=2)
    finally:
        agent.close()

    assert res["coach"]["ctl_compiled"] >= 1
    assert res["ctl_ticks"] >= 2
    # Verify append-only prefix cache preservation between Coach turn 1 and turn 2
    assert len(seen_coach_msgs) >= 2
    assert seen_coach_msgs[1][: len(seen_coach_msgs[0])] == seen_coach_msgs[0]
