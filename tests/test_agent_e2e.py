from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from gaa_kaggle_liznal.agent import Agent
from gaa_kaggle_liznal.brain.vlm import MockVLM
from gaa_kaggle_liznal.config import AgentConfig
from gaa_kaggle_liznal.sim.mock_env import run_mock


def test_agent_e2e_mock_two_games(tmp_path: Path):
    trace_file = tmp_path / "trace.jsonl"
    cfg = AgentConfig(mock_vlm=True, trace_path=str(trace_file), seed=7)
    cfg.coach.first_delay_s = 0.2
    cfg.coach.period_s = 0.8
    cfg.coach.keyframe_every_s = 0.2
    cfg.control.commit_window_s = 0.6

    vlm = MockVLM(actor_latency_s=(0.05, 0.1), coach_latency_s=(0.05, 0.1), seed=7)
    agent = Agent(cfg, vlm=vlm)
    try:
        res = run_mock(agent, n_games=2, seconds_per_game=1.6, fps=20, decision_every=4, seed=7)
    finally:
        agent.close()

    assert res["episode"] == 2
    assert len(res["games"]) == 2
    assert res["commit"]["started"] >= 2
    assert vlm.calls["actor"] >= 2
    assert vlm.calls["coach"] >= 1
    assert res["step_ms_p99"] < 150.0  # stays well below the 200ms decision interval

    lines = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    events = {rec["ev"] for rec in lines}
    assert {"game_start", "actor_reply", "program"}.issubset(events)


def test_kaggle_submission_entry_loads_with_mock_env(monkeypatch):
    monkeypatch.setenv("GAA_MOCK_VLM", "1")
    monkeypatch.setenv("GAA_COACH", "0")
    entry = Path(__file__).resolve().parents[1] / "kaggle" / "agent.py"
    spec = importlib.util.spec_from_file_location("kaggle_agent_entry", entry)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    agent = mod.Agent()
    try:
        assert agent.episode == 0
    finally:
        agent.close()


def test_turn_mode_e2e(tmp_path: Path):
    from gaa_kaggle_liznal.brain.vlm import VLMReply

    class TurnVLM:
        def __init__(self):
            self.coach_calls = 0
            self.actor_calls = 0

        def chat(self, messages, *, max_tokens, temperature, tag=""):
            if tag == "coach":
                self.coach_calls += 1
                if self.coach_calls == 1:
                    obj = {
                        "genre": "puzzle", "score": "10", "goal": "match tiles",
                        "controls": "click tiles", "progress": "improving",
                        "mode": "turns", "strategy": "Click center tile.",
                        "act": [{"op": "click", "x": 500, "y": 500}], "avoid": "", "lesson": "",
                    }
                else:
                    obj = {
                        "genre": "puzzle", "score": "20", "goal": "match tiles",
                        "controls": "click tiles", "progress": "improving",
                        "mode": "live", "strategy": "Back to live.", "act": [], "avoid": "", "lesson": "",
                    }
                return VLMReply(json.dumps(obj), 0.02, True)
            self.actor_calls += 1
            return VLMReply(json.dumps({"why": "wait", "program": [{"op": "wait", "ms": 200}]}), 0.02, True)

    trace_file = tmp_path / "turn_trace.jsonl"
    cfg = AgentConfig(mock_vlm=False, trace_path=str(trace_file), seed=1)
    cfg.coach.first_delay_s = 0.05
    cfg.coach.period_s = 1.0
    cfg.coach.keyframe_every_s = 0.05
    cfg.coach.turn_settle_s = 0.1
    cfg.coach.turn_settle_max_s = 0.3

    vlm = TurnVLM()
    agent = Agent(cfg, vlm=vlm)
    try:
        run_mock(agent, n_games=1, seconds_per_game=1.2, fps=20, decision_every=4, seed=1)
    finally:
        agent.close()

    evs = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    ev_names = {e["ev"] for e in evs}
    assert "turn_mode_act" in ev_names
    assert any(e["ev"] == "program" and e.get("src") == "coach_turn" for e in evs)
