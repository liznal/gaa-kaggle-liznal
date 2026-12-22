"""Dual-brain generalist gaming agent (Kaggle: Generalist Gaming Agent)."""

from __future__ import annotations


def main() -> None:
    import argparse
    import json
    import logging

    from .agent import Agent
    from .config import AgentConfig
    from .sim.mock_env import run_mock

    ap = argparse.ArgumentParser(description="Run the agent against the synthetic mock game.")
    ap.add_argument("--mock", action="store_true", help="use MockVLM instead of a local server")
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--no-coach", action="store_true")
    ap.add_argument("--trace", default=None, help="JSONL trace output path")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = AgentConfig.from_env()
    cfg.mock_vlm = cfg.mock_vlm or args.mock
    cfg.coach.enabled = cfg.coach.enabled and not args.no_coach
    cfg.trace_path = args.trace or cfg.trace_path
    agent = Agent(cfg)
    try:
        print(json.dumps(run_mock(agent, args.games, args.seconds), indent=2))
    finally:
        agent.close()
