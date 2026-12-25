"""Central configuration. Every tunable knob lives here so experiments are diffable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class VLMConfig:
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "policy"  # --served-model-name of the local vLLM/SGLang server
    api_key: str = "EMPTY"
    timeout_s: float = 12.0
    coach_timeout_s: float = 40.0
    coach_thinking: bool = False
    coach_think_tokens: int = 1800
    # Merged into every request body (per-tag enable_thinking overrides chat_template_kwargs).
    extra_body: dict = field(
        default_factory=lambda: {"chat_template_kwargs": {"enable_thinking": False}}
    )


@dataclass
class ActorConfig:
    max_tokens: int = 224
    temperature: float = 0.0  # greedy maximizes MTP speculative decoding acceptance
    image_max_side: int = 832
    jpeg_quality: int = 82
    min_interval_s: float = 0.0  # throttle between actor calls (0 = back-to-back)
    max_staleness_s: float = 1.5  # drop programs planned on frames older than this


@dataclass
class CoachConfig:
    enabled: bool = True
    first_delay_s: float = 1.0
    period_s: float = 10.0
    retry_delay_s: float = 1.0  # fast retry when a reply is dropped as stale or fails to parse
    max_tokens: int = 400
    temperature: float = 0.0  # greedy for deterministic MTP speedup
    image_max_side: int = 896
    jpeg_quality: int = 85
    n_keyframes: int = 2
    keyframe_every_s: float = 1.5
    max_history_turns: int = 12
    diff_image_enabled: bool = True
    turn_mode_enabled: bool = True
    turn_settle_s: float = 0.8
    turn_settle_max_s: float = 3.0
    turn_live_eps: float = 2.0  # mean grey diff (0-255) while idle indicating a live game
    turn_timeout_s: float = 18.0  # safety fallback back to live actor if coach takes too long
    micro_ctl_enabled: bool = True
    micro_ctl_period_s: float = 7.0  # coach review cadence while a micro-controller is running
    convo_max_exchanges: int = 5  # keep append-only multimodal turns for high KV/Mamba cache hit before trimming
    convo_trim_tokens: int = 16000


@dataclass
class PerceptionConfig:
    crop_enabled: bool = True
    crop_bg_tol: int = 18
    crop_border_uniform_frac: float = 0.85
    crop_min_area_frac: float = 0.12
    crop_pad_px: int = 4
    crop_detect_every_s: float = 0.5
    grid_enabled: bool = True
    grid_long_side_cells: int = 12
    grid_mode: str = "axis"  # "axis" (0-1000 edge ruler) | "cells" (A1..L9)


@dataclass
class ControlConfig:
    commit_window_s: float = 1.2  # a running program is protected for up to this long
    min_commit_s: float = 0.25  # urgent programs may preempt after this
    trailing_hold_ms: int = 900  # keep final hold active past commit_s so inputs never drop between replies
    max_program_steps: int = 200  # harness limit for `sequence`
    max_program_s: float = 4.0
    fallback_after_s: float = 2.2  # no actor program for this long -> fallback explore
    stall_motion_eps: float = 0.6  # mean abs grey diff (0-255) counted as "motion"
    stall_s: float = 8.0  # static screen for this long -> urgent nudge
    use_sequence: bool = True


@dataclass
class AgentConfig:
    vlm: VLMConfig = field(default_factory=VLMConfig)
    actor: ActorConfig = field(default_factory=ActorConfig)
    coach: CoachConfig = field(default_factory=CoachConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    mock_vlm: bool = False
    trace_path: str | None = None
    seed: int = 0

    @classmethod
    def from_env(cls) -> "AgentConfig":
        cfg = cls()
        cfg.mock_vlm = _env_bool("GAA_MOCK_VLM", cfg.mock_vlm)
        cfg.vlm.base_url = os.environ.get("GAA_VLM_URL", cfg.vlm.base_url)
        cfg.vlm.model = os.environ.get("GAA_VLM_MODEL", cfg.vlm.model)
        cfg.vlm.coach_thinking = _env_bool("GAA_COACH_THINK", cfg.vlm.coach_thinking)
        if "GAA_COACH_THINK_TOKENS" in os.environ:
            cfg.vlm.coach_think_tokens = int(os.environ["GAA_COACH_THINK_TOKENS"])
        if "GAA_VLM_TIMEOUT_S" in os.environ:
            cfg.vlm.timeout_s = float(os.environ["GAA_VLM_TIMEOUT_S"])
        if "GAA_ACTOR_MAX_TOKENS" in os.environ:
            cfg.actor.max_tokens = int(os.environ["GAA_ACTOR_MAX_TOKENS"])
        if "GAA_IMAGE_MAX_SIDE" in os.environ:
            cfg.actor.image_max_side = int(os.environ["GAA_IMAGE_MAX_SIDE"])
        if "GAA_STALENESS_S" in os.environ:
            cfg.actor.max_staleness_s = float(os.environ["GAA_STALENESS_S"])
        cfg.coach.enabled = _env_bool("GAA_COACH", cfg.coach.enabled)
        if "GAA_COACH_PERIOD_S" in os.environ:
            cfg.coach.period_s = float(os.environ["GAA_COACH_PERIOD_S"])
        cfg.perception.crop_enabled = _env_bool("GAA_CROP", cfg.perception.crop_enabled)
        cfg.perception.grid_enabled = _env_bool("GAA_GRID", cfg.perception.grid_enabled)
        if "GAA_COMMIT_S" in os.environ:
            cfg.control.commit_window_s = float(os.environ["GAA_COMMIT_S"])
        cfg.trace_path = os.environ.get("GAA_TRACE") or cfg.trace_path
        return cfg
