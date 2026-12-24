from __future__ import annotations

import numpy as np

from gaa_kaggle_liznal.config import ControlConfig
from gaa_kaggle_liznal.control import program as P
from gaa_kaggle_liznal.control.commit import CommitWindow
from gaa_kaggle_liznal.control.emitter import ActionEmitter
from gaa_kaggle_liznal.control.fallback import FallbackPolicy, extract_keys, mentions_mouse
from gaa_kaggle_liznal.control.supervisor import Supervisor
from gaa_kaggle_liznal.perception.crop import Box


def test_program_finalized_clips_and_releases_keys():
    steps = [P.key_down("ArrowRight"), P.wait(2000), P.key_down("Space"), P.wait(2000)]
    prog = P.Program(steps).finalized(max_steps=20, max_s=1.0)
    assert prog.duration_s <= 1.001
    assert prog.steps[-1] == P.key_up("ArrowRight")
    assert prog.keys_down_at(10.0) == []


def test_program_keys_down_at():
    prog = P.Program(P.hold(["ArrowRight", "Space"], 500))
    assert prog.keys_down_at(0.1) == ["ArrowRight", "Space"]
    assert prog.keys_down_at(0.6) == []


def test_commit_window_protection_and_preemption_releases_held_keys():
    cw = CommitWindow(commit_window_s=1.5, min_commit_s=0.3, max_staleness_s=1.2)

    p1 = P.Program(P.hold(["ArrowRight", "Space"], 2000), created_at=1.0, frame_ts=1.0)
    cw.offer(p1)
    started = cw.tick(1.0)
    assert started is p1

    # Non-urgent plan during commit window is held in pending slot
    p2 = P.Program(P.hold(["ArrowLeft"], 500), created_at=1.4, frame_ts=1.4)
    cw.offer(p2)
    assert cw.tick(1.5) is None
    assert cw.has_pending

    # Urgent plan preempts after min_commit_s and releases Space (not in p3), keeps ArrowRight
    p3 = P.Program(P.hold(["ArrowRight"], 400), created_at=1.5, frame_ts=1.5, urgent=True)
    cw.offer(p3)
    preempted = cw.tick(1.5)
    assert preempted is not None
    assert preempted.steps[0] == P.key_up("Space")
    assert P.key_up("ArrowRight") not in preempted.steps[:2]
    assert cw.stats["preempted"] == 1
    assert cw.stats["superseded"] == 1


def test_commit_window_drops_stale_plan():
    cw = CommitWindow(commit_window_s=1.5, min_commit_s=0.3, max_staleness_s=1.0)
    cw.offer(P.Program([P.press("Space")], created_at=1.0, frame_ts=1.0))
    assert cw.tick(2.5) is None
    assert cw.stats["stale"] == 1


def test_emitter_sequence_and_degraded_replay():
    em = ActionEmitter(use_sequence=True)
    prog = P.Program([P.press("Space"), P.wait(200), P.click(10, 20)])

    act = em.emit(prog, now=1.0, available={"sequence", "skip", "press_key", "click"}, viewport=(640, 480))
    assert act.tool == "sequence"
    steps = act.params["steps"]
    assert steps[0]["keys"] == ["Space"] and steps[0]["duration_ms"] == 100
    assert any(st.get("buttons") == ["left"] and st.get("x") == 10 and st.get("y") == 20 for st in steps)
    assert steps[-1] == {"keys": [], "buttons": [], "duration_ms": 0}
    assert em.emit(None, now=1.1, available={"sequence", "skip"}).tool == "skip"

    # Without `sequence`, replays primitives step by step
    em.reset()
    a1 = em.emit(prog, now=1.0, available={"press_key", "click", "wait"}, viewport=(640, 480))
    assert a1.tool == "press_key" and a1.params["key"] == "Space"
    w = em.emit(None, now=1.1, available={"press_key", "click", "wait"}, viewport=(640, 480))
    assert w.tool == "wait" and w.params["duration_ms"] >= 1
    a2 = em.emit(None, now=1.4, available={"press_key", "click", "wait"}, viewport=(640, 480))
    assert a2.tool == "click" and a2.params == {"x": 10, "y": 20}


def test_fallback_and_supervisor():
    keys = extract_keys(
        "Use WASD or Arrow keys to move. Press Z to jump. Space to shoot. "
        "When battery runs out, press R to play again; M to mute."
    )
    assert {"w", "a", "s", "d", "ArrowLeft", "Space", "z"}.issubset(set(keys))
    assert "r" not in keys and "m" not in keys
    assert mentions_mouse("Click enemies to fire")

    fb = FallbackPolicy(seed=42)
    fb.reset("Arrow keys move", "Dodge blocks")
    crop = Box(100, 50, 700, 450)
    sp = fb.startup(crop, (1.0, 1.0), episode=1)
    ep = fb.explore(crop, (1.0, 1.0), episode=1)
    assert sp.steps and ep.steps

    sup = Supervisor(ControlConfig(fallback_after_s=1.0, stall_s=2.0, stall_motion_eps=0.5))
    sup.reset(now=0.0)
    frame = np.zeros((40, 64), dtype=np.float32)
    sup.on_frame(frame, now=0.5)
    sup.on_frame(frame, now=3.0)
    assert sup.stalled(now=3.0)
    assert sup.need_fallback(now=3.0)
    sup.on_actor_reply(0.4, ok=True)
    sup.on_actor_reply(0.6, ok=True)
    assert 0.4 < sup.telemetry()["actor_latency_ema"] < 0.6


def test_trailing_hold_and_break_commit():
    p = P.Program(P.hold(["ArrowRight"], 600, button="left", pos=(100, 100))).finalized()
    ext = p.with_trailing_hold(extra_ms=900, max_s=4.0)
    assert abs(ext.commit_duration_s - 0.6) < 1e-6
    assert abs(ext.duration_s - 1.5) < 1e-6

    cw = CommitWindow(commit_window_s=1.2, min_commit_s=0.25, max_staleness_s=2.0)
    cw.offer(ext)
    assert cw.tick(now=0.0) is not None

    # Before commit_duration_s (0.6s), normal plan waits
    nxt = P.Program(P.hold(["ArrowLeft"], 600), frame_ts=0.3, created_at=0.4)
    cw.offer(nxt)
    assert cw.tick(now=0.4) is None
    # At 0.65s (> commit_duration_s=0.6s, < wire duration_s=1.5s), seamlessly preempts trailing hold!
    started = cw.tick(now=0.65)
    assert started is not None and cw.stats["preempted"] == 1

    # break_commit() allows immediate preemption on scene transitions
    cw.break_commit()
    nxt2 = P.Program([P.press("Space")], frame_ts=0.7, created_at=0.75)
    cw.offer(nxt2)
    assert cw.tick(now=0.75) is not None
