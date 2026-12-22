from __future__ import annotations

import json
from types import SimpleNamespace

from gaa_kaggle_liznal import protocol
from gaa_kaggle_liznal.control import program as P


def test_compile_sequence_hold_and_release():
    steps = P.hold(["ArrowRight", "Space"], 600)
    act = protocol.sequence_action(steps, viewport=(640, 480))
    assert act.tool == "sequence"
    seq = act.params["steps"]
    assert seq[0] == {"keys": ["ArrowRight", "Space"], "buttons": [], "duration_ms": 600}
    assert seq[-1] == {"keys": [], "buttons": [], "duration_ms": 0}
    # Must be strictly JSON-serializable
    json.dumps({"tool": act.tool, "params": act.params, "meta": act.meta})


def test_sequence_clamps_coordinates_and_filters_invalid_keys():
    steps = [
        P.key_down("NotARealKeyName"),
        P.key_down("KeyW"),
        P.wait(250),
        P.click(9999, -50, button="right"),
        P.key_up("KeyW"),
    ]
    act = protocol.sequence_action(steps, viewport=(640, 480))
    assert act.tool == "sequence"
    seq = act.params["steps"]
    assert seq[0]["keys"] == ["w"]
    click_step = next(s for s in seq if "x" in s)
    assert click_step["x"] == 639 and click_step["y"] == 0
    assert click_step["buttons"] == ["right"]
    assert seq[-1] == {"keys": [], "buttons": [], "duration_ms": 0}


def test_single_drag_and_scroll_use_official_param_names():
    drag_act = protocol.sequence_action([P.drag(10, 20, 900, 700)], viewport=(640, 480))
    assert drag_act.tool == "drag"
    assert drag_act.params == {"x": 10, "y": 20, "x2": 639, "y2": 479}

    scroll_act = protocol.sequence_action([P.scroll(320, 240, -120)], viewport=(640, 480))
    assert scroll_act.tool == "scroll"
    assert scroll_act.params == {"x": 320, "y": 240, "dy": -120}


def test_new_game_and_restart_detection():
    v1 = protocol.view(SimpleNamespace(image=None, elapsed_s=1.0, info={"description": "A", "controls": "B"}, last_action={"tool": "skip", "ok": True}))
    v2 = protocol.view(SimpleNamespace(image=None, elapsed_s=1.4, info={"description": "A", "controls": "B"}, last_action={"tool": "skip", "ok": True}))
    v3 = protocol.view(SimpleNamespace(image=None, elapsed_s=0.0, info={"description": "A", "controls": "B"}, last_action={}))
    v_reload = protocol.view(
        SimpleNamespace(
            image=None,
            elapsed_s=5.0,
            info={"description": "A", "controls": "B"},
            last_action={"tool": "sequence", "ok": True, "dropped": [{"tool": "sequence", "code": "reload", "reason": "..."}]},
        )
    )
    assert protocol.is_new_game(None, v1)
    assert not protocol.is_new_game(v1, v2)
    assert protocol.is_new_game(v2, v3)
    assert not protocol.is_new_game(v2, v_reload)
    assert v_reload.restarted


def test_simultaneous_key_and_mouse_hold_sequence():
    steps = P.hold(["w", "d"], 600, button="left", pos=(800, 400))
    act = protocol.sequence_action(steps, viewport=(1600, 1000))
    assert act.tool == "sequence"
    seq = act.params["steps"]
    assert seq[0] == {"keys": ["w", "d"], "buttons": ["left"], "x": 800, "y": 400, "duration_ms": 600}
    assert seq[-1] == {"keys": [], "buttons": [], "duration_ms": 0}
