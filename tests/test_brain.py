from __future__ import annotations

from PIL import Image

from gaa_kaggle_liznal.brain.memory import CrossGameMemory, GameMemory
from gaa_kaggle_liznal.brain.parsing import extract_json, parse_advice, parse_program
from gaa_kaggle_liznal.brain.prompts import build_actor_messages, build_coach_messages
from gaa_kaggle_liznal.perception.crop import Box
from gaa_kaggle_liznal.perception.view import build_model_view
from gaa_kaggle_liznal.protocol import normalize_key


def test_extract_json_handles_think_fences_and_trailing_commas():
    raw = '<think>reasoning {not json}</think>\n```json\n{"why": "go right", "program": [{"op": "press", "key": "right",},],}\n```'
    obj = extract_json(raw)
    assert obj is not None
    assert obj["why"] == "go right"
    assert obj["program"][0]["key"] == "right"


def test_normalize_key_and_parse_program():
    assert normalize_key("left") == "ArrowLeft"
    assert normalize_key(" ") == "Space"
    assert normalize_key("KeyW") == "w"
    assert normalize_key("Digit1") == "1"
    assert normalize_key("f5") == "F5"

    frame = Image.new("RGB", (800, 600))
    mv = build_model_view(frame, Box(0, 0, 800, 600), max_side=400, grid_cells=8)
    obj = {
        "why": "combo",
        "program": [
            {"op": "hold", "keys": ["right", "space"], "ms": 400},
            {"op": "click", "cell": "A1"},
            {"op": "drag", "from": "B2", "to": [500, 500]},
            {"op": "scroll", "dy": -120},
            {"op": "wait", "ms": 150},
        ],
    }
    steps = parse_program(obj, mv)
    tools = [s.tool for s in steps]
    assert tools == [
        "key_down", "key_down", "wait", "key_up", "key_up",
        "click", "drag", "scroll", "wait",
    ]
    assert steps[0].params["key"] == "ArrowRight"
    assert steps[1].params["key"] == "Space"
    assert steps[5].params == {"x": 50, "y": 50, "button": "left"}


def test_memory_and_prompts_prefix_structure():
    cross = CrossGameMemory()
    cross.add("arcade", "Click Play to start.")
    cross.add("arcade", "Click Play to start.")  # deduplicated
    assert cross.render().count("Click Play") == 1

    mem = GameMemory(1, "g1", "Collect coins", "Arrow keys", cross.render())
    adv = parse_advice({"genre": "platformer", "strategy": "Run right and jump.", "lesson": "Jump early"})
    mem.set_advice(adv)
    mem.add_program("hold ArrowRight")
    mem.set_clock(12.0, 588.0)

    img = Image.new("RGB", (320, 240))
    amsgs = build_actor_messages(mem.snapshot(), img, quality=75, latency_hint=0.4)
    assert amsgs[0]["role"] == "system"
    assert "GAME BRIEF:" in amsgs[1]["content"][0]["text"]
    assert "COACH:" in amsgs[1]["content"][1]["text"]

    cmsgs, turn_text = build_coach_messages(mem.snapshot(), [img, img], quality=80, telemetry="{}")
    assert cmsgs[0]["role"] == "system"
    assert "GAME BRIEF:" in cmsgs[1]["content"]
    assert "Recent actions:" in turn_text
    assert sum(1 for p in cmsgs[-1]["content"] if p["type"] == "image_url") == 2


def test_v6_bare_array_right_click_repeat_and_turn_advice():
    from gaa_kaggle_liznal.brain.parsing import has_mouse_step

    arr_obj = extract_json('[{"op": "right_click", "x": 500, "y": 500}, {"op": "press", "key": "ArrowDown", "n": 3, "gap_ms": 200}]')
    assert arr_obj is not None and "program" in arr_obj
    frame = Image.new("RGB", (1000, 1000))
    mv = build_model_view(frame, Box(0, 0, 1000, 1000), max_side=500, grid_cells=None)
    steps = parse_program(arr_obj, mv)
    assert has_mouse_step(steps)
    assert steps[0].tool == "click" and steps[0].params["button"] == "right"
    press_steps = [s for s in steps if s.tool == "press_key"]
    assert len(press_steps) == 3 and all(s.params["key"] == "ArrowDown" for s in press_steps)

    dbl = parse_program({"act": [{"op": "double_click", "x": 250, "y": 250}]}, mv)
    assert sum(1 for s in dbl if s.tool == "click") == 2

    adv = parse_advice({"genre": "puzzle", "score": "$340", "mode": "turns", "strategy": "Click card at (250,250)."})
    assert adv.score == "$340" and adv.mode == "turns"
    assert "Score: $340" in adv.as_prompt()

    mem = GameMemory(1, "p1", "Match cards", "Click cards", "")
    mem.set_clock(15.0, 165.0)
    mem.set_advice(adv)
    img = Image.new("RGB", (200, 200))
    cmsgs, _ = build_coach_messages(
        mem.snapshot(), [img, img], quality=80,
        before_frame=(10.0, img), diff_image=img, turn_note="MODE turns: settled.",
    )
    assert sum(1 for p in cmsgs[-1]["content"] if p["type"] == "image_url") == 4
    txt = cmsgs[-1]["content"][0]["text"]
    assert "Score history: 15s:$340" in txt
    assert "BEFORE a big screen transition" in txt
    assert "CHANGES" in txt
    assert "MODE turns: settled." in txt
