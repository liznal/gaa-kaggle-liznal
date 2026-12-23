"""Prompt construction.

Message layout is fixed as  system -> per-game header (stable) -> dynamic text -> images
so the server's prefix cache is hit on every call within a game.
"""

from __future__ import annotations

from PIL import Image

from .memory import GameSnapshot
from .vlm import image_part, text_part

ACTOR_SYSTEM = """You are the fast hands of a real-time browser game agent. The game keeps running while you think, so reply FAST with a sustained action program.

The image shows the cropped play area with subtle 0-1000 coordinate rulers along the top (x: 0 left -> 1000 right) and left (y: 0 top -> 1000 bottom) edges.

Reply with ONLY one compact JSON object, no prose:
{"why": "<= 12 words", "urgent": false, "program": [ops...]}

Ops (executed in order, in real time):
  {"op":"hold","keys":[K,...],"ms":N}                         hold keys for N ms (250-1200)
  {"op":"hold","keys":[K,...],"button":"left","x":500,"y":400,"ms":N}  hold keys AND mouse button aimed at x,y (keys may be [])
  {"op":"press","key":K}                                      tap a key once (for turn-based steps or start keys)
  {"op":"click","x":500,"y":500}                              click exact 0-1000 coords (optional "button":"right")
  {"op":"move","x":500,"y":500}                               move/hover pointer without clicking
  {"op":"drag","x":200,"y":300,"x2":600,"y2":300}             drag from (x,y) to (x2,y2)
  {"op":"wait","ms":N}
Keys: ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift, or a single letter/digit.

Rules:
- Aim for 0.4-1.2 s total program duration so the game never idles between replies. Use "hold" for continuous movement/steering/firing; use "press" only for discrete grid steps or menu keys.
- Use ONLY inputs mentioned in CONTROLS (never send mouse click/move in keyboard-only games!).
- On title/menu/game-over screens, click the EXACT center of the Play/Start/OK button (read x,y carefully from the 0-1000 edge rulers) or press the start key stated in CONTROLS.
- Check YOUR LAST PROGRAMS: if an action shows "NO CHANGE", do NOT repeat it—try a different coordinate or input!
- Always trust the CURRENT screenshot over COACH if COACH looks outdated (e.g. if gameplay is already active, do NOT click Play/Start again).
- Set "urgent": true only for immediate danger that must interrupt the running program."""

COACH_SYSTEM = """You are the strategy coach of a real-time game-playing agent. A fast "hands" model executes your guidance; you see recent frames (oldest first; the latest has subtle 0-1000 x/y edge rulers) and the recent actions with their visual effect (Δ).

Judge ONLY from the LATEST frame: identify whether the screen is a title/menu, active gameplay, or game-over. If gameplay is already active, NEVER tell the hands to click Play/Start! Give concrete, immediately actionable guidance—including exact 0-1000 (x, y) coordinates when clicking/aiming is needed.

Think concisely (under 250 words) before answering, then reply with ONLY one compact JSON object:
{"genre": "...", "goal": "how points/progress are earned", "controls": "key/mouse -> verified effect", "progress": "improving|stuck|dying|unknown", "strategy": "1-3 concrete imperative sentences for the hands (include exact 0-1000 x,y for buttons/targets)", "avoid": "specific failed actions/coords to stop repeating", "lesson": ""}"""


def game_header(s: GameSnapshot) -> str:
    out = [f"GAME BRIEF:\n{s.description.strip() or '(none)'}", f"CONTROLS:\n{s.controls.strip() or '(not given)'}"]
    if s.cross_lessons:
        out.append(f"LESSONS FROM EARLIER GAMES:\n{s.cross_lessons}")
    return "\n\n".join(out)


def _clock(s: GameSnapshot) -> str:
    if s.elapsed_s is None:
        return ""
    rem = f", {s.remaining_s:.0f}s left" if s.remaining_s is not None else ""
    return f"t={s.elapsed_s:.0f}s{rem}"


def build_actor_messages(
    s: GameSnapshot, image: Image.Image, quality: int, latency_hint: float | None = None
) -> list[dict]:
    dyn = []
    if s.advice is not None and s.advice.as_prompt():
        dyn.append(f"COACH:\n{s.advice.as_prompt()}")
    if s.recent_programs:
        dyn.append("YOUR LAST PROGRAMS (oldest first):\n" + "\n".join(f"- {p}" for p in s.recent_programs))
    if s.last_feedback:
        dyn.append(f"HARNESS FEEDBACK: {s.last_feedback}")
    status = _clock(s)
    if latency_hint:
        status += f"{', ' if status else ''}your reply takes ~{latency_hint:.1f}s: anticipate motion"
    if status:
        dyn.append(status)
    return [
        {"role": "system", "content": ACTOR_SYSTEM},
        {
            "role": "user",
            "content": [
                text_part(game_header(s)),
                text_part("\n\n".join(dyn) or "Game just started."),
                image_part(image, quality),
                text_part("JSON:"),
            ],
        },
    ]


def build_coach_messages(
    s: GameSnapshot, keyframes: list[Image.Image], quality: int, telemetry: str = ""
) -> tuple[list[dict], str]:
    """Returns (messages, text-only summary of this turn for the history)."""
    msgs: list[dict] = [
        {"role": "system", "content": COACH_SYSTEM},
        {"role": "user", "content": game_header(s)},
        {"role": "assistant", "content": "Understood. Send frames."},
    ]
    for user_text, reply in s.coach_history:  # images dropped from history to save tokens
        msgs.append({"role": "user", "content": user_text})
        msgs.append({"role": "assistant", "content": reply})
    turn = [_clock(s) or "t=?"]
    if s.recent_programs:
        turn.append("Recent actions:\n" + "\n".join(f"- {p}" for p in s.recent_programs))
    if s.last_feedback:
        turn.append(f"Harness feedback: {s.last_feedback}")
    if telemetry:
        turn.append(f"Telemetry: {telemetry}")
    turn_text = "\n".join(turn)
    content = [text_part(turn_text + f"\n{len(keyframes)} frames follow (oldest first).")]
    content += [image_part(im, quality) for im in keyframes]
    content.append(text_part("JSON:"))
    msgs.append({"role": "user", "content": content})
    return msgs, turn_text
