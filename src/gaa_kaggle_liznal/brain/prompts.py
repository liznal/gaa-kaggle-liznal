"""Prompt construction.

Message layout is fixed as  system -> per-game header (stable) -> dynamic text -> images
so the server's prefix cache is hit on every call within a game.
"""

from __future__ import annotations

from PIL import Image

from .memory import GameSnapshot
from .vlm import image_part, text_part

ACTOR_SYSTEM = """You are the fast hands of a game-playing agent. The browser game keeps running while you think, so answer FAST with a short action program.

You see the current game screen (cropped to the play area) with a yellow grid: columns A,B,C... left->right, rows 1,2,3... top->bottom; each cell shows its label.

Reply with ONLY one JSON object, no prose:
{"why": "<= 12 words", "urgent": false, "program": [ops...]}

Ops (run in order, in real time):
  {"op":"press","key":K}                tap a key
  {"op":"hold","keys":[K,...],"ms":N}   hold keys together for N ms (50-1500)
  {"op":"click","cell":"C4"}            click a grid cell
  {"op":"move","cell":"C4"}             move the mouse
  {"op":"drag","from":"B2","to":"E5"}   drag
  {"op":"wait","ms":N}
Keys: ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift, or a single letter/digit.

Rules:
- Total program 0.3-1.5 s. The next program follows right after.
- Use only the controls this game uses. Never press keys that pause or quit.
- Set "urgent": true only for immediate danger that needs the current program interrupted.
- If a title/game-over screen is shown, start/restart the game."""

COACH_SYSTEM = """You are the strategy coach of a real-time game-playing agent. A fast "hands" model plays from your guidance; you see a few frames from the last seconds (oldest first) and the actions it recently took.

Work out the rules and the scoring, judge whether the play is working, and give concrete guidance.

Reply with ONLY one JSON object:
{"genre": "...", "goal": "how points/progress are earned", "controls": "key/mouse -> effect you are confident about", "progress": "improving|stuck|dying|unknown", "strategy": "1-3 short imperative sentences for the hands", "avoid": "what keeps failing", "lesson": "one reusable lesson for similar games, or empty"}"""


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
