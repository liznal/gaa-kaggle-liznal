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
{"why": "<= 8 words", "urgent": false, "program": [ops...]}

Ops (executed in order, in real time):
  {"op":"hold","keys":[K,...],"ms":N}                         hold keys for N ms (250-1200)
  {"op":"hold","keys":[K,...],"button":"left","x":500,"y":400,"ms":N}  hold keys AND mouse button aimed at x,y (keys may be [])
  {"op":"press","key":K,"n":1,"gap_ms":180}                   tap key n times (1-12; great for grid steps or rapid taps)
  {"op":"click","x":500,"y":500,"button":"left","n":1}        click exact 0-1000 coords ("button":"right" or op "right_click"; n=1..12 for clickers)
  {"op":"move","x":500,"y":500}                               move/hover pointer without clicking
  {"op":"drag","x":200,"y":300,"x2":600,"y2":300}             drag from (x,y) to (x2,y2)
  {"op":"wait","ms":N}
Keys: ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Escape Shift, or a single letter/digit.

Rules:
- Aim for 0.4-1.2 s total program duration so the game never idles between replies. Use "hold" for continuous movement/steering/firing; use "press" (with "n") for discrete grid steps or menu keys.
- Use ONLY inputs mentioned in CONTROLS (never send mouse click/move in keyboard-only games!).
- On title/menu/game-over/level-complete screens, immediately click the EXACT center of Play/Start/Retry/Continue/OK or press the start key stated in CONTROLS.
- Check YOUR LAST PROGRAMS: if an action shows "NO CHANGE", do NOT repeat it—try a different coordinate or input!
- Always trust the CURRENT screenshot over COACH if COACH looks outdated (e.g. if gameplay is already active, do NOT click Play/Start again).
- Set "urgent": true only for immediate danger that must interrupt the running program."""

COACH_SYSTEM = """You are the strategy coach of a general game-playing agent playing an unseen browser game. A fast "hands" model executes your guidance; you see recent frames (oldest first; NOW has 0-1000 x/y edge rulers), an optional CHANGES diff image (changed pixels in colour on dark grey), a PALETTE of exact foreground RGB colors at 0-1000 coords, and recent actions with their visual delta (Δ).

Judge ONLY from the LATEST (NOW) frame whether it is a title/menu, active gameplay, or game-over. If gameplay is active, NEVER tell the hands to click Play/Start! Competition score is the BEST in-game progress reached across the episode, so after any game-over restart immediately and beat it.

Universal tactics by genre:
- Clicker/idle/tycoon: click main resource fast (click with n=6..10), buy every affordable upgrade/producer, check tabs/panels; NEVER click reset/restart/prestige.
- Tower defense: place towers on valid spots beside path bends, upgrade strong towers, send next wave early when defended.
- Merge/2048/sliding tiles: stay in "live" mode (speed wins); alternate two corner directions (e.g. Down/Left), use 3rd when stuck; a simple cycling controller works great.
- Platformer/runner/shooter/racer: keep moving & firing/dodging; in top-down racers Left/Right usually ROTATES the car.
- Grid/roguelike/turn-based: read HUD (health/battery/steps/floor/score) first, plan a route to stairs/pickups/goal, never bump walls.
- Static mouse puzzles/board/card/solitaire/golf: use "mode":"turns" when nothing moves on its own and each mouse click/drag matters—provide your exact single move in "act" (with 0-1000 x,y) and ONLY "act" runs once until the screen settles. Use "mode":"live" for everything else (and whenever unsure).
- Tutorials/dialogs: obey the exact on-screen prompt verbatim.

Optional high-speed Python controller ("code" field, ONLY for active fast real-time games like dodgers/shooters/racers/paddle/runners/2048—NEVER on title/menu screens or turn-based/strategy games):
- Set "code": "none" normally, "keep" to keep an active controller running, or provide a compact (<=20 lines) self-contained `def act(state): ...` (no imports; `math` is available).
- `state` API (all coords 0-1000): `state.find((r,g,b), tol=42)` -> list of Blobs (`b.x, b.y, b.w, b.h, b.n, b.rgb`); `state.moving(tol=28)` -> moving Blobs; `state.nearest(blobs, x, y)`; `state.dist(a, b)`; `state.pixel(x, y)`; `state.mem` (dict); `state.t` (sec); `state.n` (tick).
- `act(state)` must return a list of short ops (e.g. `[{"op":"hold","keys":["ArrowLeft"],"ms":200}]` or `[{"op":"hold","keys":["w"],"button":"left","x":t.x,"y":t.y,"ms":250}]` or `[{"op":"press","key":"ArrowDown"}]`). Use exact RGBs from PALETTE!

Think concisely (under 200 words) before answering, then reply with ONLY one compact JSON object:
{"genre": "...", "score": "current score/level/money shown or ?", "goal": "how points/progress are earned", "controls": "key/mouse -> verified effect", "progress": "improving|stuck|dying|unknown", "mode": "live|turns", "strategy": "1-3 concrete imperative sentences for the hands (include exact 0-1000 x,y for buttons/targets)", "act": [], "code": "none|keep|def act(state):...", "avoid": "specific failed actions/coords to stop repeating", "lesson": ""}"""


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


def build_coach_user_turn(
    s: GameSnapshot,
    keyframes: list[Image.Image],
    quality: int,
    telemetry: str = "",
    *,
    before_frame: tuple[float, Image.Image] | None = None,
    diff_image: Image.Image | None = None,
    turn_note: str = "",
    palette_text: str = "",
    ctl_status: str = "",
) -> tuple[dict, str]:
    """Build a single user message (with images) and its compact text-only summary."""
    turn = [_clock(s) or "t=?"]
    if s.score_history:
        turn.append("Score history: " + ", ".join(f"{t:.0f}s:{sc}" for t, sc in s.score_history))
    if s.recent_programs:
        turn.append("Recent actions:\n" + "\n".join(f"- {p}" for p in s.recent_programs))
    if s.last_feedback:
        turn.append(f"Harness feedback: {s.last_feedback}")
    if turn_note:
        turn.append(turn_note)
    if ctl_status:
        turn.append(ctl_status)
    if palette_text:
        turn.append(palette_text)
    if telemetry:
        turn.append(f"Telemetry: {telemetry}")
    turn_text = "\n".join(turn)

    img_notes = []
    ordered_imgs: list[Image.Image] = []
    if before_frame is not None:
        bt, bim = before_frame
        ordered_imgs.append(bim)
        img_notes.append(
            f"Image 1 is BEFORE a big screen transition (around t={bt:.0f}s—e.g. death, level clear, or menu): inspect what caused it."
        )
    ordered_imgs.extend(keyframes)
    img_notes.append(f"Next {len(keyframes)} frame(s) are recent keyframes (oldest first; last keyframe is NOW with 0-1000 rulers).")
    if diff_image is not None:
        ordered_imgs.append(diff_image)
        img_notes.append("Final image is CHANGES (pixels that changed into NOW in colour; unchanged pixels dark grey).")

    content = [text_part(turn_text + "\n" + " ".join(img_notes))]
    content += [image_part(im, quality) for im in ordered_imgs]
    content.append(text_part("JSON:"))
    return {"role": "user", "content": content}, turn_text


def build_coach_messages(
    s: GameSnapshot,
    keyframes: list[Image.Image],
    quality: int,
    telemetry: str = "",
    *,
    before_frame: tuple[float, Image.Image] | None = None,
    diff_image: Image.Image | None = None,
    turn_note: str = "",
    palette_text: str = "",
    ctl_status: str = "",
) -> tuple[list[dict], str]:
    """Stateless builder (used by tests/fallback): returns (messages, text-only turn summary)."""
    msgs: list[dict] = [
        {"role": "system", "content": COACH_SYSTEM},
        {"role": "user", "content": game_header(s)},
        {"role": "assistant", "content": "Understood. Send frames."},
    ]
    for user_text, reply in s.coach_history:
        msgs.append({"role": "user", "content": user_text})
        msgs.append({"role": "assistant", "content": reply})
    user_msg, turn_text = build_coach_user_turn(
        s, keyframes, quality, telemetry,
        before_frame=before_frame, diff_image=diff_image, turn_note=turn_note,
        palette_text=palette_text, ctl_status=ctl_status,
    )
    msgs.append(user_msg)
    return msgs, turn_text
