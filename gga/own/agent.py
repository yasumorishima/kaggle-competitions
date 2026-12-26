"""Own two-layer agent for the Generalist Gaming Agent competition (yasunorim, started 2026-12-10).

Every line of decision code here is ours. Parts used as components only: the competition harness (gga.protocol,
loaded when present), Pillow, and, on the GPU, a served vision LLM reached over an OpenAI-compatible HTTP API
(the model weights and the serving library are components; no public prompt, coach, actor or solver is used).

Layers
- Fast layer (every grid point, a few ms of CPU): the reflexes of our rule agent (gga/agent.py v2-v4): reads the
  brief for its input families, opens with the start inputs, treats a still screen as a menu / game over and
  replays the start inputs and a sweep of likely button spots, keeps a bandit on how much each input family changes
  the screen. New here: it takes a plan from the slow layer (which keys move, which key acts, where to click, what
  phase the screen is in) and biases its families and targets toward it, without ever waiting for it.
- Slow layer (a background thread): sends the latest frame and a short state (brief, previous plan, what the fast
  layer saw since) to the LLM with our own prompt, parses a fixed 5-line answer into a Plan. A late or broken answer
  costs nothing: the fast layer keeps playing with the last good plan (or none).
- Progress loop (own5): each answer also reads the on-screen score; what followed each recent plan (score change,
  game lost, menu) is fed back in the next request, and a score that has not risen for NO_GAIN_S asks for different
  controls at a higher temperature (class Progress). Switch: OWN_PROGRESS=0 restores own4-2's five-line prompt with
  no feedback and the base temperature.
- Empty play plans (own6): an answer that reads a play screen but gives no MOVE, ACT or CLICK (own4-2's and own5-1's
  self-checks: the prompt rule alone did not stop it) is completed by complete_play: the keys its own GOAL names,
  else the previous play plan's controls (unless the score has stalled), else an exploration pick from the brief.
- Direct actor (own7): the LLM no longer names a direction for a random actor to interpret; it writes a short timed
  input program (DO line: keys, clicks, durations, repeats) that is played exactly as written, and it is asked again
  as each program ends (Agent._direct*; not while it runs: in our bench a planner shown a frame from mid-program
  counted the rest of the movement twice, 1.0 against 6.3 stars). It sees two frames (motion, or before / after its last
  program) and what its recent programs did to the screen and the score. The still-screen
  rule no longer overrides it. No recent answer -> the own6 fast layer plays. Switch: OWN_DIRECT=0 restores own6.
- own8 (12-26, from the owneval-2 trace of own7 on our own games; switch OWN_FIX8=0 restores own7):
  (a) a keep step of movement keys only is played as a KEEP_MOVE_MS hold, and the prompt no longer asks for a keep
  in every moving game: own7 ended 114/123 star-field and 129/139 brick-wall programs with an arrow keep, held through
  the whole next answer (about 1.4 s, 330 px at 240 px/s), and swung past the target (stars stuck at 2 for 10 programs).
  (b) the keys of the programs that changed nothing are named in the request with the movement keys not yet tried,
  and after DEAD_MOVE_SWEEP such play programs each untried movement key is tapped once: in the maze own7 sat at one
  dead end for 5 minutes writing Down/Right programs into walls (44/66 programs), told only "use a different key".
- Hold policy: measures the reply latency the harness reports (last_action.wall_latency_s) and sets how long a
  movement hold lasts and when the next reply should replace it, so a hold never runs out before the next reply can
  take effect (the measured cost of reply latency in this game is large: the authors of the public agents report
  0.83 at 0 s and 0.26 at 0.4 s for a perfect script).

Backends (environment variable GGA_OWN_LLM): "off" (fast layer only), "dummy" or "dummy:<seconds>" (a fake
planner with that latency, for CPU tests of the threading and parsing), or "http://host:port" (an OpenAI-compatible
server; GGA_OWN_MODEL names the served model). Default: off.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import random
import re
import threading
import time
import urllib.request
from collections import deque

try:
    from gga.protocol import Action
except Exception:  # unit tests without the harness
    class Action:  # type: ignore
        def __init__(self, tool, params=None, meta=None):
            self.tool, self.params, self.meta = tool, params or {}, meta or {}

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

# ---- constants (fast layer: the v4 values, which scored on the LB) -------------------------------------------
GRID_S = 0.2           # a decision point every 4 frames at 20 fps
STUCK_S = 2.5          # a screen this long unchanged is a menu / game over / dead end
DIFF_STILL = 1.2       # mean |grey difference| (0-255) on a 48x32 thumb below which two frames are the same
ACTIVE_RESET_S = 10.0  # a screen busy this long is a new phase: menu spots clicked before may be clicked again
RESTARTS = ("reload", "relaunch")
# ---- slow layer ----------------------------------------------------------------------------------------------
PLAN_EVERY_S = 2.0     # wall seconds between plan requests while the game runs (at most one in flight)
PLAN_TTL_S = 12.0      # game seconds a plan stays in force without a newer one
PLAN_BONUS = 25.0      # bandit prior for the plan's families (the bandit's arm values are mean diffs, 0-60)
PLAN_FOLLOW = float(os.environ.get("OWN_PLAN_FOLLOW", "0.7"))  # actor: share of play turns that carry out a fresh
                       # plan directly instead of asking the screen-change bandit (0 = bandit only, as own3)
FOLLOW_TTL_S = 6.0     # game seconds a plan is fresh enough to be followed directly
IMG_SIDE = 768         # long side of the frame sent to the LLM
# ---- progress loop (own5) -------------------------------------------------------------------------------------
HIST_N = 4 if os.environ.get("OWN_DIRECT", "1") == "0" else 6             # finished plan spans shown to the planner with what followed each (score change, game over)
NO_GAIN_S = 12.0       # game seconds without a score rise (with a score on screen) that count as "not working"
TEMP_BASE, TEMP_STALL = 0.2, 0.7   # sampling temperature; higher while stalled so the next plan differs
PROGRESS = os.environ.get("OWN_PROGRESS", "1") != "0"   # own6 switch for the own5 progress loop (0 = own4-2's prompt)
# ---- empty play plans (own6) ----------------------------------------------------------------------------------
FILL_PREV_S = 20.0     # game seconds a previous play plan's controls may stand in for an empty one
# ---- direct actor (own7) --------------------------------------------------------------------------------------
DIRECT = os.environ.get("OWN_DIRECT", "1") != "0"
DIRECT_TTL_S = 8.0     # game seconds after the frame of the last good answer before the fast layer takes over
DO_MAX_STEPS = 12      # program steps kept from one answer (before repeats are expanded)
DO_MAX_MS = 4000       # a program is cut here
DO_STEP_MS = (50, 3000)
TAP_MS, TAP_GAP_MS = 100, 100
IMG_SIDE_NOW, IMG_SIDE_PREV = 1024, 512
MOTION_BACK = 2        # grid points between the two frames sent in a game that moves by itself (0.4 s)
CHANGE_LEVEL = 20      # grey step that counts as a changed pixel on the 160x90 view
DEAD_PCT = 0.02        # percent of changed pixels at or below which a program "changed nothing" (3 px of 14400)
DEAD_HINT, DEAD_SWEEP = 2, 6   # programs in a row that changed nothing: tell the LLM / play our unstick inputs once
MENU_SWEEP = 4         # programs in a row on a menu / result screen: play our start inputs and button spots once
FIX8 = os.environ.get("OWN_FIX8", "1") != "0"   # own8 switch (0 = own7): see the own8 notes in the docstring
FIX9 = os.environ.get("OWN_FIX9", "1") != "0"   # own9 switch (0 = own8): the TRACK line, the reflex layer, move+Space
DODGE = os.environ.get("OWN_DODGE", "0") != "0"   # own9b switch: 'avoid' picks the best of 8 directions over the next 0.6 s instead of a push
VALVE = os.environ.get("OWN_VALVE", "0") != "0"   # own9b switch: per game, keep the reflex layer only if it raises the score faster than the DO programs
VALVE_RX_S, VALVE_DO_S, VALVE_TRIAL_S = 60.0, 20.0, 30.0   # reflex play before the check (at the next game over, or at
                       # 2.5x this), DO play needed, length of a DO trial
KEEP_MOVE_MS = int(os.environ.get("OWN_KEEP_MOVE_MS", "0"))  # own8: a keep step of movement keys only is held this long; 0 = dropped (cloud bench 12-26: stars 34 vs 26 at 400 ms vs 23 for own7)
DEAD_MOVE_SWEEP = 3    # own8: play programs in a row that changed nothing -> tap each untried movement key once
STALL_DIRECT_S = 30.0  # as NO_GAIN_S, for the direct actor (one program is about 1 s, a plan was several)
# ---- hold policy ---------------------------------------------------------------------------------------------
HOLD_MIN_MS, HOLD_MAX_MS = 200, 2000
LAT_WINDOW = 40

MOVE_KEYS = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "w", "a", "s", "d")
SAFE_KEYS = set(MOVE_KEYS) | {"Space", "Enter", "Shift", "Escape", "Tab", "Control", "z", "x", "c", "e", "f", "q",
                              "r", "j", "k", "l", "p", "m", "1", "2", "3", "4", "5", "6", "7", "8", "9", "0"}
_KEY_WORDS = {"up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight", "space": "Space",
              "spacebar": "Space", "enter": "Enter", "return": "Enter", "shift": "Shift", "esc": "Escape",
              "escape": "Escape", "tab": "Tab", "ctrl": "Control", "control": "Control",
              "arrowup": "ArrowUp", "arrowdown": "ArrowDown", "arrowleft": "ArrowLeft", "arrowright": "ArrowRight"}


def canon_key(tok: str):
    """A key name from the LLM or the brief, or None when it is not one we send."""
    t = tok.strip().strip("'\"`.,;:()[]").lower()
    if not t:
        return None
    if t in _KEY_WORDS:
        return _KEY_WORDS[t]
    if len(t) == 1 and t in SAFE_KEYS:
        return t
    if len(t) == 4 and t.startswith("key") and t[3] in SAFE_KEYS:
        return t[3]
    return None


# ---- screen features (ours, from gga/agent.py) ----------------------------------------------------------------
def thumb(jpeg: bytes):
    if Image is None or not jpeg:
        return None
    try:
        return list(Image.open(io.BytesIO(jpeg)).convert("L").resize((48, 32)).getdata())
    except Exception:
        return None


def diff(a, b) -> float:
    if a is None or b is None:
        return 0.0
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def view(jpeg: bytes):
    """160x90 grey pixels: fine enough to see one small sprite move, which the 48x32 mean difference is not."""
    if Image is None or not jpeg:
        return None
    try:
        im = Image.open(io.BytesIO(jpeg))
        im.draft("L", (400, 225))
        return im.convert("L").resize((160, 90)).tobytes()
    except Exception:
        return None


def changed_pct(a, b):
    """Percent of pixels of two views that differ by more than CHANGE_LEVEL, or None."""
    if not a or not b or len(a) != len(b):
        return None
    return 100.0 * sum(1 for x, y in zip(a, b) if x - y > CHANGE_LEVEL or y - x > CHANGE_LEVEL) / len(a)


def menu_spots(jpeg: bytes, w: int, h: int):
    """Likely buttons on a still screen: row bands with strong horizontal detail (text, button frames), top to
    bottom, as (x, y) pixels."""
    if Image is None or not jpeg:
        return []
    try:
        px = Image.open(io.BytesIO(jpeg)).convert("L").resize((160, 100)).load()
    except Exception:
        return []
    rows = [sum(abs(px[x + 1, y] - px[x, y]) for x in range(159)) for y in range(100)]
    thr = max(rows) * 0.25 if max(rows) > 0 else 1
    bands, start = [], None
    for y, e in enumerate(rows + [0]):
        if e > thr and start is None:
            start = y
        elif e <= thr and start is not None:
            if y - start >= 2:
                bands.append((start, y))
            start = None
    spots = []
    for a, b in bands:
        cols = [sum(abs(px[x + 1, y] - px[x, y]) for y in range(a, b)) for x in range(159)]
        tot = sum(cols)
        if tot > 0:
            cx = sum(i * c for i, c in enumerate(cols)) / tot
            spots.append((int((cx + 0.5) * w / 160), int(((a + b) / 2) * h / 100)))
    return spots[:8]


class Brief:
    """What the game's brief says about inputs (ours, from gga/agent.py, plus the keys it names)."""

    def __init__(self, info: dict):
        t = ((info.get("controls") or "") + " \n " + (info.get("description") or "")).lower()
        self.text = t
        self.arrows = "arrow" in t
        self.wasd = "wasd" in t or re.search(r"\bw\s*,?\s*a\s*,?\s*s\s*,?\s*d\b", t) is not None
        self.step_keys = any(s in t for s in ("per press", "turn-based", "one grid step", "each press", "one step"))
        self.mouse_aim = "aim" in t or "hold the left mouse" in t or "fire" in t
        self.clicks = bool(re.search(r"\bclick|\bdig|\bselect|\btap", t))
        self.right_click = "right-click" in t or "right click" in t
        self.space = "space" in t
        self.enter = "enter" in t
        self.any_key = "any key" in t
        self.restart_key = None
        m = re.search(r"press\s+'?\"?([a-z0-9])'?\"?\s+to\s+(?:play|restart|try|start)", t)
        if m:
            self.restart_key = m.group(1)
        self.build_keys = sorted(set(re.findall(r"\b([qwer])\b(?=[^.]*build)", t))) if "build" in t else []
        self.play_button = "play" in t and "click" in t
        self.jump = "jump" in t
        named = re.findall(r"(?:press|hold|key|keys|use)\s+'?\"?([a-z0-9]|space|enter|shift|ctrl|esc)\b", t)
        self.named_keys = [k for k in (canon_key(n) for n in named) if k and k not in MOVE_KEYS]

    def openers(self):
        o = []
        if self.play_button:
            o.append(("click_center",))
        if self.space or self.any_key:
            o.append(("key", "Space"))
        if self.enter:
            o.append(("key", "Enter"))
        if self.restart_key:
            o.append(("key", self.restart_key))
        return o or [("key", "Space"), ("key", "Enter"), ("click_center",)]

    def move_keys(self):
        if self.wasd and not self.arrows:
            return ["w", "a", "s", "d"]
        return ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"]


# ---- hold policy (ours) ---------------------------------------------------------------------------------------
class HoldPolicy:
    """Hold lengths from the measured reply latency.

    A reply takes effect at the first grid point after it arrives, so with a reply latency L the next change of
    inputs lands ceil(L / GRID_S) grid points after the observation (at least 1). A movement hold shorter than that
    leaves the character idle; one much longer cannot be steered. So:
        gap      = GRID_S * max(1, ceil(p90(L) / GRID_S))          the time to the next possible change
        hold_ms  = clip(base_ms + 1000 * gap, HOLD_MIN_MS, HOLD_MAX_MS)
        refresh  = gap + GRID_S / 2   reply (replace) when the running program has less than this left, else skip
    p90 rather than the mean, because an idle character costs more than a slightly long hold."""

    def __init__(self):
        self.lat = deque(maxlen=LAT_WINDOW)

    def observe(self, last_action: dict):
        v = (last_action or {}).get("wall_latency_s")
        if isinstance(v, (int, float)) and v >= 0 and math.isfinite(v):
            self.lat.append(float(v))

    def p90(self) -> float:
        if not self.lat:
            return GRID_S / 2
        s = sorted(self.lat)
        return s[min(len(s) - 1, int(0.9 * len(s)))]

    def gap(self) -> float:
        return GRID_S * max(1, math.ceil(self.p90() / GRID_S - 1e-9))

    def hold_ms(self, base_ms: int) -> int:
        return int(min(HOLD_MAX_MS, max(HOLD_MIN_MS, base_ms + 1000 * self.gap())))

    def refresh_s(self) -> float:
        return self.gap() + GRID_S / 2


# ---- slow layer (ours) ----------------------------------------------------------------------------------------
class Plan:
    __slots__ = ("phase", "move", "act", "click", "goal", "game", "made_at", "raw", "score", "filled",
                 "prog", "do", "track", "img")

    def __init__(self, phase="play", move=(), act=None, click=None, goal="", game=0, made_at=0.0, raw="", score=None):
        self.phase, self.move, self.act, self.click, self.goal = phase, tuple(move), act, click, goal
        self.game, self.made_at, self.raw, self.score = game, made_at, raw, score
        self.prog: list = []        # own7: program steps (see parse_do)
        self.do = ""                # own7: the program in its own short notation, for the feedback lines
        self.filled = None          # own6: how an empty play plan was completed ("goal", "prev", "explore")
        self.track = None           # own9: the TRACK line (parse_track)
        self.img = None             # own9: the frame the answer is about

    def empty(self) -> bool:
        return not self.move and self.act is None and self.click is None

    def key(self) -> tuple:
        """What the controller does under this plan (clicks to a 10% grid), to merge repeats into one span."""
        if self.prog:
            return (self.phase, self.do)
        c = None if self.click is None else (round(self.click[0] / 10), round(self.click[1] / 10))
        return (self.phase, self.move, self.act, c)

    def short(self) -> str:
        if self.prog:
            return f"{self.phase} DO: {self.do}"
        c = "none" if self.click is None else f"{self.click[0]:.0f},{self.click[1]:.0f}"
        return f"{self.phase} move={'+'.join(self.move) or 'none'} act={self.act or 'none'} click={c}"


SYSTEM_PROMPT = (
    "You steer a fast reflex controller that plays an unknown browser game for you. The controller presses keys and "
    "clicks many times per second; you only set its direction every few seconds from one screenshot. "
    "Answer with exactly six lines and nothing else:\n"
    "PHASE: menu | play | over   (menu = title/settings/instructions screen, over = lost/won/result screen)\n"
    "MOVE: the keys that move the player toward the goal now, joined by +, or none\n"
    "ACT: one key that acts (jump, shoot, confirm, start), or none\n"
    "CLICK: x,y in percent of the screen (0-100) of the one thing to click now (a button, a target), or none\n"
    "GOAL: what to do next, under 12 words\n"
    "SCORE: the main score number shown on the screen, or none\n"
    "In play, always give at least one of MOVE, ACT or CLICK. Read the results of your recent plans: keep what "
    "raised the score, and change the keys or the click when a plan did not raise it or the game was lost.")


SYSTEM_PROMPT_OWN4 = (    # own4-2's prompt (five lines, no feedback), used when OWN_PROGRESS=0
    "You steer a fast reflex controller that plays an unknown browser game for you. The controller presses keys and "
    "clicks many times per second; you only set its direction every few seconds from one screenshot. "
    "Answer with exactly five lines and nothing else:\n"
    "PHASE: menu | play | over   (menu = title/settings/instructions screen, over = lost/won/result screen)\n"
    "MOVE: the keys that move the player toward the goal now, joined by +, or none\n"
    "ACT: one key that acts (jump, shoot, confirm, start), or none\n"
    "CLICK: x,y in percent of the screen (0-100) of the one thing to click now (a button, a target), or none\n"
    "GOAL: what to do next, under 12 words")


SYSTEM_PROMPT_DIRECT = (    # own7: the LLM writes the inputs themselves
    "You play an unknown browser game from screenshots. The game keeps running while you think. Each turn you write a "
    "short input program; it is played exactly as you write it, then you are asked again with a new screenshot. "
    "Answer with exactly five lines and nothing else:\n"
    "PHASE: menu | play | over   (menu = title/settings/instructions, over = lost/won/result screen)\n"
    "SEE: where the player is and where the nearest goal and danger are, under 20 words\n"
    "GOAL: what this program should achieve, under 10 words\n"
    "DO: 1 to 8 steps separated by ; \n"
    "SCORE: the main score number on the screen, or none\n"
    "A DO step is one of:\n"
    "  KEYS MS        hold these keys together, e.g. ArrowRight 600   or   ArrowRight+Space 300\n"
    "  KEYS xN        press and release N times, e.g. ArrowUp x3 (one tile or menu row per press)\n"
    "  click X,Y      click at X,Y in percent of the screen (0-100); rclick for the right button\n"
    "  KEYS+click X,Y MS   aim at X,Y with the left button held while holding the keys, e.g. w+click 70,40 500\n"
    "  mouse X,Y MS   only move the pointer there\n"
    "  drag X,Y X2,Y2      drag with the left button\n"
    "  wait MS        no input\n"
    "  KEYS keep      last step only: hold until your next program (accelerate, thrust, fly, keep firing)\n"
    "Keys: ArrowLeft ArrowRight ArrowUp ArrowDown Space Enter Shift, letters, digits. "
    "Use only inputs that the Controls text allows. Judge distances on the screenshot and choose the durations to "
    "match; see from the results of your earlier programs how far a press or a hold moves you and correct for it. "
    "Do not repeat a program that changed nothing. DO is never empty or none: if unsure, try one control and watch "
    "what it does. On a menu or result screen, click the button that starts or "
    "restarts the game, or press the key it names.")


SYSTEM_PROMPT_DIRECT9 = SYSTEM_PROMPT_DIRECT.replace(
    "Answer with exactly five lines and nothing else:", "Answer with these lines and nothing else:").replace(
    "SCORE: the main score number on the screen, or none\n",
    "SCORE: the main score number on the screen, or none\n"
    "TRACK: none, or for a game that needs fast reactions (steering, catching, dodging, flying, jumping to things) "
    "where your character is and what it should follow; a fast controller then steers it every 0.2 s until your next "
    "answer (your DO runs only if it loses the character):\n"
    "  me X,Y to X,Y        go to the thing at the second point (collect it, reach it)\n"
    "  me X,Y under X,Y     stay below / level with the thing on the left-right axis (a paddle under a ball)\n"
    "  me X,Y height H      stay at height H percent of the screen (flying, swimming)\n"
    "  then add: flap KEY (KEY pushes it up against gravity), jump KEY (the key that jumps), avoid (keep clear of "
    "moving dangers and fly through the openings of obstacles)\n"
    "  e.g. TRACK: me 20,60 height 45 flap Space avoid   or   TRACK: me 50,90 under 47,40   or   TRACK: none\n"
    "  Points are where the things are on the screen now. Use TRACK: none on menus and in puzzles, turn-based and "
    "clicking games.\n")


def system_prompt() -> str:
    if DIRECT:
        return SYSTEM_PROMPT_DIRECT9 if FIX9 else SYSTEM_PROMPT_DIRECT
    return SYSTEM_PROMPT if PROGRESS else SYSTEM_PROMPT_OWN4


def build_direct_text(info: dict, notes: dict, progress: list | None = None) -> str:
    """own7: our state for the program writer: the brief, what its recent programs did, and what the
    two screenshots are."""
    lines = [f"Game description: {(info.get('description') or '').strip()[:600]}",
             f"Controls: {(info.get('controls') or '').strip()[:400]}",
             f"Time played: {notes.get('elapsed', 0):.0f} s of {notes.get('total', 600):.0f} s."]
    lines += list(progress or [])
    dead = notes.get("dead", 0)
    if dead >= DEAD_HINT:
        dk, ok = notes.get("dead_keys") or [], notes.get("other_keys") or []
        if FIX8 and dk:
            lines.append(f"Your last {dead} programs changed nothing on the screen: {', '.join(dk)} did not move anything "
                         f"here (a wall or an edge blocks them). Try {', '.join(ok) or 'a different key'} instead.")
        else:
            lines.append(f"Your last {dead} programs changed nothing on the screen: use a different key or click a "
                         "different place.")
    if notes.get("moving") and FIX8:
        lines.append("The game moves by itself. Write a program of 0.5 to 2 s in total. Movement keys are released when "
                     "it ends; end with a keep step only for a key that must stay down all the time (accelerate, thrust, "
                     "fire).")
    elif notes.get("moving"):
        lines.append("The game moves by itself. Write a program of 0.5 to 2 s in total; end it with a keep step if a key should stay "
                     "down while you think.")
    else:
        lines.append("The screen waits for you. Write the whole next move, up to 4 s in total.")
    st = notes.get("start", 0.8)
    lines.append(f"Your first input lands {st:.1f} s after this screenshot; what happens before that you cannot change.")
    if notes.get("moving"):
        lines.append(f"To time an input (a jump, a shot), start DO with a wait counted from the screenshot, for events "
                     f"{st:.1f} to {st + 1.5:.1f} s after it, e.g. wait {1000 * st + 400:.0f}; Space. The first {st:.1f} s are "
                     "taken off the waits for you.")
    if notes.get("two"):
        lines.append(f"The first image is {notes['two']}; the second image is the screen now.")
    if FIX9 and notes.get("track"):
        lines.append(f"The controller is following your TRACK line: {notes['track']}. Give TRACK again with the points "
                     "on the screen now (change the target when it should change); TRACK: none hands back to your DO.")
    lines.append("Give the lines for the screen now." if FIX9 else "Give the five lines for the screen now.")
    return "\n".join(lines)


def build_user_text(brief_info: dict, prev: Plan | None, notes: dict, progress: list | None = None) -> str:
    """Our state for the planner: the brief, the previous plan and what the controller saw since; own5: the
    progress lines (Progress.lines: what followed each recent plan, and a stall warning)."""
    lines = [f"Game description: {(brief_info.get('description') or '').strip()[:600]}",
             f"Controls: {(brief_info.get('controls') or '').strip()[:400]}",
             f"Time played: {notes.get('elapsed', 0):.0f} s of {notes.get('total', 600):.0f} s."]
    if prev is not None:
        lines.append(f"Your previous plan: {prev.short()}; goal: {prev.goal or '-'}.")
        lines.append(f"Since then the screen was {'still (stuck?)' if notes.get('still') else 'changing'}; "
                     f"stuck episodes: {notes.get('stucks', 0)}; restarts seen: {notes.get('restarts', 0)}.")
        if notes.get("best_family"):
            lines.append(f"Inputs that changed the screen most: {notes['best_family']}.")
    lines += list(progress or []) if PROGRESS else []
    lines.append(f"Give the {'six' if PROGRESS else 'five'} lines for the screenshot below.")
    return "\n".join(lines)


_LINE = re.compile(r"^\s*\**\s*(PHASE|MOVE|ACT|CLICK|GOAL|SCORE|SEE|DO|TRACK)\s*\**\s*[:=]\s*(.*)$", re.I)


def parse_plan(text: str, game: int = 0, made_at: float = 0.0):
    """The planner's answer as a Plan, or None when no usable field is in it. Unknown keys are dropped."""
    if not isinstance(text, str):
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    f = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if m and m.group(1).upper() not in f:
            f[m.group(1).upper()] = m.group(2).strip()
    if not f:
        return None
    phase = (f.get("PHASE", "play").split() or ["play"])[0].lower().strip("|.,")
    phase = phase if phase in ("menu", "play", "over") else "play"
    move = []
    for tok in re.split(r"[+,/\s]+", f.get("MOVE", "")):
        k = canon_key(tok)
        if k in MOVE_KEYS and k not in move:
            move.append(k)
    act = None
    for tok in re.split(r"[+,/\s]+", f.get("ACT", "")):
        act = canon_key(tok)
        if act:
            break
    click = None
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)", f.get("CLICK", ""))
    if m:
        x, y = float(m.group(1)), float(m.group(2))
        if x <= 1.0 and y <= 1.0 and "." in m.group(0):   # fractions instead of percent
            x, y = x * 100, y * 100
        if 0 <= x <= 100 and 0 <= y <= 100:
            click = (x, y)
    plan = Plan(phase, move[:3], act, click, f.get("GOAL", "")[:80], game, made_at, text[:300],
                parse_score(f.get("SCORE", "")))
    if f.get("DO"):
        plan.prog, plan.do = parse_do(f["DO"])
    if FIX9 and f.get("TRACK") and plan.phase == "play":
        plan.track = parse_track(f["TRACK"])
    return plan


_NUM = r"(\d+(?:\.\d+)?)"
_PAIR = re.compile(_NUM + r"\s*%?\s*,\s*" + _NUM + r"\s*%?")


def prog_key(tok: str):
    """canon_key, plus every letter and digit (a program is played as written; the browser's own keys stay out)."""
    k = canon_key(tok)
    t = tok.strip().strip("'\"`.").lower()
    return k or (t if len(t) == 1 and t.isascii() and t.isalnum() else None)


def parse_do(text: str):
    """The DO line as (steps, notation). A step is a dict: keys, buttons, xy (percent, or None), xy2 (drags), ms, n
    (repeats; n > 1 or a bare key means taps with a gap). Steps that cannot be read are dropped."""
    steps, shown = [], []
    for part in re.split(r"[;\n]|,\s+(?=[A-Za-z])|\bthen\b", text or ""):
        part = part.strip().strip("`[]()").strip()
        if not part or part.lower() in ("none", "-"):
            continue
        pairs = [(min(100.0, float(a)), min(100.0, float(b))) for a, b in _PAIR.findall(part)]
        rest = _PAIR.sub(" ", part)
        rest = re.sub(r"\s*\+\s*", "+", rest)
        words = [w for w in re.split(r"[\s@>]+|->", rest) if w]
        while len(words) > 1 and words[0].lower() in ("press", "hold", "tap", "keys", "key", "do:", "and", "move"):
            words.pop(0)
        if not words:
            continue
        head, tail = words[0], " ".join(words[1:])
        m = re.search(r"\bx\s*(\d{1,2})\b|\b(\d{1,2})\s*(?:x|times)\b", tail, re.I)
        n = 1
        if m:
            n = max(1, min(20, int(m.group(1) or m.group(2))))
            tail = tail[:m.start()] + " " + tail[m.end():]
        m = re.search(r"(\d+(?:\.\d+)?)\s*(ms|s)?\b", tail, re.I)
        ms = None
        if m:
            v = float(m.group(1))
            if not m.group(2) and v <= 10 and "." not in m.group(1) and n == 1:     # "ArrowUp 3": three presses
                n, m = max(1, int(v)), None
        if m:
            ms = int(v * 1000) if (m.group(2) or "").lower() == "s" or (v < 10 and "." in m.group(1)) else int(v)
        keys, buttons, kind = [], [], "keys"
        for tok in head.split("+"):
            low = tok.lower().strip(".,:")
            if low in ("click", "leftclick", "lmb", "fire"):
                buttons.append("left")
            elif low in ("rclick", "rightclick", "rmb"):
                buttons.append("right")
            elif low == "drag":
                kind = "drag"
            elif low in ("mouse", "aim", "point", "hover"):
                kind = "mouse"
            elif low in ("wait", "none", "nothing", "release", "skip"):
                kind = "wait" if not keys and not buttons else kind
            else:
                k = prog_key(tok)
                if k and k not in keys:
                    keys.append(k)
        xy = pairs[0] if pairs else None
        if kind == "drag" and len(pairs) < 2 or kind == "mouse" and not pairs:
            continue
        if kind == "keys" and not keys and not buttons or buttons and xy is None and not keys:
            continue
        tap = ms is None or n > 1
        if kind == "wait":
            ms, tap, n = ms or 200, False, 1
        keep = kind == "keys" and re.search(r"\bkeep\b", tail, re.I) is not None
        if keep and FIX8 and keys and not buttons and all(k in MOVE_KEYS for k in keys):
            keep, tap, n, ms = False, False, 1, min(ms or KEEP_MOVE_MS, KEEP_MOVE_MS)   # own8 (a): a timed hold, then released
        if keep:
            tap, n, ms = False, 1, ms or 200
        drop = FIX8 and kind == "keys" and not keep and not tap and ms is not None and ms <= 0
        if drop:                                                  # own8 (a) with KEEP_MOVE_MS = 0: the keep is dropped,
            ms = 400                                              # unless it is the program's only input (then 400 ms)
        ms = TAP_MS if ms is None else max(DO_STEP_MS[0], min(DO_STEP_MS[1], ms))
        steps.append({"kind": kind, "keys": keys[:4], "buttons": buttons[:1], "xy": xy,
                      "xy2": pairs[1] if kind == "drag" else None, "ms": ms, "n": n, "tap": tap, "keep": keep})
        if drop:
            steps[-1]["drop"] = True
        name = "+".join(keys + [("click" if b == "left" else "rclick") for b in buttons]) or kind
        shown.append(name + "".join(f" {a:g},{b:g}" for a, b in pairs[:2 if kind == "drag" else 1])
                     + (f" x{n}" if n > 1 else "") + ("" if tap else " keep" if keep else f" {ms}"))
        if len(steps) >= DO_MAX_STEPS:
            break
    if any(s.get("drop") for s in steps) and any(s["kind"] != "wait" and not s.get("drop") for s in steps):
        kept = [i for i, s in enumerate(steps) if not s.get("drop")]
        steps, shown = [steps[i] for i in kept], [shown[i] for i in kept]
    if FIX9:
        steps, shown = merge_jump(steps, shown)
    return steps, "; ".join(shown)


def trim_wait(steps: list, late_s: float) -> list:
    """Take the time between the screenshot and the program's start out of the waits of a timed program (one that
    begins with a wait): the planner times its inputs from the screenshot, and the thinking time is not its to count.
    What the first wait cannot absorb comes out of the later ones, so the inputs after it are on time again. Holds and
    presses stay as written, and a program that begins with an input is not touched (its waits are relative to it)."""
    if not steps or steps[0]["kind"] != "wait":
        return list(steps)
    out, late = [], int(1000 * late_s)
    for s in steps:
        if s["kind"] == "wait" and late >= 25:
            cut = min(late, s["ms"])
            late -= cut
            if s["ms"] - cut < 25:
                continue
            s = dict(s, ms=s["ms"] - cut)
        out.append(s)
    return out or [dict(steps[0], ms=50)]


def compile_prog(steps: list, w: int, h: int) -> list:
    """Program steps -> the harness's `sequence` steps: complete held states with durations. Taps and repeats get a
    release after each press; a step that holds the same keys as the one before it gets a release in between (it is
    meant as a second press); the program ends released unless its last step says keep. Cut at DO_MAX_MS."""
    out, total = [], 0

    def px(xy):
        return {"x": min(w - 1, max(0, int(xy[0] / 100 * w))), "y": min(h - 1, max(0, int(xy[1] / 100 * h)))}

    def put(keys, buttons, ms, xy=None):
        nonlocal total
        ms = min(int(ms), DO_MAX_MS - total)
        if ms <= 0:
            return
        s = {"keys": list(keys), "buttons": list(buttons), "duration_ms": ms}
        if xy is not None:
            s.update(px(xy))
        out.append(s)
        total += ms

    for s in steps:
        if s["kind"] == "wait":
            put([], [], s["ms"])
        elif s["kind"] == "mouse":
            put(s["keys"], [], max(50, s["ms"]), s["xy"])
        elif s["kind"] == "drag":
            (x1, y1), (x2, y2) = s["xy"], s["xy2"]
            put([], [], 50, s["xy"])
            put([], ["left"], 100, s["xy"])
            for i in range(1, 6):
                put([], ["left"], 50, (x1 + (x2 - x1) * i / 5, y1 + (y2 - y1) * i / 5))
            put([], ["left"], 50, s["xy2"])
            put([], [], 100)
        else:
            if out and (s["keys"] or s["buttons"]) and out[-1]["keys"] == s["keys"] and out[-1]["buttons"] == s["buttons"]:
                put([], [], 50)
            if s["buttons"] and s["xy"] is not None and s["tap"]:
                put(s["keys"], [], 50, s["xy"])        # pointer first, so hover-sensitive buttons see it arrive
            for _ in range(s["n"]):
                put(s["keys"], s["buttons"], s["ms"], s["xy"])
                if s["tap"]:
                    put([], [], TAP_GAP_MS)
    if out and not (steps[-1].get("keep") and out[-1]["keys"] == steps[-1]["keys"] and out[-1]["buttons"] == steps[-1]["buttons"]):
        out.append({"keys": [], "buttons": [], "duration_ms": 0})     # a keep step stays held (harness: at most 10 s)
    return out


def prog_from_plan(plan: Plan) -> None:
    """A direct answer without a readable DO, completed by complete_play (MOVE / ACT / CLICK): as a program."""
    parts = []
    if plan.click is not None:
        parts.append(f"click {plan.click[0]:.0f},{plan.click[1]:.0f}")
    if plan.move:
        parts.append("+".join(plan.move[:1]) + " 500")
    if plan.act:
        parts.append(plan.act)
    plan.prog, plan.do = parse_do("; ".join(parts))


def parse_score(s: str):
    """The first number in the SCORE field ('1,250', '$390', 'Score: 12') as a float, or None."""
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", s or "")
    if not m or (s or "").strip().lower().startswith("none"):
        return None
    try:
        v = float(m.group(0).replace(",", ""))
    except ValueError:
        return None
    return v if math.isfinite(v) else None


_GOAL_WORDS = (("right", "ArrowRight"), ("left", "ArrowLeft"), ("up", "ArrowUp"), ("down", "ArrowDown"),
               ("forward", "ArrowRight"), ("climb", "ArrowUp"), ("descend", "ArrowDown"))
_GOAL_ACTS = ("jump", "shoot", "fire", "attack", "flap", "boost")
_WASD = {"ArrowUp": "w", "ArrowLeft": "a", "ArrowDown": "s", "ArrowRight": "d"}


def complete_play(plan: Plan | None, prev: Plan | None, info: dict, stalled: bool = False, rng=None):
    """own6 (ours): a play plan with no MOVE, ACT or CLICK leaves the actor nothing to carry out, and the self-checks
    of own4-2 and own5-1 showed the model gives one even when told not to. Fill it, in this order:
      1. 'goal': the direction / action words of its own GOAL ('Move right to collect stars' -> ArrowRight);
      2. 'prev': the controls of the previous play plan of this game, if under FILL_PREV_S old and the score is not
         stalled (a stalled score means those controls are not working);
      3. 'explore': one move key from the brief's key set, different from the previous plan's first key (a click
         spot instead in a mouse-only game), plus Space when the brief names jump / space.
    Returns the same Plan object (filled in place, .filled set) or the input unchanged when nothing is needed."""
    if plan is None or plan.phase != "play" or not plan.empty():
        return plan
    rng = rng or random
    b = Brief(info or {})
    wasd = b.wasd and not b.arrows
    g = (plan.goal or "").lower()
    move = []
    for w, k in _GOAL_WORDS:
        if re.search(r"\b" + w + r"\b", g):
            k = _WASD.get(k, k) if wasd else k
            if k not in move:
                move.append(k)
    act = None
    if any(re.search(r"\b" + w, g) for w in _GOAL_ACTS):
        act = "Space" if (b.space or b.jump or not b.named_keys) else b.named_keys[0]
    if move or act:
        plan.move, plan.act, plan.filled = tuple(move[:2]), act, "goal"
        return plan
    if (prev is not None and prev.phase == "play" and not prev.empty() and prev.game == plan.game
            and plan.made_at - prev.made_at <= FILL_PREV_S and not stalled):
        plan.move, plan.act, plan.click, plan.filled = prev.move, prev.act, prev.click, "prev"
        return plan
    if (b.clicks or b.mouse_aim) and not (b.arrows or b.wasd):     # a mouse game: explore with a click spot
        plan.click = (rng.uniform(20, 80), rng.uniform(25, 85))
        plan.act = "Space" if (b.space or b.jump) else None
        plan.filled = "explore"
        return plan
    keys = b.move_keys()
    if prev is not None and prev.move and len(keys) > 1:
        keys = [k for k in keys if k != prev.move[0]] or keys
    plan.move = (rng.choice(keys),)
    plan.act = "Space" if (b.space or b.jump) else None
    plan.filled = "explore"
    return plan


class Progress:
    """own5, the progress loop (ours): what followed each of the planner's recent plans, fed back to it.

    The planner sees one screenshot at a time and, up to own4, never learned whether its plans worked. Here every
    answer also reads the score on the screen (SCORE line). Consecutive plans with the same controls form one span;
    when a span ends we note what followed it: the score change from its first reading to the next span's first
    reading, or that the game ended (play -> over) or a menu came up. The last HIST_N spans go into the next request.
    While a score is on the screen and has not risen for NO_GAIN_S game seconds, the request says so and asks for
    different controls, and the sampling temperature goes up (TEMP_STALL) so the answer can change."""

    def __init__(self):
        self.spans: list = []          # dicts: key, short, t0, score0, phase, outcome (None while running)
        self.best = None               # highest score read this game
        self.last_gain_t = None        # game time of the last rise (or of the first reading)
        self.readings = 0
        self.lost = 0

    def add(self, plan: Plan, still: bool = False, change=None):
        """change (own7): percent of the screen the previous program changed, for its outcome line."""
        t, sc = plan.made_at, plan.score
        if sc is not None:
            self.readings += 1
            if self.best is None or sc > self.best:
                self.best = sc
                self.last_gain_t = t
        cur = self.spans[-1] if self.spans else None
        if cur is not None and cur["key"] == plan.key() and not plan.prog:   # own7: every program gets its own line
            if cur["score0"] is None:
                cur["score0"] = sc
            return
        if cur is not None:
            if cur["phase"] == "play" and plan.phase == "over":
                cur["outcome"] = "the game was lost or ended (result screen)"
                self.lost += 1
            elif cur["phase"] == "play" and plan.phase == "menu":
                cur["outcome"] = "a menu screen came up"
            elif cur["score0"] is not None and sc is not None:
                d = sc - cur["score0"]
                cur["outcome"] = (f"score {cur['score0']:g} -> {sc:g} ({d:+g})" if d else
                                  f"score unchanged at {sc:g}")
            else:
                cur["outcome"] = "screen still" if still else "no score read"
            cur["dur"] = max(0.0, t - cur["t0"])
            if change is not None:
                what = "nothing changed on the screen" if change <= DEAD_PCT else f"{change:.1f}% of the screen changed"
                cur["outcome"] = what if cur["outcome"] in ("no score read", "screen still") else f"{cur['outcome']}, {what}"
        self.spans.append({"key": plan.key(), "short": plan.short(), "t0": t, "score0": sc, "phase": plan.phase,
                           "outcome": None})
        del self.spans[:-(HIST_N + 1)]

    def stall_s(self, now: float):
        """Seconds without a score rise, when a score has been read at least twice; else None."""
        if self.readings < 2 or self.last_gain_t is None:
            return None
        return max(0.0, now - self.last_gain_t)

    def stalled(self, now: float) -> bool:
        s = self.stall_s(now)
        return s is not None and s >= (STALL_DIRECT_S if DIRECT else NO_GAIN_S)

    def lines(self, now: float) -> list:
        done = [s for s in self.spans if s["outcome"] is not None][-HIST_N:]
        out = []
        if done:
            out.append(f"Results of your recent {'programs' if DIRECT else 'plans'} (oldest first):")
            for s in done:
                out.append(f"- at {s['t0']:.0f} s for {s.get('dur', 0):.0f} s: {s['short']} -> {s['outcome']}")
        if self.lost:
            out.append(f"Games lost so far: {self.lost}.")
        st = self.stall_s(now)
        if DIRECT:
            if st is not None and st >= STALL_DIRECT_S:
                out.append(f"The score ({self.best:g}) has not risen for {st:.0f} s: try another way to score.")
        elif st is not None and st >= NO_GAIN_S:
            out.append(f"The score ({self.best:g}) has not risen for {st:.0f} s: your recent plans are not working. "
                       "Give different MOVE, ACT or CLICK than above.")
        return out


def jpeg_for_llm(jpeg: bytes, side: int = IMG_SIDE) -> str | None:
    if Image is None or not jpeg:
        return None
    try:
        im = Image.open(io.BytesIO(jpeg)).convert("RGB")
        s = side / max(im.size)
        if s < 1:
            im = im.resize((max(1, int(im.size[0] * s)), max(1, int(im.size[1] * s))))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


class HttpBackend:
    """An OpenAI-compatible chat endpoint (the served LLM is a component; the request is ours)."""

    def __init__(self, url: str, model: str, timeout: float = 15.0,
                 max_tokens: int = 200 if DIRECT else 110):
        self.url, self.model, self.timeout, self.max_tokens = url.rstrip("/"), model, timeout, max_tokens

    def ask(self, system: str, user: str, image_b64: str | None, temperature: float = TEMP_BASE) -> str:
        content = [{"type": "text", "text": user}]
        for b64 in (image_b64 if isinstance(image_b64, (list, tuple)) else [image_b64]):   # own7 sends two frames
            if b64:
                content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}})
        body = {"model": self.model, "max_tokens": self.max_tokens, "temperature": float(temperature),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.loads(r.read().decode())
        return out["choices"][0]["message"].get("content") or ""


class DummyBackend:
    """A fake planner for CPU tests: waits `latency` seconds (+-30%), then answers from the brief alone (keys it
    names, random click spots), and about 1 answer in 10 is malformed, to exercise the parser and the fallbacks;
    own6: about 15% of its play answers give no MOVE, ACT or CLICK."""

    def __init__(self, latency: float = 0.8, seed: int = 7):
        self.latency, self.rng = latency, random.Random(seed)

    def ask(self, system: str, user: str, image_b64: str | None, temperature: float = TEMP_BASE) -> str:
        r = self.rng
        time.sleep(max(0.0, self.latency * r.uniform(0.7, 1.3)))
        if system is SYSTEM_PROMPT_DIRECT:
            return self._direct(user)
        if r.random() < 0.1:
            return r.choice(["", "I think you should move right.", "PHASE: ???\nMOVE: teleport", "<think>hmm"])
        t = user.lower()
        keys = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]
        if "wasd" in t and "arrow" not in t:
            keys = ["a", "d", "w", "s"]
        move = "+".join(r.sample(keys, r.choice([1, 1, 2])))
        act = "Space" if "space" in t else ("Enter" if "enter" in t else "none")
        click = f"{r.randint(20, 80)},{r.randint(25, 85)}" if "click" in t and r.random() < 0.6 else "none"
        phase = r.choice(["play"] * 6 + ["menu", "over"])
        self.score = getattr(self, "score", 0) + (r.choice([0, 0, 10]) if phase == "play" else 0)
        score = "none" if r.random() < 0.2 else f"{self.score:,}"
        if phase == "play" and r.random() < 0.15:     # own6: empty play answers, as the real model gives some
            move, act, click = "none", "none", "none"
        return (f"PHASE: {phase}\nMOVE: {move}\nACT: {act}\nCLICK: {click}\nGOAL: try the {move} direction\n"
                f"SCORE: {score}")


    def _direct(self, user: str) -> str:
        """own7: a five-line answer with a random program from the brief's inputs; 1 in 10 malformed."""
        r = self.rng
        if r.random() < 0.1:
            return r.choice(["", "I would move right.", "PHASE: play\nDO: teleport 50; ???", "PHASE: play\nGOAL: go left\nDO: none"])
        t = user.lower()
        keys = ["w", "a", "s", "d"] if "wasd" in t and "arrow" not in t else ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"]
        xy = lambda: f"{r.randint(15, 85)},{r.randint(20, 85)}"
        pool = [lambda: f"{r.choice(keys)} {r.choice([200, 400, 700])}", lambda: f"{r.choice(keys)} x{r.randint(1, 4)}"]
        if "space" in t:
            pool += [lambda: "Space", lambda: f"{r.choice(keys)}+Space 300"]
        if "click" in t or "mouse" in t:
            pool += [lambda: f"click {xy()}", lambda: f"{r.choice(keys)}+click {xy()} 400"]
        do = "; ".join(r.choice(pool)() for _ in range(r.randint(1, 4)))
        self.score = getattr(self, "score", 0) + r.choice([0, 0, 0, 10])
        return (f"PHASE: {r.choice(['play'] * 8 + ['menu', 'over'])}\nSEE: player left, goal right\nGOAL: explore\nDO: {do}\n"
                f"SCORE: {'none' if r.random() < 0.2 else self.score}")


def make_backend(spec: str | None):
    spec = (spec or "off").strip()
    if spec.startswith("dummy"):
        lat = float(spec.split(":", 1)[1]) if ":" in spec else 0.8
        return DummyBackend(lat)
    if spec.startswith("http"):
        return HttpBackend(spec, os.environ.get("GGA_OWN_MODEL", "default"))
    return None


def probe_frames():
    """Synthetic screens for the start-up self-check (no game is running in the commit run): a title screen with a
    PLAY button, a play screen with a player and a target, a result screen. JPEG bytes, 1600x900 like the harness."""
    if Image is None:
        return []
    from PIL import ImageDraw
    out = []
    for kind in ("menu", "play", "over"):
        im = Image.new("RGB", (1600, 900), (18, 22, 40))
        d = ImageDraw.Draw(im)
        if kind == "menu":
            d.text((700, 250), "SPACE QUEST", fill=(255, 255, 255))
            d.rectangle([680, 480, 920, 560], fill=(40, 160, 80))
            d.text((770, 510), "PLAY", fill=(255, 255, 255))
        elif kind == "play":
            d.rectangle([300, 600, 360, 660], fill=(240, 200, 40))      # the player
            d.ellipse([1200, 300, 1260, 360], fill=(220, 60, 60))       # a target
            d.text((40, 30), "SCORE 120", fill=(255, 255, 255))
        else:
            d.text((700, 300), "GAME OVER", fill=(255, 80, 80))
            d.rectangle([680, 480, 920, 560], fill=(60, 60, 160))
            d.text((750, 510), "RETRY", fill=(255, 255, 255))
        b = io.BytesIO()
        im.save(b, "JPEG", quality=85)
        out.append(b.getvalue())
    return out


def probe(backend, n: int = 12, frames=None, info=None) -> dict:
    """Ask the backend n times exactly as the slow layer does (same prompt, state text, image size, parser) and
    return the counts: asked, parsed, failed (exception or unusable answer), latency median / p90 / max, the first
    errors and answers. Used by the kernel's start-up self-check in the commit run, where the log is visible."""
    frames = frames if frames is not None else probe_frames()
    info = info or {"description": "Collect stars and avoid the red enemies. The score is shown at the top.",
                    "controls": "Press Space or click PLAY to start. Arrow keys move. Space jumps."}
    st = {"asked": 0, "parsed": 0, "failed": 0, "errors": [], "samples": [], "lat": [], "scores": [],
          "empty_play": 0, "filled": [], "do": [], "do_play": [],
          "direct": DIRECT}
    prev = None
    prog = Progress()
    for i in range(n):
        frame = frames[i % len(frames)] if frames else None
        notes = {"elapsed": 5.0 * i, "total": 600, "still": i % 3 == 2, "stucks": i // 3, "restarts": 0}
        t0 = time.monotonic()
        try:
            stalled = PROGRESS and prog.stalled(notes["elapsed"])
            if DIRECT:
                notes.update(moving=i % 2 == 0, dead=0, start=0.8, two="the screen before your last program" if frame else "")
                img = [jpeg_for_llm(frame, IMG_SIDE_PREV), jpeg_for_llm(frame, IMG_SIDE_NOW)] if frame else None
                user = build_direct_text(info, notes, prog.lines(notes["elapsed"]))
            else:
                img = jpeg_for_llm(frame) if frame else None
                user = build_user_text(info, prev, notes, prog.lines(notes["elapsed"]))
            text = backend.ask(system_prompt(), user, img, TEMP_STALL if stalled else TEMP_BASE)
            plan = parse_plan(text, 0, notes["elapsed"])
            if DIRECT and plan is not None:
                st["do"].append(plan.do)
                if plan.phase == "play":      # does the model write a program of its own on a play screen?
                    st["do_play"].append(bool(plan.prog))
                    if not plan.prog and plan.empty():
                        st["empty_play"] += 1
                        complete_play(plan, prev, info, stalled, random.Random(i))
                        st["filled"].append(plan.filled)
                    if not plan.prog:
                        prog_from_plan(plan)
                if not plan.prog:             # nothing to play, as in the slow layer
                    plan = None
            if plan is not None and plan.phase == "play" and plan.empty() and not plan.prog:
                st["empty_play"] += 1
                complete_play(plan, prev, info, stalled, random.Random(i))
                st["filled"].append(plan.filled)
            if plan is not None:
                prog.add(plan, notes["still"])
                st["scores"].append(plan.score)
            if len(st["samples"]) < 3:
                st["samples"].append(str(text)[:400])
        except Exception as e:
            plan = None
            if len(st["errors"]) < 3:
                st["errors"].append(f"{type(e).__name__}: {e}"[:200])
        st["lat"].append(round(time.monotonic() - t0, 3))
        st["asked"] += 1
        if plan is None:
            st["failed"] += 1
        else:
            st["parsed"] += 1
            prev = plan
    lat = sorted(st["lat"])
    st["lat_med"] = lat[len(lat) // 2] if lat else None
    st["lat_p90"] = lat[min(len(lat) - 1, int(0.9 * len(lat)))] if lat else None
    st["lat_max"] = lat[-1] if lat else None
    st["parse_rate"] = round(st["parsed"] / max(1, st["asked"]), 3)
    return st


def trace(game, before, frame, user, text, plan, dt):
    """Practice only (OWN_TRACE=dir, unset in the submission): every request with its answer, and the frame it was
    about for the first 12 and then every 5th, so that wrong readings can be told from wrong execution."""
    d = os.environ.get("OWN_TRACE")
    if not d:
        return
    try:
        os.makedirs(d, exist_ok=True)
        n = TRACE_N[game] = TRACE_N.get(game, 0) + 1
        name = f"g{game:02d}_{n:04d}"
        if n <= 12 or n % 5 == 0:
            for tag, jpg in (("a", before), ("b", frame)):
                if jpg:
                    with open(os.path.join(d, f"{name}{tag}.jpg"), "wb") as f:
                        f.write(jpg)
        row = {"n": name, "dt": round(dt, 2), "text": text, "phase": plan.phase if plan else None,
               "score": plan.score if plan else None, "user": user if n <= 3 or n % 25 == 0 else None}
        with open(os.path.join(d, "trace.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
    except Exception:
        pass


TRACE_N: dict = {}


class Planner:
    """The slow layer: one background thread, at most one request in flight. step() hands it the newest frame and
    notes (never waits); the thread asks the backend when PLAN_EVERY_S has passed or an urgent event came (a new
    game, a stuck screen) and publishes the parsed Plan. Plans from an older game are dropped."""

    def __init__(self, backend):
        self.backend = backend
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.game = 0
        self.info: dict = {}
        self.frame = None
        self.notes: dict = {}
        self.plan: Plan | None = None
        self.last_ask = 0.0
        self.urgent = False
        self.inflight = False
        self.retry_at = 0.0             # own7: wall time before which no new request goes out (after a failure)
        self.before = None              # own7: the first of the two frames
        self.stats = {"asked": 0, "parsed": 0, "failed": 0, "lat": [], "scored": 0, "stalled": 0, "filled": 0}
        self.progress = Progress()
        self.rng = random.Random(4242)
        self.thread = None
        if backend is not None:
            self.thread = threading.Thread(target=self._loop, name="planner", daemon=True)
            self.thread.start()

    def new_game(self, game: int, info: dict):
        with self.lock:
            self.game, self.info, self.plan, self.frame, self.urgent = game, dict(info or {}), None, None, not DIRECT
            self.before = None
            self.stats = {"asked": 0, "parsed": 0, "failed": 0, "lat": [], "scored": 0, "stalled": 0, "filled": 0}
            self.progress = Progress()
        self.wake.set()

    def feed(self, jpeg: bytes, notes: dict, urgent: bool = False):
        with self.lock:
            self.frame, self.notes = jpeg, dict(notes)
            self.urgent = self.urgent or urgent
        if urgent or time.monotonic() - self.last_ask >= PLAN_EVERY_S:
            self.wake.set()

    def ask(self, before, jpeg: bytes, notes: dict) -> bool:
        """own7: one request for a program now, unless one is running or the last one just failed."""
        with self.lock:
            if self.backend is None or self.inflight or self.urgent or time.monotonic() < self.retry_at:
                return False
            self.before, self.frame, self.notes, self.urgent = before, jpeg, dict(notes), True
        self.wake.set()
        return True

    def lead(self) -> float:
        """own7: game seconds from a screenshot to the first input of the answer to it: the p80 answer time rounded up
        to the grid point that sees the answer, plus the grid point at which the reply takes effect."""
        with self.lock:
            v = sorted(self.stats["lat"][-15:])
        lat = v[min(len(v) - 1, int(0.8 * len(v)))] if v else 0.6
        return GRID_S * (math.ceil(min(lat, 3.0) / GRID_S - 1e-9) + 1)

    def current(self):
        with self.lock:
            return self.plan

    def _loop(self):
        while True:
            self.wake.wait(timeout=PLAN_EVERY_S)
            self.wake.clear()
            with self.lock:
                frame, notes, info, game, prev = self.frame, self.notes, self.info, self.game, self.plan
                before = self.before
                due = self.urgent or (not DIRECT and time.monotonic() - self.last_ask >= PLAN_EVERY_S)
                if frame is None or not due:
                    continue
                self.urgent = False
                self.inflight = True
                prog = self.progress
                now = notes.get("elapsed", 0.0)
                stalled = PROGRESS and prog.stalled(now)
                if DIRECT:
                    stalled = stalled or notes.get("dead", 0) >= DEAD_HINT
                    user = build_direct_text(info, notes, prog.lines(now))
                else:
                    user = build_user_text(info, prev, notes, prog.lines(now))
            self.last_ask = t0 = time.monotonic()
            text, plan = "", None
            try:
                img = ([jpeg_for_llm(before, IMG_SIDE_PREV), jpeg_for_llm(frame, IMG_SIDE_NOW)] if DIRECT
                       else jpeg_for_llm(frame))
                text = self.backend.ask(system_prompt(), user, img, TEMP_STALL if stalled else TEMP_BASE)
                plan = parse_plan(text, game, notes.get("elapsed", 0.0))
                if plan is not None and plan.phase == "play" and plan.empty() and not plan.prog:
                    complete_play(plan, prev if (prev is not None and prev.game == game) else None, info, stalled,
                                  self.rng)
                    if DIRECT:
                        prog_from_plan(plan)
                elif DIRECT and plan is not None and not plan.prog:      # the old lines without a DO, or a menu's
                    prog_from_plan(plan)
                if FIX9 and DIRECT and plan is not None:
                    plan.img = frame
                    if plan.track is not None:
                        if not plan.prog:
                            plan.prog, plan.do = parse_do("wait 300")
                        plan.do = track_short(plan.track) + "; " + plan.do
                if DIRECT and plan is not None and not plan.prog:
                    plan = None
            except Exception as e:  # a dead server or a timeout: the fast layer plays on
                text = f"error {type(e).__name__}"
            dt = time.monotonic() - t0
            trace(game, before, frame, user, text, plan, dt)
            with self.lock:
                self.inflight = False
                if plan is None:                   # a dead server refuses at once; a bad answer is asked again soon
                    self.retry_at = time.monotonic() + (PLAN_EVERY_S if text.startswith("error ") else 0.0)
                if game != self.game:
                    continue
                self.stats["asked"] += 1
                self.stats["lat"].append(round(dt, 3))
                if plan is None:
                    self.stats["failed"] += 1
                else:
                    self.stats["parsed"] += 1
                    self.stats["scored"] += plan.score is not None
                    self.stats["stalled"] += bool(stalled)
                    self.stats["filled"] += plan.filled is not None
                    if prog is self.progress:
                        prog.add(plan, bool(notes.get("still")), notes.get("change"))
                    self.plan = plan


# ---- own9: the reflex layer (ours) ----------------------------------------------------------------------------
# The LLM answers about once a second; a game that needs aim, a catch or a flap within 0.2 s loses that second
# (cloud oracle bench 12-26: perfect reading with a 1.0 s answer delay 5 bricks / 0 gaps, 0.05 s delay 47 / 8).
# So the LLM may add a TRACK line naming WHERE its character is and WHAT it should follow; our controller then finds
# both on every frame by their colour (generic: the colour patch at the named point, followed as a connected blob of
# that colour, nearest to where it was going) and presses the movement keys every grid point until the next answer.
# Nothing is specific to a game: it acts only when an answer carries a TRACK line it can lock onto, and falls back to
# the answer's DO program (own8) when it cannot find the character or loses it. Switch: OWN_FIX9=0 restores own8.
try:
    import numpy as np
    from scipy import ndimage as ndi
except Exception:  # pragma: no cover  (no numpy / scipy: the layer stays off and own8 plays)
    np = ndi = None

RX_SIDE = 400          # long side of the frame the controller looks at (a JPEG draft decode, a few ms)
RX_BG = 60             # L1 colour distance from the background that counts as "something"
RX_TOL = 95            # L1 colour distance that counts as the same object (a sprite may change shade when hit)
RX_LOST = 3            # grid points without a fix before the controller hands back to the DO program
RX_MS = 250            # a hold slightly longer than a grid point, so the next decision lands while it still runs
_TRACK_FORM = re.compile(r"\b(to|toward|towards|under|over|height|level|follow|reach)\b", re.I)


def parse_track(text: str):
    """The TRACK line as {'me': (x, y), 'mode': 'to'|'under'|'height', 'tgt': (x, y) | None, 'h': y | None,
    'flap': key | None, 'jump': key | None, 'avoid': bool}, or None ('none', no 'me' point, or unreadable)."""
    t = (text or "").strip()
    if not t or t.lower().startswith(("none", "-", "n/a", "no")):
        return None
    pairs = [(float(a), float(b)) for a, b in _PAIR.findall(t)]
    if not pairs or not all(0 <= a <= 100 and 0 <= b <= 100 for a, b in pairs):
        return None
    m = _TRACK_FORM.search(t)
    word = (m.group(1).lower() if m else "to")
    mode = {"under": "under", "over": "under", "height": "height", "level": "height"}.get(word, "to")
    r = {"me": pairs[0], "mode": mode, "tgt": None, "h": None, "flap": None, "jump": None,
         "avoid": re.search(r"\bavoid|\bdodge", t, re.I) is not None}
    if mode == "height":
        mh = re.search(r"(?:height|level)\s*(?:of|at|=|:)?\s*" + _NUM, t, re.I)
        if mh and 0 <= float(mh.group(1)) <= 100:
            r["h"] = float(mh.group(1))
        elif len(pairs) > 1:
            r["h"] = pairs[1][1]
        else:
            return None
    else:
        if len(pairs) < 2:
            return None
        r["tgt"] = pairs[1]
    for kind in ("flap", "jump"):
        mk = re.search(r"\b" + kind + r"\s+(\S+)", t, re.I)
        if mk:
            k = prog_key(mk.group(1))
            if k:
                r[kind] = k
    return r


def track_short(tr) -> str:
    if not tr:
        return ""
    s = f"TRACK me {tr['me'][0]:.0f},{tr['me'][1]:.0f} "
    s += f"height {tr['h']:.0f}" if tr["mode"] == "height" else f"{tr['mode']} {tr['tgt'][0]:.0f},{tr['tgt'][1]:.0f}"
    return s + "".join(f" {k} {tr[k]}" for k in ("flap", "jump") if tr[k]) + (" avoid" if tr["avoid"] else "")


def rx_frame(jpeg: bytes):
    """The frame as an int16 RGB array about RX_SIDE wide, or None."""
    if np is None or Image is None or not jpeg:
        return None
    try:
        im = Image.open(io.BytesIO(jpeg))
        w, h = im.size
        im.draft("RGB", (max(1, w * RX_SIDE // max(w, h)), max(1, h * RX_SIDE // max(w, h))))
        im = im.convert("RGB")
        if max(im.size) > RX_SIDE * 1.5:
            im = im.resize((RX_SIDE, max(1, im.size[1] * RX_SIDE // im.size[0])))
        return np.asarray(im, dtype=np.int16)
    except Exception:
        return None


def rx_bg(a):
    """The background colour: the commonest colour (16 levels a channel)."""
    q = (a >> 4).astype(np.int32)
    idx = (q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]).ravel()
    b = int(np.bincount(idx, minlength=4096).argmax())
    sel = idx == b
    return a.reshape(-1, 3)[sel].mean(0)


def rx_blobs(a, col, tol=RX_TOL, box=None):
    """Connected blobs of colour col: list of [x, y, size, w, h] (pixels of the small frame; x, y the box centre).
    box = (x0, y0, x1, y1) looks only there (a few times cheaper than the whole frame)."""
    x0 = y0 = 0
    if box is not None:
        H, W = a.shape[:2]
        x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
        x1, y1 = min(W, int(box[2]) + 1), min(H, int(box[3]) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return []
        a = a[y0:y1, x0:x1]
    mask = np.abs(a - col).sum(-1) < tol
    lab, n = ndi.label(mask)
    if n == 0 or n > 400:             # none, or a texture of that colour everywhere: not a trackable thing
        return []
    size = np.bincount(lab.ravel(), minlength=n + 1)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is not None and size[i] >= 2:
            out.append([x0 + (sl[1].start + sl[1].stop - 1) / 2, y0 + (sl[0].start + sl[0].stop - 1) / 2,
                        float(size[i]), sl[1].stop - sl[1].start, sl[0].stop - sl[0].start])
    return out


def rx_seed(a, bg, x, y):
    """The colour of the thing at (x, y): among the pixels near the point that are not background, the colour bin
    with the most weight (closer pixels weigh more); its mean colour. Looks wider once. None if nothing is there."""
    H, W = a.shape[:2]
    for r in (max(4, W // 40), max(8, W // 14)):
        x0, x1, y0, y1 = max(0, int(x) - r), min(W, int(x) + r + 1), max(0, int(y) - r), min(H, int(y) + r + 1)
        win = a[y0:y1, x0:x1]
        far = np.abs(win - bg).sum(-1) > RX_BG
        if far.sum() < 2:
            continue
        yy, xx = np.nonzero(far)
        px = win[yy, xx]
        wgt = 1.0 / (1.0 + np.hypot(xx + x0 - x, yy + y0 - y))
        q = (px >> 5).astype(np.int32)
        bins = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
        best = int(np.bincount(bins, weights=wgt).argmax())
        return px[bins == best].mean(0)
    return None


class RxObj:
    """One followed thing: its colour, size, position and velocity (small-frame pixels, game seconds)."""

    def __init__(self, col, x, y, size, w, h, t):
        self.col, self.x, self.y, self.size, self.w, self.h, self.t = col, x, y, size, w, h, t
        self.vx = self.vy = 0.0
        self.lost = 0
        self.hist: deque = deque(maxlen=4)
        self.hist.append((t, x, y))

    def fix(self, a, t, anywhere=False, maxjump=None):
        dt = max(1e-3, t - self.t)
        px, py = self.x + self.vx * dt, self.y + self.vy * dt
        W = a.shape[1]
        maxjump = maxjump if maxjump is not None else W * (0.06 + 0.5 * dt)
        r = maxjump + max(self.w, self.h)
        ok = lambda b: 0.3 <= b[2] / max(1.0, self.size) <= 3.5
        bl = [b for b in rx_blobs(a, self.col, box=(px - r, py - r, px + r, py + r)) if ok(b)]
        if not bl and anywhere:
            bl = [b for b in rx_blobs(a, self.col) if ok(b)]
        best = min(bl, key=lambda b: math.hypot(b[0] - px, b[1] - py), default=None)
        if best is not None and math.hypot(best[0] - px, best[1] - py) > maxjump:
            best = best if anywhere else None
            jumped = True
        else:
            jumped = False
        if best is None:
            self.lost += 1
            return False
        x, y = best[0], best[1]
        if jumped:
            self.vx = self.vy = 0.0
            self.hist.clear()
        else:
            self.vx, self.vy = (x - self.x) / dt, (y - self.y) / dt
        self.x, self.y, self.t, self.lost = x, y, t, 0
        self.size = 0.8 * self.size + 0.2 * best[2]
        self.w, self.h = best[3], best[4]
        self.hist.append((t, x, y))
        return True


class Reflex:
    """own9: follows the TRACK line of the latest answer every grid point (see the notes above parse_track)."""

    def __init__(self, brief):
        self.brief = brief
        self.plan = None              # the answer whose TRACK is followed
        self.failed = None            # an answer whose TRACK could not be locked onto (not tried again)
        self.me = self.tgt = None
        self.tr = None
        self.prev = None              # the previous small frame
        self.bg = None
        self.keys = None              # the keys our last action held
        self.dec: deque = deque(maxlen=2)   # our last two decisions (keys, ms): one runs now, one ran last interval
        self.speed = {}               # px/s our movement keys move the character, per axis
        self.g = None                 # px/s^2 the character falls by itself (flap / jump games)
        self.flaps: deque = deque(maxlen=8)   # game times our flaps landed
        self.vf = None                # px/s a flap gives (negative = up)
        self.gap_y = None
        self.haz = []                 # moving things near the character on the last frame (centres)
        self.haz_v = []               # the same with velocities and sizes (own9b dodge)
        self.parked = 0               # own9b: grid points in a row the character sat on its target
        self.ground_y = None          # platformer: the height of the last take-off, and jumps from there in a row
        self.jumps_here = 0
        self.runup = (0.0, 0)         # (until, direction): walk away from the target to take a run-up
        self.took_off, self.air = None, None   # platformer: our last jump's take-off time, the learned airtime
        self.blocked = 0
        self.n = 0
        self.pressed = 0              # grid points our movement keys were held under the current lock
        self.why = ""

    def off(self):
        self.plan, self.me, self.tgt, self.tr = None, None, None, None

    def active(self):
        return self.plan is not None

    def engage(self, plan, now_jpeg, t):
        """Lock onto the TRACK of a fresh answer: colours from the frame the LLM saw, positions found again on the
        frame now. Keeps following the same character when its colour matches the one already followed."""
        tr = plan.track
        a0, a = rx_frame(plan.img or now_jpeg), rx_frame(now_jpeg)
        b = self.brief
        keyed = b is not None and (b.arrows or b.wasd or re.search(r"\b(left|right|up|down)\b", b.text) is not None
                                   or any(k in MOVE_KEYS for st in plan.prog for k in st.get("keys") or [])
                                   or tr is not None and (tr["flap"] or tr["jump"]))
        if tr is None or a0 is None or a is None or not keyed or b.step_keys:
            self.failed, self.why = plan, "no movement keys in this game"
            return False
        H, W = a.shape[:2]
        bg = rx_bg(a0)
        mx, my = tr["me"][0] / 100 * W, tr["me"][1] / 100 * H
        col = rx_seed(a0, bg, mx, my)
        if col is None:
            self.failed, self.why = plan, "no character at the TRACK point"
            return False
        age = max(0.2, t - plan.made_at)
        if self.me is not None and float(np.abs(self.me.col - col).sum()) < RX_TOL:
            me = self.me
        else:
            me = RxObj(col, mx, my, 30.0, 6, 6, plan.made_at)
            for b in rx_blobs(a0, col):            # its size on the frame the LLM saw
                if math.hypot(b[0] - mx, b[1] - my) < W / 14:
                    me.x, me.y, me.size, me.w, me.h = b[0], b[1], b[2], b[3], b[4]
                    break
            me.t = t - age
            if not me.fix(a, t, maxjump=W * (0.08 + 0.4 * age)):
                self.failed, self.why = plan, "character not found again"
                return False
        tgt = None
        if tr["mode"] != "height":
            tx, ty = tr["tgt"][0] / 100 * W, tr["tgt"][1] / 100 * H
            tcol = rx_seed(a0, bg, tx, ty)
            if tcol is not None:
                if self.tgt is not None and float(np.abs(self.tgt.col - tcol).sum()) < RX_TOL and self.tgt.lost == 0:
                    tgt = self.tgt
                else:
                    tgt = RxObj(tcol, tx, ty, 20.0, 4, 4, t - age)
                    for b in rx_blobs(a0, tcol):
                        if math.hypot(b[0] - tx, b[1] - ty) < W / 14:
                            tgt.x, tgt.y, tgt.size, tgt.w, tgt.h = b[0], b[1], b[2], b[3], b[4]
                            break
                    if not tgt.fix(a, t, anywhere=True):
                        tgt = None
            if tgt is None:
                self.failed, self.why = plan, "target not found"
                return False
        self.plan, self.tr, self.me, self.tgt, self.bg = plan, tr, me, tgt, bg
        self.prev = a
        self.why = "locked"
        return True

    # ---- control ----
    def _keys(self):
        mk = self.brief.move_keys() if self.brief is not None else list(MOVE_KEYS[:4])
        return {"up": mk[0], "down": mk[1], "left": mk[2], "right": mk[3]}

    def _hold(self, keys, ms):
        self.keys = sorted(set(keys))
        self.dec.append((self.keys, int(ms) if keys else 0))
        if not keys:                  # release whatever the last hold still presses
            return Action("sequence", {"steps": [{"keys": [], "duration_ms": 50}]}, {"fam": "reflex", "plan": self.why})
        return Action("sequence", {"steps": [{"keys": self.keys, "duration_ms": int(ms)}, {"keys": [], "duration_ms": 0}]},
                      {"fam": "reflex", "plan": self.why})

    def _learn(self, me):
        """How fast the movement keys move the character. An input decided at one grid point plays from the next one
        to the one after, so the velocity measured now (last grid point -> now) is that of the decision before last."""
        if len(self.dec) < 2 or not self.dec[0][0]:
            return
        keys, ms = self.dec[0]
        k = self._keys()
        for ax, (neg, pos), v in (("x", (k["left"], k["right"]), me.vx), ("y", (k["up"], k["down"]), me.vy)):
            s = (pos in keys) - (neg in keys)
            if s and v * s > 0 and ms >= 60:
                sp = abs(v) * GRID_S / (min(ms, 1000 * GRID_S) / 1000)
                self.speed[ax] = 0.6 * self.speed.get(ax, sp) + 0.4 * sp

    def _committed(self, W):
        """(dx, dy) the decision already sent (it plays until the next input of ours can land) will still move."""
        if not self.dec:
            return 0.0, 0.0
        keys, ms = self.dec[-1]
        k = self._keys()
        f = min(ms, 1000 * GRID_S) / 1000
        dx = ((k["right"] in keys) - (k["left"] in keys)) * self.speed.get("x", 0.3 * W) * f
        dy = ((k["down"] in keys) - (k["up"] in keys)) * self.speed.get("y", 0.3 * W) * f
        return dx, dy

    def _axis(self, ax, d, dead, W):
        """Keys and hold (ms) to cover d pixels on one axis."""
        if abs(d) <= dead:
            return [], 0
        k = self._keys()
        key = (k["right"] if d > 0 else k["left"]) if ax == "x" else (k["down"] if d > 0 else k["up"])
        sp = self.speed.get(ax, 0.3 * W)
        return [key], max(40, min(RX_MS, 1000 * abs(d) / max(1.0, sp)))

    def _intercept_x(self, a, me, tgt):
        """Where the target will cross the character's height, mirrored at the frame edges (paddle under a ball)."""
        W = a.shape[1]
        if tgt.vy * (me.y - tgt.y) <= 0 or abs(tgt.vy) < 1:
            return tgt.x + tgt.vx * 0.3
        tt = min(3.0, (me.y - tgt.y) / tgt.vy)
        x = tgt.x + tgt.vx * tt
        lo, hi = self.field[0], self.field[1]
        span = max(1.0, hi - lo)
        u = (x - lo) % (2 * span)
        return lo + (u if u <= span else 2 * span - u)

    def _hazard_push(self, a, me):
        """A push away from things that move near the character (not it, not its target)."""
        if self.prev is None or self.prev.shape != a.shape:
            return 0.0, 0.0
        H, W = a.shape[:2]
        r = int(W * 0.2)
        x0, y0 = max(0, int(me.x) - r), max(0, int(me.y) - r)
        x1, y1 = min(W, int(me.x) + r + 1), min(H, int(me.y) + r + 1)
        sub, psub = a[y0:y1, x0:x1], self.prev[y0:y1, x0:x1]
        far = np.abs(sub - self.bg).sum(-1) > RX_BG
        moved = np.abs(sub - psub).sum(-1) > RX_BG
        lab, n = ndi.label(far)
        if n == 0 or n > 400:
            return 0.0, 0.0
        idx = np.arange(1, n + 1)
        size = ndi.sum(far, lab, idx)
        mov = ndi.sum(moved, lab, idx)
        com = [(cy + y0, cx + x0) for cy, cx in ndi.center_of_mass(far, lab, idx)]
        R = W * 0.12
        fx = fy = 0.0
        now = []
        self.haz_v = []
        for (cy, cx), s, m in zip(com, size, mov):
            if s < 2 or s > 8 * me.size or m < 0.2 * s:
                continue
            if math.hypot(cx - me.x, cy - me.y) < max(me.w, me.h):
                continue                                # the character itself
            if self.tgt is not None and math.hypot(cx - self.tgt.x, cy - self.tgt.y) < max(3, self.tgt.w):
                continue
            now.append((cx, cy))
            pv = min(self.haz, key=lambda q: math.hypot(q[0] - cx, q[1] - cy), default=None)
            vx = vy = 0.0
            if pv is not None and math.hypot(pv[0] - cx, pv[1] - cy) < 0.08 * W:
                vx, vy = (cx - pv[0]) / GRID_S, (cy - pv[1]) / GRID_S
            self.haz_v.append((cx, cy, vx, vy, math.sqrt(s)))
            d = min(math.hypot(cx + vx * tt - me.x, cy + vy * tt - me.y) for tt in (0.0, 0.2, 0.4, 0.6))
            if d < R:                                   # closest approach over the next 0.6 s, if we stood still
                w = (R - d) / R
                hx, hy = cx + vx * 0.3, cy + vy * 0.3
                dd = max(1.0, math.hypot(me.x - hx, me.y - hy))
                fx += (me.x - hx) / dd * w
                fy += (me.y - hy) / dd * w
        self.haz = now
        return fx, fy

    def _dodge(self, me, mx, my, tx, ty, W):
        """own9b: of 8 directions and standing still, the one with the best progress toward the target over the next
        0.6 s minus the danger of passing near a moving thing (each moving on its measured velocity)."""
        sp = max(self.speed.get("x", 0.3 * W), 1.0)
        hit = 0.6 * max(me.w, me.h)
        best, bd = None, None
        d0 = math.hypot(tx - mx, ty - my)
        for ux, uy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (0.7, 0.7), (0.7, -0.7), (-0.7, 0.7), (-0.7, -0.7)):
            danger = 0.0
            for hx, hy, hvx, hvy, hr in self.haz_v:
                dm = min(math.hypot(mx + ux * sp * tt - hx - hvx * (tt + GRID_S), my + uy * sp * tt - hy - hvy * (tt + GRID_S))
                         for tt in (0.0, 0.2, 0.4, 0.6))
                safe = hit + hr + 0.04 * W
                if dm < safe:
                    danger += (safe - dm) / safe
            ex, ey = mx + ux * sp * 0.6, my + uy * sp * 0.6
            gain = (d0 - math.hypot(tx - ex, ty - ey)) / (sp * 0.6)
            v = gain - 3.0 * danger
            if bd is None or v > bd:
                best, bd = (ux, uy), v
        ux, uy = best
        if ux == 0 and uy == 0:
            return 0.0, 0.0
        return ux * W, uy * W

    def _gap(self, a, me):
        """The opening of the nearest obstacle ahead (to the right) of the character: the centre of the run of free
        rows closest to the height asked for, or None when nothing stands ahead."""
        H, W = a.shape[:2]
        x0, x1 = int(max(0, me.x - 2.5 * me.w)), int(min(W, me.x + 0.3 * W))
        if x1 - x0 < 4:
            return None
        band = np.abs(a[:, x0:x1] - self.bg).sum(-1) > RX_BG
        mecol = np.abs(a[:, x0:x1] - me.col).sum(-1) < RX_TOL
        band &= ~mecol
        top, bot = int(self.field[2]), int(self.field[3])
        colfill = band[top:bot].mean(0) if bot > top else band.mean(0)
        obst = colfill > 0.25
        if not obst.any():
            return None
        i = int(np.argmax(obst))
        j = i
        while j < len(obst) and obst[j]:
            j += 1
        if x0 + j < me.x - me.w:                        # already behind the character: look past it
            rest = obst[j:]
            if not rest.any():
                return None
            i = j + int(np.argmax(rest))
            j = i
            while j < len(obst) and obst[j]:
                j += 1
        rows = band[:, i:j].mean(1) < 0.2
        rows[:top] = False
        rows[bot:] = False
        runs, y = [], 0
        while y < H:
            if rows[y]:
                s = y
                while y < H and rows[y]:
                    y += 1
                if y - s >= 1.5 * me.h:
                    runs.append((s, y))
            y += 1
        if not runs:
            return None
        want = self.gap_y if self.gap_y is not None else self.tr["h"] / 100 * H if self.tr["h"] is not None else me.y
        s, e = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - want))
        return (s + e) / 2

    def act(self, jpeg, t):
        """The action for this grid point, or None when the character is lost (the DO program plays instead)."""
        a = rx_frame(jpeg)
        if a is None or self.plan is None:
            return None
        H, W = a.shape[:2]
        if self.n == 0 or not hasattr(self, "field"):
            far = np.abs(a - a[2, 2]).sum(-1) > 12        # the play field: what differs from the page's corner
            ys, xs = np.nonzero(far)
            self.field = (xs.min(), xs.max(), ys.min(), ys.max()) if len(xs) > 100 else (0, W - 1, 0, H - 1)
        self.n += 1
        if self.n % 25 == 0:
            self.bg = rx_bg(a)
        me, tgt, tr = self.me, self.tgt, self.tr
        if self.keys and not tr["flap"]:
            self.pressed += 1
        if self.pressed >= 10 and not self.speed:          # our keys never moved what we follow: not the character
            self.why = "the keys do not move it"
            self.failed = self.plan
            self.off()
            return None
        if not me.fix(a, t, anywhere=me.lost >= 2):
            if me.lost >= RX_LOST:
                self.why = "lost the character"
                self.failed = self.plan
                self.off()
                return None
            self.prev = a
            return self._hold([], 0)
        if tgt is not None:
            tgt.fix(a, t, anywhere=True)
        self._learn(me)
        k = self._keys()
        keys, ms = [], 0
        cdx, cdy = self._committed(W)
        mx, my = me.x + cdx, me.y + (cdy if not (tr["flap"] or tr["jump"]) else me.vy * GRID_S)
        if tr["mode"] == "height" or tr["flap"]:
            want = tr["h"] / 100 * H if tr["h"] is not None else (tgt.y if tgt is not None else me.y)
            if tr["avoid"]:
                gy = self._gap(a, me)
                if gy is not None:
                    self.gap_y = want = gy
            if tr["flap"]:
                return self._flap(a, me, want, t, tr["flap"])
            keys, ms = self._axis("y", want - my, max(2.0, 0.3 * me.h), W)
        elif tr["mode"] == "under":
            tx = self._intercept_x(a, me, tgt) if tgt is not None else me.x
            keys, ms = self._axis("x", tx - mx, max(2.0, 0.2 * me.w), W)
        else:                                               # to: reach the target
            tx, ty = tgt.x + tgt.vx * 0.3, tgt.y + tgt.vy * 0.3
            dx, dy = tx - mx, ty - my
            if VALVE and not tr["jump"]:                    # own9b: standing on the target and nothing happens: it is
                near = math.hypot(tgt.x - me.x, tgt.y - me.y) < 1.2 * max(me.w, me.h, tgt.w, tgt.h)
                self.parked = self.parked + 1 if near else 0       # not a thing to collect (a counter, a tile)
                if self.parked >= 8:
                    self.why, self.failed, self.parked = "target reached, nothing happened", self.plan, 0
                    self.off()
                    return None
            if tr["avoid"] and DODGE:
                self._hazard_push(a, me)
                if self.haz_v:
                    dx, dy = self._dodge(me, mx, my, tx, ty, W)
            elif tr["avoid"]:
                fx, fy = self._hazard_push(a, me)
                if fx or fy:
                    d = max(1.0, math.hypot(dx, dy))
                    dx, dy = dx / d + 2.5 * fx, dy / d + 2.5 * fy
                    dx, dy = dx * W * 0.2, dy * W * 0.2
            if tr["jump"]:                                  # a platformer: walk toward it, jump when it is above
                kx, msx = self._axis("x", dx, max(2.0, 0.3 * me.w), W)
                grounded = abs(me.vy) < 0.05 * H
                pushing = bool(self.keys) and any(kk in self.keys for kk in (k["left"], k["right"]))
                self.blocked = self.blocked + 1 if pushing and abs(me.vx) < 0.02 * W and grounded else 0
                if t < self.runup[0]:                       # take a run-up away from the target
                    self.prev = a
                    return self._hold([k["right"] if self.runup[1] > 0 else k["left"]], RX_MS)
                if grounded and self.took_off is not None and t - self.took_off > 0.25:   # landed: learn the airtime
                    self.air = (t - self.took_off) if self.air is None else 0.7 * self.air + 0.3 * (t - self.took_off)
                    self.took_off = None
                reach = (self.speed.get("x", 0.3 * W) * self.air * 0.7) if self.air is not None else 0.15 * W
                ahead = 1 if dx > 0 else -1
                fx_ = mx + ahead * self.speed.get("x", 0.3 * W) * GRID_S    # where our next input window ends
                ex0 = int(fx_ - 0.3 * me.w)
                ex1 = int(fx_ + 0.3 * me.w)
                fy0, fy1 = int(me.y + 0.5 * me.h + 1), int(me.y + 0.5 * me.h + 4)
                lo, hi = sorted((ex0, ex1))
                edge = False
                if 0 <= lo and hi < W and fy1 < H:            # no floor just ahead of the feet: a ledge
                    edge = not (np.abs(a[fy0:fy1, lo:hi + 1] - self.bg).sum(-1) > RX_BG).any()
                up = ty < me.y - 1.2 * me.h
                if grounded and ((up and (abs(dx) < reach or edge)) or self.blocked >= 2):
                    self.blocked = 0
                    same = self.ground_y is not None and abs(me.y - self.ground_y) < 0.5 * me.h
                    self.jumps_here = self.jumps_here + 1 if same else 0
                    self.ground_y = me.y
                    if self.jumps_here >= 2:                # two jumps from the same floor did not get it there
                        self.jumps_here = 0
                        self.runup = (t + 0.6, -1 if dx > 0 else 1)
                        self.prev = a
                        return self._hold([k["left"] if dx > 0 else k["right"]], RX_MS)
                    self.prev = a
                    self.took_off = t + GRID_S
                    return self._hold(kx + [tr["jump"]], max(msx, 150))
                keys, ms = kx, msx
            else:
                kx, msx = self._axis("x", dx, max(1.5, 0.25 * me.w), W)
                ky, msy = self._axis("y", dy, max(1.5, 0.25 * me.h), W)
                keys, ms = kx + ky, max(msx, msy)
        self.prev = a
        return self._hold(keys, ms)

    def _flap(self, a, me, want, t, key):
        """Flap / jump against gravity to hold a height. The fall (g) and the speed a flap gives (vf) are learned from
        the character's track and the times our flaps landed; the height is simulated from now through the next
        input window (inputs land 0.2 s from now), the committed flap included, and the flap goes in at the first
        50 ms slot where the character would sink below the wanted height plus half a flap's rise."""
        H = a.shape[0]
        g = self.g if self.g is not None else 2.5 * H
        hist = list(me.hist)
        lf = self.flaps[-1] if self.flaps else -9.0
        if len(hist) >= 3:
            (t0, _, y0), (t1, _, y1), (t2, _, y2) = hist[-3:]
            if t1 - t0 > 0.05 and t2 - t1 > 0.05:
                v01, v12 = (y1 - y0) / (t1 - t0), (y2 - y1) / (t2 - t1)
                if not any(t0 - 0.02 < f <= t2 + 0.02 for f in self.flaps):      # a flap-free stretch: the fall
                    gg = (v12 - v01) / ((t2 - t0) / 2)
                    if 0.2 * H < gg < 20 * H:
                        self.g = g = gg if self.g is None else 0.7 * self.g + 0.3 * gg
                f = max((f for f in self.flaps if f <= t1 + 0.02), default=None)
                if f is not None and f >= t1 - 0.6 and not any(t1 + 0.02 < ff <= t2 for ff in self.flaps):
                    vf = v12 - g * ((t1 + t2) / 2 - f)                      # the speed right after that flap
                    if -10 * H < vf < 0:
                        self.vf = vf if self.vf is None else 0.6 * self.vf + 0.4 * vf
        # the speed now
        if self.vf is not None and t - 0.6 < lf <= t:
            vy = self.vf + g * (t - lf)
        else:
            vy = me.vy + g * GRID_S / 2
        rise = (self.vf * self.vf / (2 * g)) if self.vf is not None else 2 * me.h
        line = want + 0.5 * rise
        y, v, tt, flap_at = me.y, vy, 0.0, None
        while tt + 0.05 < 0.35 + 1e-6:              # slots 0-150 ms of our window: a later one is cut by the next input
            if lf > t and t + tt <= lf < t + tt + 0.05:                     # the committed flap lands
                v = self.vf if self.vf is not None else -2.0 * H
            y += v * 0.05 + 0.5 * g * 0.0025
            v += g * 0.05
            tt += 0.05
            if tt >= 0.2 - 1e-6 and y > line and t + tt - lf >= 0.25:
                flap_at = int(round((tt - 0.2) / 0.05))
                break
        self.prev = a
        if flap_at is None:
            return self._hold([], 0)
        self.flaps.append(t + 0.2 + 0.05 * flap_at)
        self.keys = [key]
        self.dec.append(([key], 60))
        steps = ([{"keys": [], "duration_ms": 50 * flap_at}] if flap_at else []) + \
                [{"keys": [key], "duration_ms": 60}, {"keys": [], "duration_ms": 0}]
        return Action("sequence", {"steps": steps}, {"fam": "reflex", "plan": "flap"})

    def describe(self, W=100.0, H=100.0) -> str:
        if self.me is None or self.prev is None:
            return ""
        h, w = self.prev.shape[:2]
        s = f"your character found at {self.me.x / w * 100:.0f},{self.me.y / h * 100:.0f}"
        if self.tgt is not None:
            s += f", the target at {self.tgt.x / w * 100:.0f},{self.tgt.y / h * 100:.0f}"
        return s


def merge_jump(steps: list, shown: list):
    """own9: 'ArrowRight 600; Space' (or 'Space; ArrowRight 600') played as one step with both held: written apart,
    the jump came after the walk had stopped (or before it began) and the character could not jump sideways
    (hopper trace: 59 of 70 programs)."""
    out, sh, i = [], [], 0
    while i < len(steps):
        s = steps[i]
        n = steps[i + 1] if i + 1 < len(steps) else None
        if n is not None and s["kind"] == n["kind"] == "keys" and not s["buttons"] and not n["buttons"]:
            hold, tap = (s, n) if not s["tap"] else (n, s)
            if (not hold["tap"] and not hold.get("keep") and hold["keys"] and all(k in MOVE_KEYS for k in hold["keys"])
                    and tap["tap"] and tap["n"] == 1 and tap["keys"] == ["Space"]):
                out.append(dict(hold, keys=hold["keys"] + ["Space"]))
                sh.append("+".join(hold["keys"] + ["Space"]) + f" {hold['ms']}")
                i += 2
                continue
        out.append(s)
        sh.append(shown[i] if i < len(shown) else "")
        i += 1
    return out, sh


# ---- the agent ------------------------------------------------------------------------------------------------
class Agent:
    def __init__(self) -> None:
        self.rng = random.Random(12345)
        self.last_elapsed = float("inf")
        self.games = 0
        self.planner = Planner(make_backend(os.environ.get("GGA_OWN_LLM")))
        self.hold = HoldPolicy()
        self._new_game(None)

    # per-game state
    def _new_game(self, obs) -> None:
        if obs is not None:
            if self.games:
                self._report()
            self.games += 1
            self.planner.new_game(self.games, obs.info or {})
        self.brief = Brief(obs.info) if obs is not None else None
        self.turn = 0
        self.restarts = 0
        self.stucks = 0
        self.prev = None
        self.still_since = None
        self.active_since = None
        self.queue: list = []
        self.arm = None
        self.arm_stats: dict = {}
        self.sweep_i = 0
        self.tried: set = set()
        self.w = self.h = None
        self.plan_used = None       # the plan whose one-off click / phase inputs were queued
        self.counts = {"fast": 0, "plan": 0, "skip": 0, "open": 0, "reflex": 0}
        self.rx = Reflex(self.brief) if FIX9 and np is not None and ndi is not None else None   # own9
        self.vt = {"rx": 0.0, "do": 0.0}      # own9b: play seconds and score gained under each layer (LLM SCORE readings)
        self.vg = {"rx": 0.0, "do": 0.0}
        self.v_last = None                    # (plan, game time, score, layer) of the last scored play answer
        self.v_trial = None                   # game time a DO trial ends
        self.v_done = False
        self.v_off = False                    # the reflex layer is off for the rest of this game
        self.v_seen = None
        self.v_reset = -99.0                  # game time a run last ended (game over, or the score fell)
        # own7 (direct actor)
        self.recent: deque = deque(maxlen=MOTION_BACK + 1)     # the last frames, oldest first
        self.v_prev = None          # view of the last frame
        self.idle_moves: deque = deque(maxlen=30)              # did the screen change with no input running?
        self.d_plan = None          # the answer being played
        self.d_before = None        # (jpeg, view) of the frame at which its program was sent
        self.d_end = None           # when it ends (game time)
        self.d_counted = None       # the program already counted in d_dead
        self.d_dead = 0             # programs in a row that changed nothing
        self.d_dead_keys: list = []  # own8: the keys those programs used (play screens)
        self.d_change = None
        self.d_menu = 0             # programs in a row played on a menu / result screen (an animated one never looks dead)
        self.d_n = 0                # programs played this game
        self.d_sweep = False        # our unstick inputs are queued although the LLM answers

    def _report(self):
        st = self.planner.stats
        lat = sorted(st["lat"])
        med = lat[len(lat) // 2] if lat else None
        print(f"own: game {self.games} turns={self.turn} stucks={self.stucks} restarts={self.restarts} "
              f"counts={self.counts} plans asked={st['asked']} parsed={st['parsed']} failed={st['failed']} "
              f"scored={st.get('scored')} stalled={st.get('stalled')} filled={st.get('filled')} "
              f"lost={self.planner.progress.lost} programs={self.d_n} moving={self._moving()} "
              f"plan_lat_med={med} hold_gap={self.hold.gap():.1f}s", flush=True)

    def _plan(self, elapsed):
        p = self.planner.current()
        if p is None or p.game != self.games or elapsed - p.made_at > PLAN_TTL_S:
            return None
        return p

    def _families(self, plan):
        b = self.brief
        fam = []
        if b.arrows or b.wasd:
            fam += ["step"] if b.step_keys else ["hold_move", "tap_move"]
        if b.mouse_aim:
            fam.append("aim_fire")
        if b.clicks:
            fam.append("click_rand")
        if b.right_click:
            fam.append("right_click")
        if b.build_keys:
            fam.append("build")
        if b.jump or b.space:
            fam.append("space")
        if not fam:
            fam = ["hold_move", "click_rand", "space", "tap_move"]
        if plan is not None:
            if plan.move:
                fam.append("plan_move")
            if plan.act:
                fam.append("plan_act")
            if plan.click is not None:
                fam.append("plan_click")
        return list(dict.fromkeys(fam))

    def _choose(self, fams):
        best, bv = None, -1.0
        for f in fams:
            n, s = self.arm_stats.get(f, (0, 0.0))
            prior = PLAN_BONUS if f.startswith("plan_") else 0.0
            v = (s + prior) / (n + (1 if prior else 0)) if (n or prior) else 50.0
            v += 6.0 * math.sqrt(math.log(self.turn + 2) / (n + 1))
            if v > bv:
                best, bv = f, v
        return best

    def _follow(self, plan, elapsed):
        """Actor: carry out a fresh in-play plan directly on most turns. The bandit's reward is how much the screen
        changes, which is not game progress, so the plan's families lose to busy random inputs there; here the
        LLM's reading of the goal decides instead. Plan clicks only when the brief says the game uses the mouse."""
        if plan is None or plan.phase != "play" or elapsed - plan.made_at > FOLLOW_TTL_S:
            return None
        if self.rng.random() >= PLAN_FOLLOW:
            return None
        opts = []
        if plan.move:
            opts += ["plan_move", "plan_move"]
        if plan.act:
            opts.append("plan_act")
        if plan.click is not None and (self.brief.clicks or self.brief.mouse_aim or not (self.brief.arrows or self.brief.wasd)):
            opts.append("aim_fire" if self.brief.mouse_aim else "plan_click")
        return self.rng.choice(opts) if opts else None

    # ---- own7: the direct actor ----
    def _moving(self) -> bool:
        """Does the game move by itself? From the frames that passed with no input running."""
        m = self.idle_moves
        return not (self.brief is not None and self.brief.step_keys) and len(m) >= 3 and sum(m) >= 0.6 * len(m)

    def _direct_watch(self, obs):
        """Every grid point: keep the frames and the views the direct actor needs."""
        v = view(obs.image)
        idle = ((obs.program_left_s or 0) <= 0 and not (self.d_plan is not None and self.d_plan.prog[-1].get("keep"))
                and self.d_end is not None and obs.elapsed_s - self.d_end >= 2 * GRID_S - 1e-6)
        c = changed_pct(v, self.v_prev) if idle else None
        if c is not None:
            self.idle_moves.append(c > DEAD_PCT)
        self.v_prev = v
        self.recent.append(obs.image)
        return v

    def _direct_ask(self, obs, v, total):
        """Ask for the next program once the running one has ended (in a game that waits for input, one frame later, so
        that the screenshot shows its result)."""
        playing = self.d_plan is not None and self.d_end is not None
        moving, lead = self._moving(), self.planner.lead()
        if playing and self._direct_plan(obs) is not None:
            if self.planner.current() is not self.d_plan:
                return                                  # an answer is waiting to be played
            if (obs.program_left_s or 0) > 0 or obs.elapsed_s < self.d_end + (0 if moving else GRID_S) - 1e-6:
                return
        change, dead = None, self.d_dead
        if playing and self.d_before is not None:
            change = changed_pct(v, self.d_before[1])
            if self.d_counted is not self.d_plan:          # once per program, however often we ask after it
                dead = self.d_dead + 1 if change is not None and change <= DEAD_PCT else 0
                if dead == 0:
                    self.d_dead_keys = []
                elif self.d_plan.phase == "play":
                    for st in self.d_plan.prog:
                        for k in st.get("keys") or []:
                            if k not in self.d_dead_keys:
                                self.d_dead_keys.append(k)
        if moving or self.d_before is None:
            before, two = (self.recent[0], f"{GRID_S * (len(self.recent) - 1):.1f} s earlier") if len(self.recent) > 1 else (None, "")
        else:
            before, two = self.d_before[0], "the screen before your last program"
        notes = {"elapsed": obs.elapsed_s, "total": total, "moving": moving, "start": lead, "two": two, "dead": dead,
                 "change": change, "still": change is not None and change <= DEAD_PCT,
                 "dead_keys": list(self.d_dead_keys), "other_keys": self._untried_moves()}
        if self.planner.ask(before, obs.image, notes):
            self.d_dead, self.d_counted = dead, self.d_plan

    def _valve(self, obs):
        """own9b (OWN_VALVE=1): the reflex layer can hurt in a game we never saw (owneval-4: gauntlet13c 0.30 -> 0.15). From
        the score the LLM reads on each play answer we keep the score gained per play second under the reflex layer and
        under the DO programs (rises only: a game over resets the score). After VALVE_RX_S of reflex play with less than
        VALVE_DO_S of DO play, the DO programs get a VALVE_TRIAL_S trial; then the slower layer is switched off for this
        game. Returns True when the reflex layer may act now."""
        p, now = self.planner.current(), obs.elapsed_s
        layer = "rx" if self.rx.active() else "do"
        if p is not None and p.game == self.games and p is not self.v_seen:
            self.v_seen = p
            if p.phase == "over" or (p.score is not None and self.v_last is not None and p.score < self.v_last[2]):
                self.v_reset = now                          # a run ended: a trial now costs no running score
        if p is not None and p.game == self.games and p.phase == "play" and p.score is not None and (
                self.v_last is None or p is not self.v_last[0]):
            if self.v_last is not None and 0 < now - self.v_last[1] < 10:
                L = self.v_last[3]
                self.vt[L] += now - self.v_last[1]
                self.vg[L] += max(0.0, p.score - self.v_last[2])
            self.v_last = (p, now, p.score, layer)
        if self.v_off:
            return False
        if self.v_trial is not None:
            if now < self.v_trial:
                return False
            self.v_trial, self.v_done = None, True
            r_rx, r_do = self.vg["rx"] / max(1.0, self.vt["rx"]), self.vg["do"] / max(1.0, self.vt["do"])
            if r_do > r_rx and self.vt["do"] >= VALVE_DO_S:
                self.v_off = True
                print(f"own9b: reflex off for game {self.games}: {r_rx:.3f} vs DO {r_do:.3f} per s", flush=True)
                return False
        elif not self.v_done and self.vt["rx"] >= VALVE_RX_S and (now - self.v_reset < 4.0 or self.vt["rx"] >= 2.5 * VALVE_RX_S):
            if self.vt["do"] < VALVE_DO_S:
                self.v_trial = now + VALVE_TRIAL_S
                return False
            self.v_done = True
            if self.vg["do"] / max(1.0, self.vt["do"]) > self.vg["rx"] / max(1.0, self.vt["rx"]):
                self.v_off = True
                return False
        return True

    def _reflex(self, obs, total):
        """own9: the reflex layer's action while the latest answer has a TRACK it can follow, else None (own8)."""
        if VALVE and not self._valve(obs):
            if self.rx.active():
                self.rx.off()
            return None
        p, rx = self._direct_plan(obs), self.rx
        if p is None or p.phase != "play" or p.track is None or p is rx.failed:
            if rx.active():
                rx.off()
            return None
        if not (rx.active() or self._moving() or p.track["flap"] or p.track["jump"]):
            return None                                 # a screen that waits for input (a puzzle, a maze): own8 plays
        try:
            if p is not rx.plan and not rx.engage(p, obs.image, obs.elapsed_s):
                rx.off()
                return None
            a = rx.act(obs.image, obs.elapsed_s)
        except Exception as e:                       # never let the reflex layer stop the agent: own8 plays on
            rx.failed, rx.why = p, f"error {type(e).__name__}"
            rx.off()
            return None
        if a is None:
            return None
        before = self.recent[0] if len(self.recent) > 1 else None
        notes = {"elapsed": obs.elapsed_s, "total": total, "moving": True, "start": self.planner.lead(),
                 "two": f"{GRID_S * (len(self.recent) - 1):.1f} s earlier" if before is not None else "", "dead": 0,
                 "change": None, "still": False, "dead_keys": [], "other_keys": [], "track": rx.describe()}
        self.planner.ask(before, obs.image, notes)     # keep asking: each answer refreshes the target
        self.queue, self.still_since = [], None
        self.counts["reflex"] += 1
        return a

    def _untried_moves(self):
        """own8: the brief's movement keys that the recent programs which changed nothing did not use."""
        if self.brief is None or not self.d_dead_keys:
            return []
        return [k for k in self.brief.move_keys() if k not in self.d_dead_keys]

    def _direct_plan(self, obs):
        p = self.planner.current()
        if p is None or p.game != self.games or not p.prog or obs.elapsed_s - p.made_at > DIRECT_TTL_S:
            return None
        return p

    def _direct(self, obs, v):
        """The action under the direct actor, or None when the fast layer should play (no recent answer)."""
        p = self._direct_plan(obs)
        if p is None:
            return None
        if self.d_sweep:                                 # our own unstick inputs run first, then the LLM goes on
            if self.queue:
                return None
            self.d_sweep = False
        elif FIX8 and p.phase == "play" and self.d_dead >= DEAD_MOVE_SWEEP and self.d_dead_keys and self._untried_moves():
            self.queue = [("key", k) for k in self._untried_moves()]   # own8 (b): one tap of each untried move key
            self.d_dead, self.d_sweep, self.d_dead_keys = 0, True, []
            self.stucks += 1
            return None
        elif self.d_dead >= DEAD_SWEEP or self.d_menu >= MENU_SWEEP:
            self.d_dead, self.d_menu, self.d_sweep = 0, 0, True
            self.stucks += 1
            self.queue = [q for q in self._unstick(obs.image, None) if p.phase != "play" or q != ("key", "r")]
            return None
        self.queue = []                                  # openers left over from before the first answer
        self.still_since = None
        if p is self.d_plan or (obs.program_left_s or 0) > GRID_S + 1e-6:
            self.counts["skip"] += 1
            return Action("skip", {}, {"plan": p.short()})
        age = obs.elapsed_s + GRID_S - p.made_at         # screenshot -> first input
        steps = compile_prog(trim_wait(p.prog, age), self.w, self.h)
        self.d_plan, self.d_before, self.d_n = p, (obs.image, v), self.d_n + 1
        self.d_end = obs.elapsed_s + GRID_S + sum(s["duration_ms"] for s in steps) / 1000
        self.d_menu = self.d_menu + 1 if p.phase != "play" else 0
        self.counts["plan"] += 1
        return Action("sequence", {"steps": steps}, {"fam": "plan_direct", "plan": p.short(),
                                                     "age": round(age, 2)})

    def _xy(self):
        r = self.rng
        return int(self.w * r.uniform(0.12, 0.88)), int(self.h * r.uniform(0.12, 0.88))

    def _plan_xy(self, plan, jitter=0.02):
        r = self.rng
        x = min(max(plan.click[0] / 100 + r.uniform(-jitter, jitter), 0.01), 0.99)
        y = min(max(plan.click[1] / 100 + r.uniform(-jitter, jitter), 0.01), 0.99)
        return int(self.w * x), int(self.h * y)

    def _act(self, fam, plan):
        r, b = self.rng, self.brief
        if fam in ("step", "tap_move"):
            return Action("press_key", {"key": r.choice(b.move_keys())})
        if fam in ("hold_move", "plan_move"):
            ks = list(plan.move) if fam == "plan_move" else b.move_keys()
            k = [r.choice(ks)]
            if fam == "plan_move" and len(ks) > 1 and r.random() < 0.5:
                k = ks[:2]
            elif fam == "hold_move" and r.random() < 0.3:
                k.append(r.choice(ks))
            ms = 100 if b.step_keys else self.hold.hold_ms(r.choice([200, 500, 800]))
            return Action("sequence", {"steps": [{"keys": sorted(set(k)), "duration_ms": ms},
                                                 {"keys": [], "duration_ms": 0}]})
        if fam == "aim_fire":
            x, y = self._plan_xy(plan, 0.05) if plan is not None and plan.click else self._xy()
            k = [r.choice(b.move_keys())] if r.random() < 0.7 else []
            ms = self.hold.hold_ms(r.choice([300, 700]))
            return Action("sequence", {"steps": [{"keys": k, "buttons": ["left"], "x": x, "y": y, "duration_ms": ms},
                                                 {"keys": [], "buttons": ["left"], "x": x, "y": y, "duration_ms": 0}]})
        if fam in ("click_rand", "right_click"):
            x, y = self._xy()
            p = {"x": x, "y": y}
            if fam == "right_click":
                p["button"] = "right"
            return Action("click", p)
        if fam == "plan_click":
            x, y = self._plan_xy(plan)
            return Action("click", {"x": x, "y": y})
        if fam == "plan_act":
            return Action("press_key", {"key": plan.act})
        if fam == "build":
            x, y = self._xy()
            return Action("sequence", {"steps": [{"keys": [], "x": x, "y": y, "duration_ms": 100},
                                                 {"keys": [r.choice(b.build_keys)], "x": x, "y": y, "duration_ms": 100},
                                                 {"keys": [], "x": x, "y": y, "duration_ms": 0}]})
        if fam == "space":
            return Action("press_key", {"key": "Space"})
        return Action("skip", {})

    def _opener_action(self, o):
        if o[0] == "click_center":
            return Action("click", {"x": self.w // 2, "y": self.h // 2})
        if o[0] == "click":
            return Action("click", {"x": o[1], "y": o[2]})
        return Action("press_key", {"key": o[1]})

    def _unstick(self, jpeg, plan):
        """Start inputs again, then likely button spots: the plan's click first (the LLM read the screen), then the
        detected text/button bands (title band last), then a fixed sweep."""
        seq = list(self.brief.openers())
        if plan is not None and plan.act:
            seq.insert(0, ("key", plan.act))
        found = menu_spots(jpeg, self.w, self.h) if jpeg else []
        if len(found) >= 2:
            found = found[1:] + found[:1]
        for x, y in found[:4]:
            if ("click", x, y) not in self.tried:
                self.tried.add(("click", x, y))
                seq.insert(0, ("click", x, y))
                break
        if plan is not None and plan.click is not None:
            x, y = self._plan_xy(plan, 0.0)
            seq.insert(0, ("click", x, y))
        spots = [(0.5, 0.5), (0.5, 0.62), (0.5, 0.72), (0.5, 0.4), (0.5, 0.82), (0.35, 0.6), (0.65, 0.6), (0.5, 0.3)]
        fx, fy = spots[self.sweep_i % len(spots)]
        self.sweep_i += 1
        seq.append(("click", int(self.w * fx), int(self.h * fy)))
        for k in ("Space", "Enter", "r"):
            if ("key", k) not in seq:
                seq.append(("key", k))
        return seq

    def _best_family(self):
        best = [(s / n, f) for f, (n, s) in self.arm_stats.items() if n >= 3]
        return ", ".join(f for _, f in sorted(best, reverse=True)[:2])

    def step(self, obs, tools):
        a = self._step(obs)
        if self.turn % 50 == 0 and self.planner.backend is not None:   # slow-layer counts, for report.py
            st = self.planner.stats
            lat = sorted(st["lat"])
            try:
                a.meta = dict(a.meta or {}, pst=[st["asked"], st["parsed"], st["failed"],
                                                 lat[len(lat) // 2] if lat else None])
            except Exception:
                pass
        return a

    def _feed(self, obs, stuck, total):
        self.planner.feed(obs.image, {"elapsed": obs.elapsed_s, "total": total or 600,
                                      "still": self.still_since is not None, "stucks": self.stucks,
                                      "restarts": self.restarts, "best_family": self._best_family()},
                          urgent=stuck or self.turn == 1)

    def _step(self, obs):
        info = obs.info or {}
        la = obs.last_action or {}
        if obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not la):
            self._new_game(obs)
        elif self.restarts < 3 and any(d.get("code") in RESTARTS for d in la.get("dropped", []) or []):
            self.restarts += 1
            self.queue = list(self.brief.openers())
        self.last_elapsed = obs.elapsed_s
        self.turn += 1
        self.hold.observe(la)
        if self.w is None:
            self.w, self.h = int(info.get("width", 1600)), int(info.get("height", 900))
            self.queue = list(self.brief.openers())
            if self.brief.play_button:
                spots = menu_spots(obs.image, self.w, self.h)
                if len(spots) >= 2:
                    x, y = spots[1]
                    self.tried.add(("click", x, y))
                    self.queue = [("click", x, y)] + [q for q in self.queue if q[0] != "click_center"]

        cur = thumb(obs.image)
        d = diff(cur, self.prev) if self.prev is not None else 0.0
        self.prev = cur
        if self.arm is not None:
            n, s = self.arm_stats.get(self.arm, (0, 0.0))
            self.arm_stats[self.arm] = (n + 1, s + min(d, 60.0))
            self.arm = None
        if d < DIFF_STILL:
            self.still_since = obs.elapsed_s if self.still_since is None else self.still_since
            if obs.elapsed_s - self.still_since > 1.0:
                self.active_since = None
        else:
            self.still_since = None
            self.active_since = obs.elapsed_s if self.active_since is None else self.active_since
            if obs.elapsed_s - self.active_since > ACTIVE_RESET_S and self.tried:
                self.tried.clear()
                self.sweep_i = 0

        stuck = self.still_since is not None and obs.elapsed_s - self.still_since > STUCK_S
        total = obs.elapsed_s + float(info.get("remaining_s") or 0)
        if DIRECT and self.planner.backend is not None:
            v = self._direct_watch(obs)
            if self.rx is not None:
                a = self._reflex(obs, total or 600)
                if a is not None:
                    return a
            self._direct_ask(obs, v, total or 600)
            a = self._direct(obs, v)
            if a is not None:
                return a
            if self.d_sweep and self.queue:
                self.counts["open"] += 1
                return self._opener_action(self.queue.pop(0))
        else:
            self._feed(obs, stuck, total)
        plan = self._plan(obs.elapsed_s)

        # a fresh plan that reads a menu / result screen: its click and act key once, before anything else
        if plan is not None and plan is not self.plan_used and plan.phase in ("menu", "over") and not self.queue:
            self.plan_used = plan
            q = []
            if plan.click is not None:
                q.append(("click",) + self._plan_xy(plan, 0.0))
            if plan.act:
                q.append(("key", plan.act))
            self.queue = q

        if self.queue:
            self.counts["open"] += 1
            return self._opener_action(self.queue.pop(0))
        if stuck:
            self.still_since = obs.elapsed_s
            self.stucks += 1
            self.queue = self._unstick(obs.image, plan)
            self.counts["open"] += 1
            return self._opener_action(self.queue.pop(0))

        # let a running hold play until the next reply can take over (hold policy)
        if (obs.program_left_s or 0) > self.hold.refresh_s():
            self.counts["skip"] += 1
            return Action("skip", {})
        fam = self._follow(plan, obs.elapsed_s)
        if fam is None:
            fam = self._choose(self._families(plan))
        self.arm = fam
        self.counts["plan" if fam.startswith("plan_") else "fast"] += 1
        a = self._act(fam, plan)
        try:
            a.meta = {"fam": fam, "plan": plan.short() if plan is not None else None}
        except Exception:
            pass
        return a
