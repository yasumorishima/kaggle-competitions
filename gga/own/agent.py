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
HIST_N = 4             # finished plan spans shown to the planner with what followed each (score change, game over)
NO_GAIN_S = 12.0       # game seconds without a score rise (with a score on screen) that count as "not working"
TEMP_BASE, TEMP_STALL = 0.2, 0.7   # sampling temperature; higher while stalled so the next plan differs
PROGRESS = os.environ.get("OWN_PROGRESS", "1") != "0"   # own6 switch for the own5 progress loop (0 = own4-2's prompt)
# ---- empty play plans (own6) ----------------------------------------------------------------------------------
FILL_PREV_S = 20.0     # game seconds a previous play plan's controls may stand in for an empty one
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
    __slots__ = ("phase", "move", "act", "click", "goal", "game", "made_at", "raw", "score", "filled")

    def __init__(self, phase="play", move=(), act=None, click=None, goal="", game=0, made_at=0.0, raw="", score=None):
        self.phase, self.move, self.act, self.click, self.goal = phase, tuple(move), act, click, goal
        self.game, self.made_at, self.raw, self.score = game, made_at, raw, score
        self.filled = None          # own6: how an empty play plan was completed ("goal", "prev", "explore")

    def empty(self) -> bool:
        return not self.move and self.act is None and self.click is None

    def key(self) -> tuple:
        """What the controller does under this plan (clicks to a 10% grid), to merge repeats into one span."""
        c = None if self.click is None else (round(self.click[0] / 10), round(self.click[1] / 10))
        return (self.phase, self.move, self.act, c)

    def short(self) -> str:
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


def system_prompt() -> str:
    return SYSTEM_PROMPT if PROGRESS else SYSTEM_PROMPT_OWN4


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


_LINE = re.compile(r"^\s*\**\s*(PHASE|MOVE|ACT|CLICK|GOAL|SCORE)\s*\**\s*[:=]\s*(.*)$", re.I)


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
    return Plan(phase, move[:3], act, click, f.get("GOAL", "")[:80], game, made_at, text[:300],
                parse_score(f.get("SCORE", "")))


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

    def add(self, plan: Plan, still: bool = False):
        t, sc = plan.made_at, plan.score
        if sc is not None:
            self.readings += 1
            if self.best is None or sc > self.best:
                self.best = sc
                self.last_gain_t = t
        cur = self.spans[-1] if self.spans else None
        if cur is not None and cur["key"] == plan.key():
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
        return s is not None and s >= NO_GAIN_S

    def lines(self, now: float) -> list:
        done = [s for s in self.spans if s["outcome"] is not None][-HIST_N:]
        out = []
        if done:
            out.append("Results of your recent plans (oldest first):")
            for s in done:
                out.append(f"- at {s['t0']:.0f} s for {s.get('dur', 0):.0f} s: {s['short']} -> {s['outcome']}")
        if self.lost:
            out.append(f"Games lost so far: {self.lost}.")
        st = self.stall_s(now)
        if st is not None and st >= NO_GAIN_S:
            out.append(f"The score ({self.best:g}) has not risen for {st:.0f} s: your recent plans are not working. "
                       "Give different MOVE, ACT or CLICK than above.")
        return out


def jpeg_for_llm(jpeg: bytes) -> str | None:
    if Image is None or not jpeg:
        return None
    try:
        im = Image.open(io.BytesIO(jpeg)).convert("RGB")
        s = IMG_SIDE / max(im.size)
        if s < 1:
            im = im.resize((max(1, int(im.size[0] * s)), max(1, int(im.size[1] * s))))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=80)
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


class HttpBackend:
    """An OpenAI-compatible chat endpoint (the served LLM is a component; the request is ours)."""

    def __init__(self, url: str, model: str, timeout: float = 15.0, max_tokens: int = 110):
        self.url, self.model, self.timeout, self.max_tokens = url.rstrip("/"), model, timeout, max_tokens

    def ask(self, system: str, user: str, image_b64: str | None, temperature: float = TEMP_BASE) -> str:
        content = [{"type": "text", "text": user}]
        if image_b64:
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}})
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
          "empty_play": 0, "filled": []}
    prev = None
    prog = Progress()
    for i in range(n):
        frame = frames[i % len(frames)] if frames else None
        notes = {"elapsed": 5.0 * i, "total": 600, "still": i % 3 == 2, "stucks": i // 3, "restarts": 0}
        t0 = time.monotonic()
        try:
            stalled = PROGRESS and prog.stalled(notes["elapsed"])
            text = backend.ask(system_prompt(), build_user_text(info, prev, notes, prog.lines(notes["elapsed"])),
                               jpeg_for_llm(frame) if frame else None, TEMP_STALL if stalled else TEMP_BASE)
            plan = parse_plan(text, 0, notes["elapsed"])
            if plan is not None and plan.phase == "play" and plan.empty():
                st["empty_play"] += 1
                complete_play(plan, prev, info, stalled, random.Random(i))
                st["filled"].append(plan.filled)
            if plan is not None:
                prog.add(plan, notes["still"])
                st["scores"].append(plan.score)
            if len(st["samples"]) < 3:
                st["samples"].append(str(text)[:200])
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
        self.stats = {"asked": 0, "parsed": 0, "failed": 0, "lat": [], "scored": 0, "stalled": 0, "filled": 0}
        self.progress = Progress()
        self.rng = random.Random(4242)
        self.thread = None
        if backend is not None:
            self.thread = threading.Thread(target=self._loop, name="planner", daemon=True)
            self.thread.start()

    def new_game(self, game: int, info: dict):
        with self.lock:
            self.game, self.info, self.plan, self.frame, self.urgent = game, dict(info or {}), None, None, True
            self.stats = {"asked": 0, "parsed": 0, "failed": 0, "lat": [], "scored": 0, "stalled": 0, "filled": 0}
            self.progress = Progress()
        self.wake.set()

    def feed(self, jpeg: bytes, notes: dict, urgent: bool = False):
        with self.lock:
            self.frame, self.notes = jpeg, dict(notes)
            self.urgent = self.urgent or urgent
        if urgent or time.monotonic() - self.last_ask >= PLAN_EVERY_S:
            self.wake.set()

    def current(self):
        with self.lock:
            return self.plan

    def _loop(self):
        while True:
            self.wake.wait(timeout=PLAN_EVERY_S)
            self.wake.clear()
            with self.lock:
                frame, notes, info, game, prev = self.frame, self.notes, self.info, self.game, self.plan
                due = self.urgent or time.monotonic() - self.last_ask >= PLAN_EVERY_S
                if frame is None or not due:
                    continue
                self.urgent = False
                prog = self.progress
                now = notes.get("elapsed", 0.0)
                stalled = PROGRESS and prog.stalled(now)
                user = build_user_text(info, prev, notes, prog.lines(now))
            self.last_ask = t0 = time.monotonic()
            text, plan = "", None
            try:
                text = self.backend.ask(system_prompt(), user, jpeg_for_llm(frame), TEMP_STALL if stalled else TEMP_BASE)
                plan = parse_plan(text, game, notes.get("elapsed", 0.0))
                if plan is not None and plan.phase == "play" and plan.empty():
                    complete_play(plan, prev if (prev is not None and prev.game == game) else None, info, stalled,
                                  self.rng)
            except Exception as e:  # a dead server or a timeout: the fast layer plays on
                text = f"error {type(e).__name__}"
            dt = time.monotonic() - t0
            with self.lock:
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
                        prog.add(plan, bool(notes.get("still")))
                    self.plan = plan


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
        self.counts = {"fast": 0, "plan": 0, "skip": 0, "open": 0}

    def _report(self):
        st = self.planner.stats
        lat = sorted(st["lat"])
        med = lat[len(lat) // 2] if lat else None
        print(f"own: game {self.games} turns={self.turn} stucks={self.stucks} restarts={self.restarts} "
              f"counts={self.counts} plans asked={st['asked']} parsed={st['parsed']} failed={st['failed']} "
              f"scored={st.get('scored')} stalled={st.get('stalled')} filled={st.get('filled')} "
              f"lost={self.planner.progress.lost} "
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
        self.planner.feed(obs.image, {"elapsed": obs.elapsed_s, "total": total or 600,
                                      "still": self.still_since is not None, "stucks": self.stucks,
                                      "restarts": self.restarts, "best_family": self._best_family()},
                          urgent=stuck or self.turn == 1)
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
