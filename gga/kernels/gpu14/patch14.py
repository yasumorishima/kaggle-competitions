"""Build our GGA GPU notebook v14gpu from the public notebook "GGA 0.399 | Thinking Coach, Fast Actor, Turn Mode" by
Pratham Jain (kindasomethin), version 2, Apache-2.0 (saved with a credit cell in base_399.ipynb), plus three parts of ours
(one bundled version). The JSON is edited as text; nothing is executed here.

Ours (lines marked [ours]):
  S. start-up (v12gpu's part, read unchanged from ../gpu12/patch12.py): the weight precache starts first, 8 read streams
     when MemTotal >= 240 GB, a start-up monitor; --measure: FULL_COMMIT = True so the commit log shows the start-up time.
  A. turns auto-release (TURNS_AUTO_RELEASE): the base's Turn Mode measures motion with no input after a settled move
     (turn_live) but only reports it to the coach. Here TURN_AUTOLIVE_STEPS grid points in a row of such self-motion
     (mean |diff| >= TURN_LIVE_EPS) end turns mode at once (the actor plays again), and turns mode stays off for
     TURN_AUTOLIVE_BLOCK_S in this game; the coach is told why. Guards a live game the coach misread as turn-based.
  B. clear the input field before typing (CLEAR_FIELD_BEFORE_TYPE): when a program clicks and then types
     ("click field; type WORD"), Control+a then Backspace run before the text, so a field's leftover text is replaced
     (alexchilton's decipherism diagnosis: a word typed after a prefilled "ABC" never scored).
Each anchor must occur exactly once in exactly one code cell, else the build fails.
usage: python -I patch14.py [--measure] base_399.ipynb main.ipynb
"""
import ast, json, os, sys
args = [a for a in sys.argv[1:] if not a.startswith("--")]
MEASURE = "--measure" in sys.argv[1:]
nb = json.load(open(args[0], encoding="utf-8"))

# S. the start-up part: the replacement lists of ../gpu12/patch12.py, read as literals (that file is not run)
_p12 = ast.parse(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gpu12", "patch12.py"),
                      encoding="utf-8").read())
_lists = {t.id: ast.literal_eval(n.value) for n in _p12.body if isinstance(n, ast.Assign)
          for t in n.targets if isinstance(t, ast.Name) and t.id in ("EARLY_REPL", "MEASURE_REPL")}
EARLY_REPL = _lists["EARLY_REPL"]
MEASURE_REPL = [(old, new.replace("[ours] v12:", "[ours] v14:")) for old, new in _lists["MEASURE_REPL"]]

# A. turns auto-release, B. clear the field before typing
OURS_REPL = [
    # A + B: switches and constants, after the base's Turn Mode constants
    ("TURN_LIVE_EPS = 0.008     # ... when the screen changes by more than this (mean |diff|, 0..1)\n",
     "TURN_LIVE_EPS = 0.008     # ... when the screen changes by more than this (mean |diff|, 0..1)\n"
     "# [ours] v14 A: turns auto-release (off = the base's Turn Mode)\n"
     "TURNS_AUTO_RELEASE = True\n"
     "TURN_AUTOLIVE_STEPS = 3        # grid points in a row of self-motion (no input, move settled) -> the game is live\n"
     "TURN_AUTOLIVE_BLOCK_S = 60.0   # then turns mode stays off for this long in this game\n"
     "# [ours] v14 B: a click followed by typing clears the field first (Control+a, Backspace); off = the base\n"
     "CLEAR_FIELD_BEFORE_TYPE = True\n"),
    # A: per-game state
    ("        self.turn_live, self.turn_live_prev, self.turn_moves, self.turn_still = 0.0, 0.0, 0, 0\n"
     "        self.last_prog_s = 0.0\n",
     "        self.turn_live, self.turn_live_prev, self.turn_moves, self.turn_still = 0.0, 0.0, 0, 0\n"
     "        self.turn_autolive_n, self.turn_block_until = 0, -1.0   # [ours] v14 A\n"
     "        self.last_prog_s = 0.0\n"),
    # A: a new move restarts the count
    ("                self.turn_moves += 1\n",
     "                self.turn_moves += 1\n"
     "                self.turn_autolive_n = 0   # [ours] v14 A\n"),
    # A: self-motion after a settled move ends turns mode; otherwise wait as the base does
    ("                if self.turn_until is not None and el >= self.turn_until + TURN_QUIET_S:\n"
     "                    self.turn_live = max(self.turn_live, active)\n"
     "                self.mode = 'turn-wait'\n"
     "                return Action('skip'), 0.0\n",
     "                if self.turn_until is not None and el >= self.turn_until + TURN_QUIET_S:\n"
     "                    self.turn_live = max(self.turn_live, active)\n"
     "                    if TURNS_AUTO_RELEASE:   # [ours] v14 A: the screen moves by itself -> live, the actor plays\n"
     "                        self.turn_autolive_n = self.turn_autolive_n + 1 if active >= TURN_LIVE_EPS else 0\n"
     "                        if self.turn_autolive_n >= TURN_AUTOLIVE_STEPS:\n"
     "                            print(f'[ours] turns auto-release at {el:.1f}s (self-motion {100 * active:.1f}%)',\n"
     "                                  flush=True)\n"
     "                            self.turn_hold, self.turn_ops, self.turn_until = False, None, None\n"
     "                            self.turn_autolive_n, self.turn_block_until = 0, el + TURN_AUTOLIVE_BLOCK_S\n"
     "                if self.turn_hold:\n"
     "                    self.mode = 'turn-wait'\n"
     "                    return Action('skip'), 0.0\n"),
    # A: the coach is told, and its MODE: turns is not taken while blocked
    ("        if self.turn_hold:\n"
     "            t = (f'MODE turns: only your ACT lines play ({self.turn_moves} moves so far); nothing else touched '\n",
     "        if TURNS_AUTO_RELEASE and self.last_elapsed < self.turn_block_until:   # [ours] v14 A\n"
     "            text.append('MODE turns was switched off: after your last move the screen kept moving with no input, '\n"
     "                        'so this game is live. Answer MODE: live.')\n"
     "        if self.turn_hold:\n"
     "            t = (f'MODE turns: only your ACT lines play ({self.turn_moves} moves so far); nothing else touched '\n"),
    ("        if mode and mode[0].startswith('turn') and ops and mouse and not busy:\n",
     "        blocked = TURNS_AUTO_RELEASE and self.last_elapsed < self.turn_block_until   # [ours] v14 A\n"
     "        if mode and mode[0].startswith('turn') and ops and mouse and not busy and not blocked:\n"),
    # B: clear the field before typing after a click
    ("            elif k == 'type':\n"
     "                for ch in o['text']:\n",
     "            elif k == 'type':\n"
     "                if CLEAR_FIELD_BEFORE_TYPE and i > 0 and ops[i - 1]['op'] in ('click', 'clicks'):   # [ours] v14 B\n"
     "                    add(['Control'], [], 30); add(['Control', 'a'], [], 60); add([], [], 30)\n"
     "                    add(['Backspace'], [], 50); add([], [], 30)\n"
     "                for ch in o['text']:\n"),
]
REPL = EARLY_REPL + (MEASURE_REPL if MEASURE else []) + OURS_REPL
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in cells]
for old, new in REPL:
    hits = [i for i, s in enumerate(src) if old in s]
    assert len(hits) == 1 and src[hits[0]].count(old) == 1, f"patch target not found exactly once: {old[:60]!r} {hits}"
    src[hits[0]] = src[hits[0]].replace(old, new)
for c, s in zip(cells, src): c["source"] = s
for c in nb["cells"]: c.pop("outputs", None) if c["cell_type"] != "code" else c.update(outputs=[], execution_count=None)
nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "Private build by yasunorim (v14gpu). Base: \"GGA 0.399 | Thinking Coach, Fast Actor, Turn Mode\" by Pratham Jain "
    "(kindasomethin), version 2, https://www.kaggle.com/code/kindasomethin/gga-0-399-thinking-coach-fast-actor-turn-mode , "
    "Apache-2.0, with credit (its own credits follow below). "
    "Ours (lines marked [ours]): (S) start-up: the weight precache starts first, with 8 read streams when the machine has "
    "240 GB of RAM or more, and a monitor logs memory and bytes read until the server is up"
    + ("; the commit run also starts the model server so that its log shows the start-up time" if MEASURE else "")
    + "; (A) turns auto-release (TURNS_AUTO_RELEASE): when the screen keeps moving with no input after a settled "
    "Turn Mode move, turns mode ends at once and stays off for 60 s in that game; (B) clear the field before typing "
    "(CLEAR_FIELD_BEFORE_TYPE): a click followed by typing first sends Control+a and Backspace (idea from Alex Chilton's "
    "decipherism notes in https://www.kaggle.com/code/alexchilton/gga-0-369-failure-notes-two-frames-measured )."})
json.dump(nb, open(args[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("patched", len(REPL), "places")
