"""Build our GGA GPU notebook v13gpu from the public notebook "GGA 0.388 | Stateful Thinking Coach + Fast Actor" by
Pratham Jain (kindasomethin), version 2, Apache-2.0 (saved with a credit cell in base_388.ipynb), plus ONE part.
The JSON is edited as text; nothing is executed here.

The one part: "Failure Notes + Two Frames" by Alex Chilton (alexchilton), public notebook
https://www.kaggle.com/code/alexchilton/gga-0-369-failure-notes-two-frames-measured (version 11, 2026-12-02 run;
its author's board reads 0.377 and 0.361 on the same 0.388 base). Ported onto our copy of the base's `class QwenAgent:`
cell, code as in its version 11 (credited), in 11 places of that one cell:
  G2 failure notes: the coach format gets a REFLECT line ('cause: ...; change: ...'), asked for only when the screen
     changed completely since the last plan (the base's pre-transition frame) or the coach's SCREEN reads as a game
     over / reset / failed level; the last 3 notes of THIS game (220 chars each, reset by _new_game) go into every
     later coach and actor prompt as LESSONS. REFLECT also ends a CODE block (_FIELD).
  E2 two frames for the actor: the actor sees the frame at its previous reply (shrunk to 512 px, only if at most 4 s
     old) before the current one, with one line asking what its last commands changed.
Not ported (the base already has it): the coach's change image and pre-transition frame (the REFLECT trigger reuses the
base's big_before instead of adding a detector). Nothing else of that notebook (its other cells equal the base).
usage: python -I patch13.py base_388.ipynb main.ipynb
"""
import json, sys
args = [a for a in sys.argv[1:] if not a.startswith("--")]
nb = json.load(open(args[0], encoding="utf-8"))
REPL = [
    # G2: REFLECT ends a CODE block like the other fields
    ("_FIELD = _re.compile(r'^\\s*\\**\\s*(SCREEN|SCORE|LEARNED|PLAN|ACT|CODE)\\s*\\**\\s*:')\n",
     "_FIELD = _re.compile(r'^\\s*\\**\\s*(SCREEN|SCORE|LEARNED|PLAN|ACT|CODE|REFLECT)\\s*\\**\\s*:')\n"),
    # constants
    ("BIG_CHANGE = 0.22        # scene change (level / game over / menu) -> re-plan\n",
     "BIG_CHANGE = 0.22        # scene change (level / game over / menu) -> re-plan\n"
     "# [ours] v13: alexchilton's failure notes (G2) + two frames for the actor (E2), from his public notebook\n"
     "REFLECT_KEEP = 3         # G2: failure lessons (cause + change) kept per game\n"
     "REFLECT_MAX = 220        # G2: characters per lesson\n"
     "DEATH_RE = re.compile(r'game ?over|you (died|lose|lost)|try again|retry|continue\\?|restart|level failed|failed|'\n"
     "                      r'lost a life|life lost|crash|dead|killed|out of (lives|time)', re.I)\n"
     "PREV_SIDE = 512          # E2: long side of the previous frame shown to the actor\n"
     "PREV_MAX_AGE_S = 4.0     # E2: an older previous frame (controller played, menu step) is left out\n"),
    # G2: the coach's reply format
    ("LEARNED: the rules and facts established so far in this game (carry earlier ones forward while they hold) and what your last inputs did\n",
     "LEARNED: the rules and facts established so far in this game (carry earlier ones forward while they hold) and what your last inputs did\n"
     "REFLECT: only right after a game over, lost life, reset or failed level: 'cause: <what ended the run>; change: <the one thing to do differently in the retry>'; otherwise none\n"),
    # per-game state
    ("        self.pending_plan = None\n        self.log = deque(maxlen=8)",
     "        self.pending_plan = None\n"
     "        self.reflections = deque(maxlen=REFLECT_KEEP)   # G2: (t, 'cause: ...; change: ...')\n"
     "        self.act_prev = None                # E2: (elapsed, jpeg) of the frame at the last actor call\n"
     "        self.log = deque(maxlen=8)"),
    # E2: the actor call with the previous frame
    ("            self.mode = 'act'\n"
     "            img = self._view(frame)\n"
     "            try:\n"
     "                text = MANAGER.generate(SYSTEM_ACT, [img], self._act_prompt(info, el, refused, skey), '',\n"
     "                                        T('ACT_MAX_TOKENS'), 'line')\n",
     "            self.mode = 'act'\n"
     "            imgs, prev_age, pa = [], None, self.act_prev\n"
     "            if pa is not None and 0.0 < el - pa[0] <= PREV_MAX_AGE_S:\n"
     "                try:\n"
     "                    pim = self._view(Image.open(io.BytesIO(pa[1])).convert('RGB'))\n"
     "                    pim.thumbnail((PREV_SIDE, PREV_SIDE))\n"
     "                    imgs, prev_age = [pim], el - pa[0]\n"
     "                except Exception as e:\n"
     "                    print('prev frame error:', repr(e)[:120])\n"
     "            img = self._view(frame)\n"
     "            self.act_prev = (el, obs.image)\n"
     "            try:\n"
     "                text = MANAGER.generate(SYSTEM_ACT, imgs + [img], self._act_prompt(info, el, refused, skey, prev_age),\n"
     "                                        '', T('ACT_MAX_TOKENS'), 'line')\n"),
    # actor prompt: lessons and the two-frame line
    ("    def _act_prompt(self, info, el, refused, skey):\n",
     "    def _act_prompt(self, info, el, refused, skey, prev_age=None):\n"),
    ("        text.append('Recent inputs (oldest first):\\n' + self._log_text(4))\n",
     "        if self.reflections:\n"
     "            text.append('LESSONS from earlier failed tries in this game (do the change): '\n"
     "                        + ' | '.join(r for _, r in self.reflections))\n"
     "        text.append('Recent inputs (oldest first):\\n' + self._log_text(4))\n"),
    ("        text.append('The screenshot is NOW. Your commands:')\n",
     "        if prev_age is not None:\n"
     "            text.append(f'Two screenshots: the first (smaller) is the screen at your previous reply, {prev_age:.1f} s '\n"
     "                        'ago, before your last commands ran; the second is NOW. Compare them: what did your last '\n"
     "                        'commands change (something picked up, a window opened or closed, the player moved)? '\n"
     "                        'Your commands for NOW:')\n"
     "        else:\n"
     "            text.append('The screenshot is NOW. Your commands:')\n"),
    # G2: coach request asks for REFLECT after a run ends, and carries the lessons
    ("        bb = self.big_before\n",
     "        bb = self.big_before\n"
     "        scr = next((l for l in (self.notes or '').splitlines() if l.upper().startswith('SCREEN')), '')\n"
     "        if (bb is not None and (self.plan_t is None or bb[2] > self.plan_t)) or DEATH_RE.search(scr):\n"
     "            text.append('If the run just ended (game over, lost life, reset or failed level), fill REFLECT: the '\n"
     "                        'one cause and the one change for the retry.')\n"
     "        if self.reflections:\n"
     "            text.append('LESSONS from your earlier failed tries in this game (keep applying the change):\\n'\n"
     "                        + '\\n'.join(f'- {r}' for _, r in self.reflections))\n"),
    # G2: read REFLECT from the coach's reply and keep it
    ("            m = re.match(r'\\s*(SCREEN|SCORE|LEARNED|PLAN|ACT)\\s*:\\s*(.*)', line)\n",
     "            m = re.match(r'\\s*(SCREEN|SCORE|LEARNED|PLAN|ACT|REFLECT)\\s*:\\s*(.*)', line)\n"),
    ("        self._ctl_advice(out)\n        sc = fields.get('SCORE', '').strip()\n",
     "        self._ctl_advice(out)\n"
     "        rf = fields.get('REFLECT', '').strip().strip('\\'\"')\n"
     "        if rf and not re.match(r'(?i)^(none|n/?a|-|no\\b|nothing)', rf):   # G2: keep the failure lesson\n"
     "            rf = rf[:REFLECT_MAX]\n"
     "            if all(rf != r for _, r in self.reflections):\n"
     "                self.reflections.append((el, rf))\n"
     "        sc = fields.get('SCORE', '').strip()\n"),
]
cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in cells]
for old, new in REPL:
    hits = [i for i, s in enumerate(src) if old in s]
    assert len(hits) == 1 and src[hits[0]].count(old) == 1, f"patch target not found exactly once: {old[:60]!r} {hits}"
    src[hits[0]] = src[hits[0]].replace(old, new)
for c, s in zip(cells, src): c["source"] = s
for c in nb["cells"]: c.pop("outputs", None) if c["cell_type"] != "code" else c.update(outputs=[], execution_count=None)
nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "Private build by yasunorim (v13gpu). Base: \"GGA 0.388 | Stateful Thinking Coach + Fast Actor\" by Pratham Jain "
    "(kindasomethin), version 2, https://www.kaggle.com/code/kindasomethin/gga-0-388-stateful-thinking-coach-fast-actor , "
    "Apache-2.0, with credit (its own credits follow below). "
    "One part added, in the `class QwenAgent:` cell (constants marked [ours]; comments G2 / E2): Alex Chilton's (alexchilton) "
    "\"Failure Notes + Two Frames\", https://www.kaggle.com/code/alexchilton/gga-0-369-failure-notes-two-frames-measured "
    "(version 11), with credit: after a game over or reset the coach writes a one-line REFLECT note (cause; change), the last "
    "3 notes of the game go into every later coach and actor prompt, and the actor also sees the frame at its previous reply "
    "(512 px). The base's change image and pre-transition frame for the coach are kept as they are."})
json.dump(nb, open(args[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("patched", len(REPL), "places")
