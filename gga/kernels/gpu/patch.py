"""Build our GGA GPU notebook from the public notebook "GGA Agent 0.360+" by ozertuu, version 10 (the version under our
v5gpu, 0.370; its stack is kozykappa's v2 with ozertuu's SGLang cache; Apache-2.0 public code). The author has since
renamed the notebook (now "GGA Agent 0.351+", a newer version that our v7gpu found weaker: 0.316), so version 10 is read
from our saved pull and the built main.ipynb is kept in this folder. The JSON is edited as text; nothing is executed here.

Ours:
  1. (v5gpu, 0.370) the coach's ACT line plays when the actor is stuck.
  2. (v8gpu) a browser reload or relaunch inside one game: the harness reports it in last_action["dropped"] (codes
     reload / relaunch, see gga/protocol.py of the competition kit) while the clock keeps running, so the stack's
     "clock went back" test never fires. The game is back on its opening screen, but the actor keeps its old crop box,
     its frozen counter, its stale coach plan and its last frames. On a reload we reset that screen state (the notes the
     coach wrote about the game and the no-op table survive). A new game that starts at the same clock time with an
     empty last_action (the previous game ended on its first observation) also counts as a new game for the start step.
     Idea credited to b05204047elias, "The Game Restarted. Your Agent Missed It." (the public scripted dispatcher in the
     same notebook already resets its own solvers this way; the model fallback did not).
usage: python -I patch.py public.ipynb main.ipynb
"""
import json, sys
nb = json.load(open(sys.argv[1], encoding="utf-8"))
REPL = [
    # 1. coach ACT (v5gpu)
    ("        self.mode = ''\n",
     "        self.mode = ''\n        self.coach_act = ''                 # [ours] coach ACT line, played once when the actor is stuck\n"),
    ("        if self.frozen >= UNSTICK_AFTER and self.frozen % 2 == 0:\n            self.mode = 'unstick'\n",
     "        stagnant = len(self.scores) >= 2 and self.scores[-1][1] == self.scores[-2][1]\n"
     "        if self.coach_act and (self.frozen >= 2 or self._looping() or stagnant):   # [ours]\n"
     "            self.mode = 'coach-act'\n            text, self.coach_act = self.coach_act, ''\n"
     "        elif self.frozen >= UNSTICK_AFTER and self.frozen % 2 == 0:\n            self.mode = 'unstick'\n"),
    ("            self.notes = '\\n'.join(notes)\n        sc = fields.get('SCORE', '').strip()\n",
     "            self.notes = '\\n'.join(notes)\n        act_line = (fields.get('ACT') or '').strip()   # [ours]\n"
     "        if act_line and parse_program(act_line):\n            self.coach_act = act_line\n"
     "        sc = fields.get('SCORE', '').strip()\n"),
    # 2. reload / relaunch inside a game (v8gpu)
    ("    # -- public interface ------------------------------------------------------------------------------\n"
     "    def step(self, obs, tools):\n",
     "    def _screen_reset(self):   # [ours] browser reload: same game, opening screen again; keep what the coach learned\n"
     "        notes, noop = self.notes, self.noop\n"
     "        self._new_game()\n"
     "        self.notes, self.noop = notes, noop\n\n"
     "    # -- public interface ------------------------------------------------------------------------------\n"
     "    def step(self, obs, tools):\n"),
    ("        if obs.elapsed_s < self.last_elapsed:   # the clock started again: a new game\n"
     "            self._new_game(obs.info)\n",
     "        _la = getattr(obs, 'last_action', None)   # [ours] reload / relaunch inside a game, and same-time new games\n"
     "        _ld = _la if isinstance(_la, dict) else (_as_dict(_la) if _la is not None else {}) or {}\n"
     "        _restart = any(isinstance(d, dict) and d.get('code') in ('reload', 'relaunch') for d in (_ld.get('dropped') or []))\n"
     "        if obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not _la):   # the clock started again: a new game\n"
     "            self._new_game(obs.info)\n"
     "        elif _restart:\n"
     "            try:\n"
     "                self.gemma._screen_reset()\n"
     "            except Exception as e:\n"
     "                print('ours: screen reset failed', repr(e), flush=True)\n"),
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
    "Private build by yasunorim. Base: \"GGA Agent 0.360+\" by ozertuu, version 10 (kozykappa v2 stack + SGLang cache), with credit. "
    "Our changes (lines marked [ours]): the coach's ACT line plays when the actor is stuck; a browser reload inside a game "
    "resets the actor's screen state (idea: b05204047elias, \"The Game Restarted. Your Agent Missed It.\")."})
json.dump(nb, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("patched", len(REPL), "places")
