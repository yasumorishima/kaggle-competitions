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
  3. (v9gpu, flag --locate) at the start of a game and after every reload inside it, the actor presses the movement
     keys the controls name in a short random order with idle steps (~12 grid points, ~2.5 s, no model call), finds
     the place whose change follows the presses, measures the shift each key causes, tracks that place from frame to
     frame, and the actor's and the coach's prompts get one line: where the character is on the 0-999 grid and what
     each key does to it. The code is locate_part.py (pasted into the agent cell). Any exception turns the part off
     for that game, and the agent then runs exactly as without it. Idea credited to alexchilton.
usage: python -I patch.py [--locate] public.ipynb main.ipynb
"""
import json, os, sys
args = [a for a in sys.argv[1:] if not a.startswith("--")]
LOCATE = "--locate" in sys.argv[1:]
nb = json.load(open(args[0], encoding="utf-8"))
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
LOC_REPL = [
    # 3. find the controlled character (v9gpu)
    ("class QwenAgent:\n    def __init__(self):\n",
     open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "locate_part.py"), encoding="utf-8").read()
     + "\n\nclass QwenAgent:\n    def __init__(self):\n"),
    ("        self.view_box = None\n",
     "        self.view_box = None\n"
     "        self.loc_state = 'wait' if LOCATE else 'off'   # [ours] v9: character probe ('wait' / 'run' / 'done' / 'off')\n"
     "        self.loc = self.loc_run = None\n"
     "        self.loc_try, self.loc_next_t, self.loc_probes = 0, 0.0, 0\n"),
    ("        notes, noop = self.notes, self.noop\n        self._new_game()\n        self.notes, self.noop = notes, noop\n",
     "        notes, noop, probes = self.notes, self.noop, getattr(self, 'loc_probes', 0)\n        self._new_game()\n"
     "        self.notes, self.noop, self.loc_probes = notes, noop, probes   # [ours] v9: a reload probes again (capped per game)\n\n"
     "    def _locate(self, frame, el, info):   # [ours] v9: one grid point of the character probe; a command, or None\n"
     "        if self.loc_state == 'wait':\n"
     "            rem = info.get('remaining_s')\n"
     "            if (el < self.loc_next_t or self.loc_probes >= LOC_MAX_PROBES\n"
     "                    or (rem is not None and float(rem) < LOC_MIN_LEFT_S)):\n"
     "                return None\n"
     "            keys = loc_keys(info.get('controls', ''))\n"
     "            if not keys:\n"
     "                self.loc_state = 'off'\n"
     "                return None\n"
     "            seed = int(hashlib.md5(f\"{info.get('controls', '')}|{self.loc_probes}\".encode()).hexdigest()[:8], 16)\n"
     "            self.loc_run = {'plan': loc_plan(keys, seed), 'F': [], 'el': el}\n"
     "            self.loc_probes += 1\n"
     "            self.loc_try += 1\n"
     "            self.loc_state = 'run'\n"
     "        if self.loc_state == 'run':\n"
     "            R = self.loc_run\n"
     "            if el - R['el'] > LOC_GAP_S:\n"
     "                return self._loc_end(el, None, 'gap')\n"
     "            R['el'] = el\n"
     "            R['F'].append(loc_small(frame))\n"
     "            i, plan = len(R['F']) - 1, R['plan']\n"
     "            if i < len(plan):\n"
     "                return f'hold {plan[i]} {LOC_HOLD_MS}' if plan[i] else ''\n"
     "            if i == len(plan):\n"
     "                return ''                          # one more grid point to see the last press\n"
     "            return self._loc_end(el, loc_analyse(R['F'], plan, frame.size), 'done')\n"
     "        if self.loc_state == 'done' and self.loc:\n"
     "            loc_track(self.loc, loc_small(frame), el)\n"
     "        return None\n\n"
     "    def _loc_end(self, el, res, why):   # [ours] v9\n"
     "        self.loc_run = None\n"
     "        if res and res.get('ok'):\n"
     "            res['seen_t'] = el\n"
     "            self.loc, self.loc_state = res, 'done'\n"
     "        else:\n"
     "            self.loc = None\n"
     "            self.loc_state = 'wait' if self.loc_try < LOC_TRIES else 'off'\n"
     "            self.loc_next_t = el + LOC_RETRY_S\n"
     "        r = res or {}\n"
     "        print(f\"ours: locate {why} t={el:.1f} ok={bool(r.get('ok'))} peak={r.get('peak', 0):.3f} \"\n"
     "              f\"spread={r.get('spread', 1):.3f} pos={r.get('pos')} keys={r.get('keys')}\", flush=True)\n"
     "        return None\n\n"
     "    def _loc_line(self, el):   # [ours] v9\n"
     "        try:\n"
     "            return loc_text(self.loc, self.fbox, el) if self.loc_state == 'done' else ''\n"
     "        except Exception as e:\n"
     "            print('ours: locate text failed', repr(e)[:200], flush=True)\n"
     "            self.loc_state, self.loc = 'off', None\n"
     "            return ''\n"),
    ("            self.pending_plan = BACKGROUND_COACH.start(self._plan_request(info, el, refused))\n            self.plan_t = el\n",
     "            self.pending_plan = BACKGROUND_COACH.start(self._plan_request(info, el, refused))\n            self.plan_t = el\n\n"
     "        _probe = None   # [ours] v9: the character probe runs before anything else of the actor\n"
     "        if self.loc_state != 'off':\n"
     "            try:\n"
     "                _probe = self._locate(frame, el, info)\n"
     "            except Exception as e:\n"
     "                print('ours: locate failed', repr(e)[:200], flush=True)\n"
     "                self.loc_state, self.loc, self.loc_run, _probe = 'off', None, None, None\n"
     "        if _probe is not None:\n"
     "            self.mode = 'probe'\n"
     "            return self._send(parse_program(_probe), W, H, el, skey), 0.0\n"),
    ("            text.append('NOTES from your coach:\\n' + self.notes)\n",
     "            text.append('NOTES from your coach:\\n' + self.notes)\n"
     "        _cl = self._loc_line(el)   # [ours] v9\n"
     "        if _cl:\n"
     "            text.append(_cl)\n"),
    ("            text.append('Your previous notes:\\n' + self.notes)\n",
     "            text.append('Your previous notes:\\n' + self.notes)\n"
     "        _cl = self._loc_line(el)   # [ours] v9\n"
     "        if _cl:\n"
     "            text.append(_cl)\n"),
]
if LOCATE:
    REPL += LOC_REPL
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
    "resets the actor's screen state (idea: b05204047elias, \"The Game Restarted. Your Agent Missed It.\")"
    + ("; at the start of a game and after a reload, a short random key probe finds the controlled character and "
       "the actor is told where it is and what each key does (idea: alexchilton)." if LOCATE else ".")})
json.dump(nb, open(args[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("patched", len(REPL), "places")
