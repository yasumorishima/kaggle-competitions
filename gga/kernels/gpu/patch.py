"""Build our GGA GPU notebook from the public notebook "GGA Agent 0.360+" (ozertuu/gga-agent-0-360, the version of 11-28 19:04; its stack is
kozykappa's v2 with ozertuu's SGLang cache; Apache-2.0 public code). The JSON is edited as text; nothing is executed here.

Ours (v7gpu): the actor sees a larger picture (long side 1280 instead of 1024, from the 1600x900 frame; the coach keeps
1024). v6gpu tried the other side (640 px, a shorter reply delay) and fell 0.370 -> 0.326 (-0.044, 4x the board noise of
about 0.01), so detail weighs more than delay; v7gpu checks whether more detail gains.
Base update (11-28 19:04): ozertuu's new version now plays the coach's ACT line on a stuck screen itself (our v5gpu part,
0.370) and lets the background coach think first, so our own coach-ACT patch is dropped; only the actor picture is ours.
usage: python -I patch.py public.ipynb main.ipynb
"""
import json, sys
nb = json.load(open(sys.argv[1], encoding="utf-8"))
REPL = [
    ("    def _view(self, frame):\n",
     "    def _view(self, frame, side_max=None):\n"),
    ("        im.thumbnail((IMG_SIDE, IMG_SIDE))\n        self.view_box = self.box\n",
     "        im.thumbnail((side_max or IMG_SIDE, side_max or IMG_SIDE))\n        self.view_box = self.box\n"),
    ("            self.mode = 'act'\n            img = self._view(frame)\n",
     "            self.mode = 'act'\n            img = self._view(frame, ACT_IMG_SIDE)   # [ours] larger picture, more detail\n"),
    ("IMG_SIDE = 1024 ",
     "ACT_IMG_SIDE = 1280      # [ours] the actor's picture (long side); the coach keeps IMG_SIDE\nIMG_SIDE = 1024 "),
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
    "Private build by yasunorim. Base: ozertuu/gga-agent-0-360 (v10; kozykappa v2 stack + SGLang cache), with credit. "
    "Our change: the actor sees a 1280 px picture; the coach keeps 1024 (lines marked [ours])."})
json.dump(nb, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("patched", len(REPL), "places")
