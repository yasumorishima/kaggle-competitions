"""Digest of the slow layer's trace (OWN_TRACE) from a practice-ground run (ours): per game, every answer's PHASE /
SEE / GOAL / DO / SCORE in one line, and a few of the frames it was about, shrunk, so that reading errors can be told
from playing errors without the Kaggle output (the cloud gets 429 on kernels/output).

    python gga/own/tracedigest.py FETCHED_DIR OUT_DIR [games=own_maze,own_hopper,own_gaps,own_stars,own_bricks,own_odd]

FETCHED_DIR holds trace_<run>/trace.jsonl and its gNN_NNNN{a,b}.jpg. Text goes to stdout; frames to OUT_DIR.
"""
import json
import re
import sys
from pathlib import Path

DESC = {  # first words of each game's description in the practice config -> game id
    "Collect stars": "own_stars", "Jump between platforms": "own_hopper", "Fly through the gaps": "own_gaps",
    "Bounce the ball": "own_bricks", "Slide the tiles": "own_slide", "Reach the green exit": "own_maze",
    "Click the tile": "own_odd", "Mine ore": "own_mine", "Fly the bee": "bee_b_13", "Survive a top-down": "gauntlet13c",
}


def fields(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    f = {}
    for line in text.splitlines():
        m = re.match(r"^\s*\**\s*(PHASE|SEE|GOAL|DO|SCORE|TRACK)\s*\**\s*[:=]\s*(.*)$", line, re.I)
        if m and m.group(1).upper() not in f:
            f[m.group(1).upper()] = m.group(2).strip()
    return f


def main(src, out, want):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for rep in sorted(Path(src).rglob("report.txt")):
        print(f"### {rep}\n{rep.read_text()[-6000:]}")
    for tdir in sorted(Path(src).rglob("trace.jsonl")):
        tdir = tdir.parent
        rows = [json.loads(x) for x in (tdir / "trace.jsonl").read_text().splitlines() if x.strip()]
        names = {}
        for r in rows:
            g = r["n"].split("_")[0]
            if g not in names and r.get("user"):
                for k, v in DESC.items():
                    if k in r["user"]:
                        names[g] = v
        print(f"### {tdir.name}: {len(rows)} answers; games {names}")
        for g, name in sorted(names.items()):
            if name not in want:
                continue
            rs = [r for r in rows if r["n"].startswith(g + "_")]
            dts = sorted(r["dt"] for r in rs)
            print(f"## {name} ({g}) answers {len(rs)} median dt {dts[len(dts) // 2] if dts else None}")
            for r in rs:
                if r.get("user") and r["n"].endswith("_0001"):
                    print("USER:", r["user"].replace("\n", " | ")[:900])
                f = fields(r.get("text"))
                line = " | ".join(f"{k} {f[k][:110]}" for k in ("PHASE", "SEE", "GOAL", "DO", "SCORE", "TRACK") if k in f)
                if not f:
                    line = "RAW " + (r.get("text") or "")[:200].replace("\n", " / ")
                print(f"{r['n']} dt={r['dt']} {line}")
            if not name.startswith("own_"):     # frames only of our own games (the others are third-party works)
                continue
            try:
                from PIL import Image
                for r in rs:
                    n = int(r["n"].split("_")[1])
                    if n in (2, 6, 11) or n % 25 == 0:
                        for tag in ("a", "b"):
                            p = tdir / f"{r['n']}{tag}.jpg"
                            if p.exists():
                                im = Image.open(p).convert("RGB")
                                im.thumbnail((640, 640))
                                im.save(out / f"{tdir.name}_{name}_{r['n']}{tag}.jpg", quality=70)
            except Exception as e:
                print("frames:", type(e).__name__, e)


if __name__ == "__main__":
    want = (sys.argv[3] if len(sys.argv) > 3 else "own_maze,own_hopper,own_gaps,own_stars,own_bricks,own_odd,bee_b_13,gauntlet13c").split(",")
    main(sys.argv[1], sys.argv[2], set(want))
