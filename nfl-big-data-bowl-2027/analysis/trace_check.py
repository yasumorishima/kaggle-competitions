"""Where does each reproduced number appear: in the write-up text, in a figure subtitle, or only in the notebook table?

Added 2026-12-04 when the intervals moved out of the prose into the figure subtitles (Writeup readability pass).
Inputs: the notebook's numbers.csv and captions.txt (its output folder) and writeup/writeup.md.
Every number token of the notebook's `writeup` column is looked up in the text and in each caption (signs and the
Unicode minus normalized; a match without the sign counts, since the text says "0.021 s quicker" for "+0.021").
Usage: python3 analysis/trace_check.py <notebook output folder>
"""
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
RT = pd.read_csv(os.path.join(OUT, "numbers.csv"))
text = open(os.path.join(HERE, "..", "writeup", "writeup.md")).read()
caps = {}
for block in open(os.path.join(OUT, "captions.txt")).read().split("\nFigure ")[0:]:
    block = block if block.startswith("Figure ") else "Figure " + block
    n = int(re.match(r"Figure (\d+)", block).group(1))
    caps[n] = block

NUM = re.compile(r"[+\-−]?\d[\d,]*\.?\d*%?")


def norm(t):
    return t.replace("−", "-").replace(",", "")


def toks(s, drop_paren=False):
    s = str(s)
    if drop_paren:   # "+0.49 (34)": the n in brackets is context, not the number being checked
        s = re.sub(r"\([^)]*\)", "", s)
    return [norm(t) for t in NUM.findall(s)]


# Numbers drawn inside a panel (bar labels, row labels, annotations), not in the subtitle, checked by eye on the PNGs;
# and numbers the text prints in another format.
PANEL = {
    "uplift 90% interval (Fig 1 panel)": "Fig 1 (panel annotation)",
    "uplift 95% interval (Fig 1 panel)": "Fig 1 (panel annotation)",
    "2023 95% CI": "Fig 4 (row label)",
    "Fig 5: pressure, 0.15 s+ quicker vs 0.15 s+ slower": "text + Fig 5 (bar labels, as 13.1% / 7.3%)",
    "Fig 5: hoop thirds vs expected, slowest / fastest": "Fig 5 (bar labels); text says 15% more",
    "pressure rate, low v10 tercile": "text (rate; interval notebook only since the 12-07 figure swap)",
    "pressure rate, mid v10 tercile": "text (rate; interval notebook only since the 12-07 figure swap)",
    "pressure rate, high v10 tercile": "text (rate; interval notebook only since the 12-07 figure swap)",
    # printed in the text in another format
    "1 SD faster hoop: pressure rate (OR applied to the base rate)": "text (as 10.5% → 11.7%)",
}


def has(hay, tok):
    hay_toks = set(toks(hay))
    return tok in hay_toks or tok.lstrip("+-") in {h.lstrip("+-") for h in hay_toks}


rows = []
for r in RT.itertuples():
    ts = [t for t in toks(r.writeup, drop_paren=True) if t.lstrip("+-") not in ("",)]
    if str(r.writeup) in ("yes", "no") or not ts:
        rows.append((r.section, r.number, r.writeup, "claim (yes/no)"))
        continue
    where = []
    if all(has(text, t) for t in ts):
        where.append("text")
    for n, c in sorted(caps.items()):
        if all(has(c, t) for t in ts):
            where.append(f"Fig {n}")
    if not where and r.number in PANEL:
        where.append(PANEL[r.number])
    rows.append((r.section, r.number, r.writeup, ", ".join(where) if where else "notebook only"))
T = pd.DataFrame(rows, columns=["section", "number", "value", "where"])
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 60)
print(T.to_string(index=False))
print()
print(T["where"].map(lambda w: "text" if w.startswith("text") else ("figure only" if w.startswith("Fig") else w))
      .value_counts().to_string())
T.to_csv(os.path.join(OUT, "trace.csv"), index=False)
