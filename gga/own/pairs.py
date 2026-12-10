"""Paired comparison of two agents over several seeds on the practice ground (ours).

    python -I gga/own/pairs.py PG_RUNS_DIR A_PREFIX B_PREFIX SALT [SALT ...]

Run directories are <PG_RUNS_DIR>/<prefix><suffix>, where the suffix is "" for the salt "own1210" (the first run
had no suffix; its v4 run is v4_1210) and "_<salt>" otherwise. For each game, the A-B score difference is averaged over the seeds; the games
are the units (13 values) and get a t interval (95%). The per-seed means (one value per seed) are shown too, with
their own t interval (few seeds: wide).
"""
import json
import math
import statistics as stx
import sys
from pathlib import Path

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 20: 2.086, 30: 2.042}


def t975(df):
    return T975.get(df) or T975[max(k for k in T975 if k <= df)]


def scores(run: Path):
    out = {}
    for ep in run.glob("*/episode.json"):
        e = json.loads(ep.read_text())
        out[ep.parent.name] = (e.get("score") or 0.0, e.get("status"))
    return out


def interval(xs):
    m = stx.mean(xs)
    if len(xs) < 2:
        return m, float("nan"), float("nan")
    h = t975(len(xs) - 1) * stx.stdev(xs) / math.sqrt(len(xs))
    return m, m - h, m + h


def main():
    root, a, b, salts = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
    per_game, per_seed, bad = {}, [], 0
    for s in salts:
        suf = "" if s == "own1210" else f"_{s}"
        def rd(pre):
            d = root / f"{pre}{suf}"
            return d if d.is_dir() or s != "own1210" else root / f"{pre}_1210"   # the first v4 run is v4_1210
        ra, rb = scores(rd(a)), scores(rd(b))
        common = sorted(set(ra) & set(rb))
        bad += sum(ra[g][1] != "ok" or rb[g][1] != "ok" for g in common)
        d = [ra[g][0] - rb[g][0] for g in common]
        for g, x in zip(common, d):
            per_game.setdefault(g, []).append(x)
        ma, mb = stx.mean(ra[g][0] for g in common), stx.mean(rb[g][0] for g in common)
        per_seed.append(ma - mb)
        print(f"seed {s:9s}: {a}{suf} {ma:.4f}  {b}{suf} {mb:.4f}  diff {ma - mb:+.4f}  ({len(common)} games)")
    print(f"\nper game, mean over {len(salts)} seeds ({a} - {b}):")
    for g, xs in sorted(per_game.items()):
        print(f"  {g:24s} {stx.mean(xs):+.3f}   [{', '.join(f'{x:+.3f}' for x in xs)}]")
    m, lo, hi = interval([stx.mean(xs) for xs in per_game.values()])
    print(f"\ngames as units: mean {m:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}] (n={len(per_game)} games)")
    m2, lo2, hi2 = interval(per_seed)
    print(f"seeds as units: mean {m2:+.4f}, 95% CI [{lo2:+.4f}, {hi2:+.4f}] (n={len(per_seed)} seeds)")
    print(f"episodes not ok: {bad}")


main()
