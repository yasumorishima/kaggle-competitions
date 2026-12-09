"""Does the gap between a rookie's game get-off and his hoop expectation persist? (2026-12-09)

Question (fixed before the run): the write-up's in-season use says "compare a rookie's observed get-off with the
expectation from his drill; a gap that persists inside the same situations points to technique or assignment".
That is only useful if the gap is a stable player trait, not play-to-play noise. We test it two ways:

  (A) year to year (main test): DL rookies of the 2023 and 2024 drafts with a tracked hoop rep and 20+ get-off plays
      in both their first and their second NFL season. Gap in season 1 against gap in season 2.
  (B) inside the rookie season: all three classes, weeks 1-9 against weeks 10+ of the first season (20+ plays each).

Gap of a player in a period = his situation-adjusted mean get-off in that period minus the expectation from hoop time.
  * situation adjustment: play-level OLS of player_get_off on position + pass play + shotgun + down + yards to go +
    lined up on the edge, fitted on every DL play of the period; the player's mean residual is his adjusted get-off;
  * expectation: OLS of the adjusted get-off on hoop duration across the period's players (the same linear fit a team
    would use; for the period, not tuned on the other one).
  So the gap is the part of get-off that neither the situation mix nor the hoop explains.
Pass rule for (A), fixed now: Spearman rho between the season-1 and season-2 gaps >= 0.30 and the 90% player-bootstrap
interval above zero. (B) and the pass-plays-only version of (A) ("inside the same situations") are reported beside it.
A reference: the same correlation for adjusted get-off without removing the hoop, to show how much of the persistence
the hoop already explains.

Usage: python3 -I gap_persist.py DATA_DIR    (reads players, combine_tracking, player_play, games)
"""
import os
import sys

import numpy as np
import pandas as pd

HZ = 10
DL = ["DE", "DT", "NT", "OLB"]
MIN_PLAYS = 20
D = sys.argv[1]

pl = pd.read_csv(os.path.join(D, "players.csv")).set_index("nfl_id")
g = pd.read_csv(os.path.join(D, "games.csv"), usecols=["game_id", "season", "week"])
ct = pd.read_csv(os.path.join(D, "combine_tracking.csv"),
                 usecols=["nfl_id", "entity_type", "drill_name", "event_id", "attempt", "time", "x", "y"])
ct = ct[(ct.entity_type == "PLAYER") & (ct.drill_name == "RUN_THE_HOOP_DRILL")]
hoop = {}
for (pid, eid, att), t in ct.groupby(["nfl_id", "event_id", "attempt"]):
    t = t.sort_values("time")
    sp = np.hypot(np.gradient(t.x.values), np.gradient(t.y.values)) * HZ
    mv = np.nonzero(sp > 0.5)[0]
    if len(mv) >= 5:
        d = (mv[-1] - mv[0]) / HZ
        hoop[pid] = min(d, hoop.get(pid, np.inf))
hoop = pd.Series(hoop, name="hoop")
del ct

pp = pd.read_csv(os.path.join(D, "player_play.csv"),
                 usecols=["game_id", "nfl_id", "down", "yards_to_go", "offense_formation", "pass_result",
                          "lined_up_position", "player_get_off"]).dropna(subset=["player_get_off"])
pp["pos"] = pl.nfl_position.reindex(pp.nfl_id).values
pp = pp[pp.pos.isin(DL)].merge(g, on="game_id")
pp["dy"] = pl.draft_year.reindex(pp.nfl_id).values
pp["nfl_season"] = pp.season - pp.dy + 1          # 1 = rookie season
pp["pass_play"] = pp.pass_result.notna().astype(float)
pp["shotgun"] = (pp.offense_formation == "SHOTGUN").astype(float)
pp["ytg"] = pp.yards_to_go.clip(upper=20).astype(float)
pp["edge"] = (pp.lined_up_position == "EDGE").astype(float)
pp["down"] = pp.down.fillna(1).astype(int)
pp = pp[pp.nfl_id.isin(hoop.index)]


def adjusted(d):
    """Player mean of the play-level residual after position + situation (OLS with dummies)."""
    X = pd.get_dummies(d[["pos"]].assign(down=d.down.astype(str)), drop_first=True).astype(float)
    X = X.assign(pass_play=d.pass_play, shotgun=d.shotgun, ytg=d.ytg, edge=d.edge, const=1.0)
    beta = np.linalg.lstsq(X.values, d.player_get_off.values, rcond=None)[0]
    res = d.player_get_off.values - X.values @ beta
    a = pd.DataFrame({"nfl_id": d.nfl_id.values, "r": res}).groupby("nfl_id").r.agg(["mean", "size"])
    return a[a["size"] >= MIN_PLAYS]["mean"]


def gap(adj):
    h = hoop.reindex(adj.index)
    b = np.polyfit(h.values, adj.values, 1)
    return adj - np.polyval(b, h.values)


def srho(a, b):
    return np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1]


def boot90(a, b, B=4000, seed=1209):
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    v = [srho(a[i], b[i]) for i in (rng.integers(0, len(a), len(a)) for _ in range(B))]
    return np.nanpercentile(v, [5, 95])


def compare(label, d1, d2):
    a1, a2 = adjusted(d1), adjusted(d2)
    ids = a1.index.intersection(a2.index)
    a1, a2 = a1[ids], a2[ids]
    g1, g2 = gap(a1), gap(a2)
    r, ci = srho(g1, g2), boot90(g1.values, g2.values)
    r0 = srho(a1, a2)
    print(f"{label}: n {len(ids)}; gap rho {r:+.2f}, 90% [{ci[0]:+.2f}, {ci[1]:+.2f}];  adjusted get-off without the "
          f"hoop removed {r0:+.2f};  hoop vs period-1 adjusted get-off {srho(hoop[ids], a1):+.2f}")
    return dict(label=label, n=len(ids), rho=r, lo=ci[0], hi=ci[1], rho_no_hoop=r0, g1=g1, g2=g2)


print(f"DL plays with get-off {len(pp):,}, players with a hoop rep {pp.nfl_id.nunique()}")
out = []
yA = pp[pp.dy.isin([2023, 2024])]
out.append(compare("(A) season 1 vs season 2, 2023-24 classes", yA[yA.nfl_season == 1], yA[yA.nfl_season == 2]))
pA = yA[yA.pass_play == 1]
out.append(compare("(A, pass plays only) season 1 vs season 2", pA[pA.nfl_season == 1], pA[pA.nfl_season == 2]))
r1 = pp[pp.nfl_season == 1]
out.append(compare("(B) rookie season, weeks 1-9 vs 10+", r1[r1.week <= 9], r1[r1.week >= 10]))
A = out[0]
ok = A["rho"] >= 0.30 and A["lo"] > 0
print(f"pass rule (A: rho >= 0.30 and 90% interval above 0): {'PASS' if ok else 'FAIL'}")
# the size of a persistent gap: players whose season-1 gap is in the outer fifth, and their season-2 gap
q = A["g1"].quantile([0.2, 0.8])
lo_, hi_ = A["g1"] <= q.iloc[0], A["g1"] >= q.iloc[1]
print(f"season-1 gap quicker fifth (n {lo_.sum()}): season-1 mean {A['g1'][lo_].mean():+.3f} s -> season-2 "
      f"{A['g2'][lo_].mean():+.3f} s;  slower fifth (n {hi_.sum()}): {A['g1'][hi_].mean():+.3f} -> "
      f"{A['g2'][hi_].mean():+.3f} s")
