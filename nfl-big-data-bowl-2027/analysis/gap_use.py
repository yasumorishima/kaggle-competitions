"""Is the in-season gap usable? When can a team trust it, and does it move pressure? (2026-12-18)

Why: the 12-07 judge review said the write-up's central team use, "compare a rookie's observed get-off with his hoop
expectation", is not validated with data. 12-09 showed the season-1 gap predicts the season-2 gap (rho +0.55). That
says the gap is a trait, but not (1) how early in a season a coach can read it, nor (2) whether it says anything about
an outcome the team cares about. A coach meets the gap week by week, so we test it the way he would meet it: the first
K snaps of a rookie's season against the rest of the same season.

Questions and pass rules, fixed before the run:
  Set: DL rookies (DE/DT/NT/OLB) of the 2023-25 drafts with a tracked hoop rep, rookie season only, plays in game order
       (week, game, play). Early window = the player's first K = 50 get-off plays. Players qualify with 50+ further
       get-off plays and 30+ further pass-rush snaps after the window.
  Get-off is situation adjusted: residual of a play-level OLS on position + pass play + shotgun + down + yards to go +
       lined up on the edge (fitted on all rookie-season plays of the set; no player identity in it).
  Expectation: OLS line of a player's full-season adjusted get-off on hoop duration, fitted leaving the player out (as a
       team would use a line fitted on other players). Early gap = early-window adjusted mean - expectation.
  T1 (when to trust it): Spearman of the early gap (first 50 snaps) with the rest-of-season gap.
       Pass: rho >= 0.30 and the 90% player-bootstrap interval above 0. K = 25 and 100 are reported beside it.
  T2 (does it move an outcome; the main test): pressure surprise = the player's mean residual of a play-level linear
       probability model of pressure (time to pressure, hurry or sack) on position + shotgun + down + yards to go +
       edge + z(hoop), over his rest-of-season pass-rush snaps. Spearman of the early gap with the pressure surprise.
       Pass: rho <= -0.20 (slower than expected -> fewer pressures than expected) and the 90% interval below 0.
       Beside it: the same with the early raw adjusted get-off (hoop not removed), and the pressure rates of the
       quicker and slower fifths of early gap.
  T3 (what the hoop is worth once snaps exist; descriptive): predict the rest-of-season adjusted mean from the first k
       plays (k = 0, 10, 25, 50) by empirical Bayes, shrinking toward 0 (the position mean) or toward the hoop
       expectation. Mean squared error of both, the paired reduction with a 90% player-bootstrap interval, and the
       prior's worth in snaps (sigma_e^2 / tau_res^2 - sigma_e^2 / tau^2).

Usage: python3 -I gap_use.py DATA_DIR    (reads players, combine_tracking, player_play, games)
"""
import os
import sys

import numpy as np
import pandas as pd

HZ = 10
DL = ["DE", "DT", "NT", "OLB"]
K, REST_MIN, RUSH_MIN = 50, 50, 30
B = 4000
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
                 usecols=["game_id", "play_id", "nfl_id", "down", "yards_to_go", "offense_formation", "pass_result",
                          "lined_up_position", "player_get_off", "blitzing", "time_to_pressure",
                          "time_to_qb_hurry", "sack"]).dropna(subset=["player_get_off"])
pp["pos"] = pl.nfl_position.reindex(pp.nfl_id).values
pp = pp[pp.pos.isin(DL) & pp.nfl_id.isin(hoop.index)].merge(g, on="game_id")
pp["dy"] = pl.draft_year.reindex(pp.nfl_id).values
pp = pp[pp.season == pp.dy].copy()                                  # rookie season
pp["pass_play"] = pp.pass_result.notna().astype(float)
pp["shotgun"] = (pp.offense_formation == "SHOTGUN").astype(float)
pp["ytg"] = pp.yards_to_go.clip(upper=20).astype(float)
pp["edge"] = (pp.lined_up_position == "EDGE").astype(float)
pp["down"] = pp.down.fillna(1).astype(int)
pp["rush"] = pp.blitzing.astype(str).str.upper().isin(["TRUE", "1", "1.0"])
pp["pr"] = (pp.time_to_pressure.notna() | pp.time_to_qb_hurry.notna() | (pp.sack.fillna(0) > 0)).astype(float)
pp = pp.sort_values(["nfl_id", "week", "game_id", "play_id"]).reset_index(drop=True)
pp["k"] = pp.groupby("nfl_id").cumcount()                           # 0-based order of the player's get-off plays


def design(d, extra=()):
    X = pd.get_dummies(d[["pos"]].assign(down=d.down.astype(str)), drop_first=True).astype(float)
    X = X.assign(shotgun=d.shotgun, ytg=d.ytg, edge=d.edge, const=1.0)
    for c in extra:
        X[c] = d[c].values
    return X.values


Xg = design(pp.assign(), extra=("pass_play",))
pp["res"] = pp.player_get_off.values - Xg @ np.linalg.lstsq(Xg, pp.player_get_off.values, rcond=None)[0]

full = pp.groupby("nfl_id").res.mean()
h_all = hoop.reindex(full.index)


def loo_expect(ids):
    """Expectation for each player from a hoop line fitted on all other players' full-season adjusted means."""
    e = {}
    for i in ids:
        o = full.index != i
        b = np.polyfit(h_all.values[o], full.values[o], 1)
        e[i] = np.polyval(b, hoop[i])
    return pd.Series(e)


def srho(a, b):
    return np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1]


def boot(fn, n, seed):
    rng = np.random.default_rng(seed)
    return np.nanpercentile([fn(rng.integers(0, n, n)) for _ in range(B)], [5, 95])


def window(Kw):
    """Per-player early mean (first Kw plays), rest-of-season mean, rest pass-rush snaps, for qualifying players."""
    e = pp[pp.k < Kw].groupby("nfl_id").res.agg(["mean", "size"])
    r = pp[pp.k >= Kw]
    rm = r.groupby("nfl_id").res.agg(["mean", "size"])
    rush_n = r[r.rush].groupby("nfl_id").size()
    ok = e.index[e["size"] == Kw].intersection(rm.index[rm["size"] >= REST_MIN]).intersection(
        rush_n.index[rush_n >= RUSH_MIN])
    return e.loc[ok, "mean"], rm.loc[ok, "mean"], ok


print(f"rookie-season DL get-off plays {len(pp):,}; players with a hoop rep {pp.nfl_id.nunique()}; "
      f"pass-rush snaps {int(pp.rush.sum()):,}; pressure rate {pp[pp.rush].pr.mean():.3f}")

# ---- T1: early gap vs rest-of-season gap --------------------------------------------------------------------------
print("\nT1  early gap vs rest-of-season gap")
T1 = {}
for Kw in (25, 50, 100):
    em, rm, ok = window(Kw)
    ex = loo_expect(ok)
    g1, g2 = (em - ex).values, (rm - ex).values
    r = srho(g1, g2)
    ci = boot(lambda j: srho(g1[j], g2[j]), len(ok), 1218 + Kw)
    r0 = srho(em.values, rm.values)
    T1[Kw] = (len(ok), r, ci)
    print(f"  first {Kw:3d} snaps: n {len(ok)}; gap rho {r:+.2f}, 90% [{ci[0]:+.2f}, {ci[1]:+.2f}]; "
          f"adjusted get-off without the hoop removed {r0:+.2f}")
n1, r1, c1 = T1[K]
print(f"  T1 pass rule (K=50: rho >= 0.30 and 90% interval above 0): {'PASS' if r1 >= 0.30 and c1[0] > 0 else 'FAIL'}")

# ---- T2: early gap vs rest-of-season pressure surprise ------------------------------------------------------------
print("\nT2  early gap (first 50 snaps) vs rest-of-season pressure beyond position, situation and hoop")
em, rm, ok = window(K)
ex = loo_expect(ok)
gap_e = em - ex
rr = pp[(pp.k >= K) & pp.rush & pp.nfl_id.isin(ok)].copy()
rr["zh"] = ((hoop - hoop[ok].mean()) / hoop[ok].std()).reindex(rr.nfl_id).values
Xp = design(rr, extra=("zh",))
rr["pres"] = rr.pr.values - Xp @ np.linalg.lstsq(Xp, rr.pr.values, rcond=None)[0]
surp = rr.groupby("nfl_id").pres.mean().reindex(ok)
a, s = gap_e.reindex(ok).values, surp.values
r2 = srho(a, s)
c2 = boot(lambda j: srho(a[j], s[j]), len(ok), 1219)
r2raw = srho(em.reindex(ok).values, s)
c2raw = boot(lambda j: srho(em.reindex(ok).values[j], s[j]), len(ok), 1220)
print(f"  n {len(ok)} players, {len(rr):,} rest-of-season pass-rush snaps")
print(f"  early gap vs pressure surprise: rho {r2:+.2f}, 90% [{c2[0]:+.2f}, {c2[1]:+.2f}]")
print(f"  early raw adjusted get-off (hoop not removed) vs pressure surprise: rho {r2raw:+.2f}, "
      f"90% [{c2raw[0]:+.2f}, {c2raw[1]:+.2f}]")
print(f"  T2 pass rule (rho <= -0.20 and 90% interval below 0): {'PASS' if r2 <= -0.20 and c2[1] < 0 else 'FAIL'}")
q = gap_e.reindex(ok).quantile([0.2, 0.8])
fast_ids, slow_ids = ok[a <= q.iloc[0]], ok[a >= q.iloc[1]]
for lab, ids_ in (("quicker than expected fifth", fast_ids), ("slower than expected fifth", slow_ids)):
    d_ = rr[rr.nfl_id.isin(ids_)]
    print(f"  {lab} (n {len(ids_)}): early gap {gap_e[ids_].mean():+.3f} s; rest-of-season pressure "
          f"{d_.pr.mean():.3f} on {len(d_):,} snaps, surprise {d_.pres.mean():+.3f}")
# player-bootstrap interval of the quicker-minus-slower pressure-rate difference (snap-weighted)
_fs = rr[rr.nfl_id.isin(fast_ids)].groupby("nfl_id").pr.agg(["sum", "size"])
_ss = rr[rr.nfl_id.isin(slow_ids)].groupby("nfl_id").pr.agg(["sum", "size"])
rng = np.random.default_rng(1221)
dd = []
for _ in range(B):
    f_ = _fs.iloc[rng.integers(0, len(_fs), len(_fs))].sum()
    s_ = _ss.iloc[rng.integers(0, len(_ss), len(_ss))].sum()
    dd.append(f_["sum"] / f_["size"] - s_["sum"] / s_["size"])
diff = _fs["sum"].sum() / _fs["size"].sum() - _ss["sum"].sum() / _ss["size"].sum()
print(f"  quicker minus slower fifth, rest-of-season pressure rate: {diff:+.3f}, 90% "
      f"[{np.percentile(dd, 5):+.3f}, {np.percentile(dd, 95):+.3f}]")

# ---- T3: the hoop as an in-season prior -----------------------------------------------------------------------------
print("\nT3  predicting the rest-of-season adjusted mean from the first k plays (empirical Bayes)")
sig2 = pp.groupby("nfl_id").res.var().mean()                          # within-player play variance
tau2 = max(full.var() - (sig2 / pp.groupby("nfl_id").size()).mean(), 1e-6)
e_full = loo_expect(full.index)
tau2r = max(((full - e_full) ** 2).mean() - (sig2 / pp.groupby("nfl_id").size()).mean(), 1e-6)
print(f"  sigma_e {np.sqrt(sig2):.3f} s, tau {np.sqrt(tau2):.3f} s, tau after the hoop {np.sqrt(tau2r):.3f} s; "
      f"prior worth: position mean {sig2 / tau2:.1f} snaps, hoop expectation {sig2 / tau2r:.1f} snaps -> "
      f"the hoop adds {sig2 / tau2r - sig2 / tau2:.1f} snaps")
_, rm50, ok50 = window(K)                                             # common player set and target for every k
ex50 = loo_expect(ok50)
for k in (0, 10, 25, 50):
    if k:
        em_k = pp[(pp.k < k) & pp.nfl_id.isin(ok50)].groupby("nfl_id").res.mean().reindex(ok50)
    else:
        em_k = pd.Series(0.0, index=ok50)
    w0, w1 = k / (k + sig2 / tau2), k / (k + sig2 / tau2r)
    p0 = w0 * em_k
    p1 = w1 * em_k + (1 - w1) * ex50
    e0, e1 = ((rm50 - p0) ** 2).values, ((rm50 - p1) ** 2).values
    red = 1 - e1.mean() / e0.mean()
    ci = boot(lambda j: 1 - e1[j].mean() / e0[j].mean(), len(ok50), 1222 + k)
    print(f"  k {k:2d}: n {len(ok50)}; RMSE toward position mean {np.sqrt(e0.mean()):.4f} s, toward hoop "
          f"{np.sqrt(e1.mean()):.4f} s; MSE reduction {red:+.1%}, 90% [{ci[0]:+.1%}, {ci[1]:+.1%}]")
