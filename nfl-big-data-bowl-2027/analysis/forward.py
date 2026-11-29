"""Forward check (11-23 milestone, run 11-29): fit on draft classes 2023-24, predict the 2025 class.

Question (stated before the first run): do the combine tracking traits predict the same trait in NFL games for players
the model has never seen (the next draft class), and do they add to what the stopwatch and the weight already predict?
The same split a club would face: last year's rookies are known, this year's are not.

Pre-stated (11-29, before running):
  models per position group, OLS on standardized inputs, fitted on 2023+2024 players only:
    S  stopwatch-only : game trait ~ stopwatch time + combine weight           (the "nothing new" baseline)
    D  drill-only     : game trait ~ drill trait
    F  full           : game trait ~ drill trait + stopwatch time + combine weight
  the 7 pre-stated primary pairs of trait_translation.py (one per group) and, secondary, every BH q<0.10 pair there.
  PRIMARY metric: pooled 2025 Spearman rho of F's predictions vs observed game trait, predictions and observations
  ranked within group (so groups are comparable), over the 7 primaries; 90% CI by player bootstrap (2,000).
  Pass: pooled rho(F) >= 0.2 with the CI above 0.  Also reported: rho(F) - rho(S) on the same 2025 players (paired
  bootstrap), per group, and the do-nothing check: a model fitted on shuffled 2023-24 targets (mean of 200 shuffles).
Usage: python forward.py DATA_DIR CACHE_DIR > forward_out.txt
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trait_translation as tt

RNG = np.random.default_rng(11)


def fit_predict(tr, te, xs, y):
    X = tr[xs].values.astype(float); mu, sd = X.mean(0), X.std(0) + 1e-9
    A = np.c_[np.ones(len(tr)), (X - mu) / sd]
    b, *_ = np.linalg.lstsq(A, tr[y].values.astype(float), rcond=None)
    Xt = (te[xs].values.astype(float) - mu) / sd
    return np.c_[np.ones(len(te)), Xt] @ b, b


def sp(a, b):
    return pd.Series(a).rank().corr(pd.Series(b).rank())


def boot(fn, n, B=2000):
    out = []
    for _ in range(B):
        i = RNG.integers(0, n, n)
        out.append(fn(i))
    return np.nanpercentile(out, [5, 95])


def main(data, cache):
    pl = pd.read_csv(os.path.join(data, "players.csv")).set_index("nfl_id")
    cr = pd.read_csv(os.path.join(data, "combine_results.csv")).drop_duplicates("nfl_id").set_index("nfl_id")
    grp = pl.nfl_position.map(tt.GROUP)
    D, _ = tt.drill_traits(tt.drill_table(data))
    G, _ = tt.game_traits(tt.game_plays(data, cache), grp)
    J = D.join(G, how="inner").join(grp.rename("grp")).join(pl.draft_year).join(
        cr[["forty", "ten_yd_split", "three_cone", "combine_weight"]])
    R = pd.read_csv(os.path.join(cache, "trait_translation_pairs.csv"))
    pairs = [(g, *tt.PRIMARY[g], True) for g in tt.GROUPS]
    pairs += [(r.grp, r.drill, r.game, False) for r in R[(R.q < 0.10) & ~R.primary].itertuples()]
    print("FORWARD CHECK  fit on draft classes 2023-24, predict 2025 (players never seen by the fit)")
    print("rho = Spearman on 2025 players; CI = 90% player bootstrap; S stopwatch+weight, D drill trait, F drill+stopwatch+weight;"
          " null = mean rho(F) over 200 fits on shuffled 2023-24 targets\n")
    pool = []
    for g, d, t, prim in pairs:
        sw = tt.STOPWATCH[d]
        k = J[J.grp == g][[d, t, sw, "combine_weight", "draft_year"]].dropna()
        tr, te = k[k.draft_year < 2025], k[k.draft_year == 2025]
        if len(tr) < 15 or len(te) < 8:
            print(f"{'*' if prim else ' '} {g:5s} {d:9s}-> {t:7s} skipped (train {len(tr)}, 2025 {len(te)})")
            continue
        pS, _ = fit_predict(tr, te, [sw, "combine_weight"], t)
        pD, bD = fit_predict(tr, te, [d], t)
        pF, bF = fit_predict(tr, te, [d, sw, "combine_weight"], t)
        y = te[t].values
        rS, rD, rF = sp(pS, y), sp(pD, y), sp(pF, y)
        ciF = boot(lambda i: sp(pF[i], y[i]), len(y))
        ciFS = boot(lambda i: sp(pF[i], y[i]) - sp(pS[i], y[i]), len(y))
        nul = []
        for _ in range(200):
            trs = tr.copy(); trs[t] = RNG.permutation(trs[t].values)
            nul.append(sp(fit_predict(trs, te, [d, sw, "combine_weight"], t)[0], y))
        print(f"{'*' if prim else ' '} {g:5s} {d:9s}-> {t:7s} train {len(tr):3d} 2025 {len(te):3d}  rho S {rS:+.2f}  D {rD:+.2f}  "
              f"F {rF:+.2f} [{ciF[0]:+.2f},{ciF[1]:+.2f}]  F-S {rF - rS:+.2f} [{ciFS[0]:+.2f},{ciFS[1]:+.2f}]  null {np.mean(nul):+.2f}  "
              f"drill coef (F, sd units) {bF[1]:+.2f}")
        if prim:
            pool.append(pd.DataFrame({"g": g, "pF": pd.Series(pF).rank(pct=True).values, "pS": pd.Series(pS).rank(pct=True).values,
                                      "y": pd.Series(y).rank(pct=True).values}))
    P = pd.concat(pool, ignore_index=True)
    rF = sp(P.pF.values, P.y.values); rS = sp(P.pS.values, P.y.values)
    ci = boot(lambda i: sp(P.pF.values[i], P.y.values[i]), len(P))
    ciD = boot(lambda i: sp(P.pF.values[i], P.y.values[i]) - sp(P.pS.values[i], P.y.values[i]), len(P))
    print(f"\n== PRIMARY (pooled over the 7 primaries, ranks within group): n {len(P)} 2025 players  rho F {rF:+.2f} "
          f"[{ci[0]:+.2f},{ci[1]:+.2f}]  rho S {rS:+.2f}  F-S {rF - rS:+.2f} [{ciD[0]:+.2f},{ciD[1]:+.2f}]")
    print(f"   pass (rho F >= 0.2 and CI above 0): {bool(rF >= 0.2 and ci[0] > 0)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
