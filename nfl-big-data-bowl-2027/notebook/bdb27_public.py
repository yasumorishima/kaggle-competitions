# %% [markdown]
# # Run the Hoop, Win the Snap: reproduction notebook
#
# This notebook recomputes every number and all nine figures of the write-up from the competition files.
# It runs top to bottom on CPU (4 cores, about 4 minutes; about 7 on a Kaggle CPU session) and imports nothing outside the standard Kaggle image.
#
# Structure:
#
# 0. Setup and the data
# 1. Combine drill features (run the hoop, 40-yard dash) and game get-off
# 1b. The 30-feature drill screen that picked hoop duration, with its max-statistic permutation test
# 2. The target: shrunken get-off (Figure 3) and the drill itself (Figure 2)
# 3. Result 1: the hoop predicts get-off (Figure 1, drawn at the end of section 4)
# 4. Result 2: it is not just usage (Figure 4)
# 4b. Result 3: quicker get-off wins snaps, and the hoop predicts pressure (Figure 5)
# 5. Robustness: the 2023 class
# 6. Game tracking: the same physical traits measured in games
# 7. Result 4: the 40-yard first second (Figure 6) and defensive-tackle pressure (text only)
# 8. Result 4: the in-sample map (Figure 7) and the forward check on the 2025 class (Figure 8)
# 8b. How a team would use it: the player card for the 2025 class (Figure 9)
# 8c. Does the gap persist from season 1 to season 2?
# 8d. When can a coach read the gap, and does it move pressure?
# 9. Every number in one table
#
# Every number goes into a results table with the value printed in the write-up (its text or a figure subtitle) next
# to it, so a reader can check them one by one. The write-up keeps intervals in the figure subtitles, so they are
# computed here and drawn into the figures, never typed by hand. Random parts (bootstraps, permutations) use fixed seeds, so a rerun gives the same digits.

# %%
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one BLAS thread per worker process
    os.environ.setdefault(_v, "1")

import itertools  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from scipy.stats import chi2, norm, rankdata, spearmanr  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore")
T0 = time.time()


def find_data():
    """Kaggle input folder, or BDB_DATA / the first argument for a local run."""
    cands = [os.environ.get("BDB_DATA"), sys.argv[1] if len(sys.argv) > 1 else None,
             "/kaggle/input/nfl-big-data-bowl-2027", "/kaggle/input/competitions/nfl-big-data-bowl-2027"]
    for c in cands:
        if not c:
            continue
        for d in (c, os.path.join(c, "nfl-big-data-bowl-2027")):
            if os.path.exists(os.path.join(d, "players.csv")):
                return d
    raise FileNotFoundError("competition files not found; set BDB_DATA")


DATA = find_data()
OUT = os.environ.get("BDB_OUT") or ("/kaggle/working" if os.path.isdir("/kaggle/working") else "bdb27_out")
os.makedirs(OUT, exist_ok=True)
N_JOBS = int(os.environ.get("BDB_JOBS", min(4, os.cpu_count() or 1)))
HZ = 10
print("data:", DATA, " figures to:", OUT, " worker processes:", N_JOBS)

RESULTS = []
CAPTIONS = []   # figure titles + subtitles, written to captions.txt so the numbers in them can be checked too


def rep(section, name, writeup, ours):
    """Record one number: the value in the write-up and the value computed here (both as printed text)."""
    same = ours.replace("−", "-") == writeup.replace("−", "-")
    RESULTS.append(dict(section=section, number=name, writeup=writeup, notebook=ours, match=same))
    print(f"  [{section}] {name}: {ours}   (write-up: {writeup})")


def pmap(fn, items):
    """Map over items in worker processes (fork: workers see every global defined so far)."""
    if N_JOBS <= 1:
        return [fn(i) for i in items]
    with ProcessPoolExecutor(N_JOBS, mp_context=mp.get_context("fork")) as ex:
        return list(ex.map(fn, items, chunksize=max(1, len(items) // (8 * N_JOBS))))


def lap(label):
    print(f"--- {label}: {time.time() - T0:.0f} s elapsed")


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white"})
BLUE, ORANGE, GREY, INK = "#2a78d6", "#eb6834", "#8a8984", "#222222"
RED, LIGHT = "#d1495b", "#e6e5e1"
YEAR_COL = {2023: "#4e79a7", 2024: "#f28e2b", 2025: "#59a14f"}
# One house style for all nine figures (fixed 2026-12-01, figure check for the 12-07 milestone):
#  * the title is the claim, as a sentence, with the figure number; a grey subtitle gives who, n, method and interval;
#  * axis labels in words with units and the direction that is "better"; no code names;
#  * the same colours mean the same thing everywhere: blue = tracked drill, orange = stopwatch, draft years as YEAR_COL;
#  * 10 inches wide at 150 dpi, so the text has the same size in every figure.
FIG_W, DPI = 10.0, 150


def headline(fig, num, claim, sub):
    """Claim title + subtitle above the panels; call after the panels are drawn, then save."""
    import textwrap
    w_in, h_in = fig.get_size_inches()
    lines = textwrap.wrap(sub, width=int(w_in * 13.5))
    t_in = 0.12 + 0.30 + 0.19 * len(lines) + 0.12
    fig.tight_layout(rect=(0, 0, 1, 1 - t_in / h_in))
    fig.text(0.012, 1 - 0.10 / h_in, f"Figure {num}. {claim}", ha="left", va="top", fontsize=13, weight="bold",
             color=INK)
    fig.text(0.012, 1 - 0.44 / h_in, "\n".join(lines), ha="left", va="top", fontsize=9.5, color="#555555",
             linespacing=1.35)
    CAPTIONS.append(f"Figure {num}. {claim}\n{sub}\n")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=DPI)
    plt.close(fig)

# %% [markdown]
# ## 0. The data
#
# * `players.csv`: position, draft year and draft slot.
# * `combine_results.csv`: the stopwatch drills and size. These eight measurements plus the draft slot are the "base"
#   that a club already has.
# * `combine_tracking.csv`: 10 Hz tracking of every Combine drill.
# * `player_play.csv`: one row per player and play, with the league's `player_get_off`, pressure fields and situation.
# * `game_tracking_<year>.csv`: 10 Hz tracking of the rookies in games (no opponents, no ball).

# %%
pl = pd.read_csv(os.path.join(DATA, "players.csv")).set_index("nfl_id")
cr = pd.read_csv(os.path.join(DATA, "combine_results.csv")).drop_duplicates("nfl_id").set_index("nfl_id")
STOPWATCH8 = ["forty", "ten_yd_split", "three_cone", "short_shuttle", "vertical", "broad_jump", "combine_height",
              "combine_weight"]
BASE9 = STOPWATCH8 + ["draft_overall_pick"]
base = cr[STOPWATCH8].join(pl.draft_overall_pick)                      # the 9 base covariates (Results 1-2)
base_log = cr[STOPWATCH8].join(np.log(pl.draft_overall_pick).rename("log_pick"), how="outer")  # Result 3
SMALL = ["forty", "ten_yd_split", "combine_weight", "log_pick"]       # Result 3 pre-registered base
FULL = STOPWATCH8 + ["log_pick"]
DL_POS = ["DE", "DT", "NT", "OLB"]

ct = pd.read_csv(os.path.join(DATA, "combine_tracking.csv"),
                 usecols=["event_id", "nfl_id", "entity_type", "time", "drill_type", "drill_name", "attempt", "x", "y"])
ct = ct[ct.entity_type == "PLAYER"]
pp_all = pd.read_csv(os.path.join(DATA, "player_play.csv"),
                     usecols=["game_id", "play_id", "nfl_id", "down", "yards_to_go", "offense_formation", "pass_result",
                              "lined_up_position", "player_get_off", "blitzing", "time_to_pressure",
                              "time_to_qb_hurry", "sack", "route_ran", "play_nullified_by_penalty"])
print("players", len(pl), " combine tracking rows", len(ct), " player-plays", len(pp_all))
lap("read tables")

# %% [markdown]
# ## 1. Features
#
# **Hoop duration** (chosen in October from a screen of 30 drill features, section 1b; from then on the only hoop
# feature used): speed from the 10 Hz positions; the active part of an attempt runs from the first to the last frame
# above 0.5 yd/s; a player's value is his best (shortest) attempt.
#
# **Get-off**: the per-play `player_get_off` for DE / DT / NT / OLB, with the situation of each play.

# %%
def hoop_feats(x, y):
    sp = np.hypot(np.gradient(x), np.gradient(y)) * HZ
    mv = np.nonzero(sp > 0.5)[0]
    if len(mv) < 5:
        return None
    a, b = mv[0], mv[-1]
    return dict(dur=(b - a) / HZ)


hoop_rows, hoop_tracks = [], {}
for (pid, eid, att), g in ct[ct.drill_name == "RUN_THE_HOOP_DRILL"].groupby(["nfl_id", "event_id", "attempt"]):
    g = g.sort_values("time")
    f = hoop_feats(g.x.values, g.y.values)
    if f:
        hoop_rows.append(dict(nfl_id=pid, dur=f["dur"]))
        if pid not in hoop_tracks or f["dur"] < hoop_tracks[pid][0]:
            hoop_tracks[pid] = (f["dur"], g.x.values, g.y.values)
hoop = pd.DataFrame(hoop_rows).sort_values("dur").groupby("nfl_id").first().dur.rename("hoop_dur")

pp = pp_all.dropna(subset=["player_get_off"]).copy()
pp["pos"] = pl.nfl_position.reindex(pp.nfl_id).values
pp = pp[pp.pos.isin(DL_POS)].copy()
pp["pass_play"] = pp.pass_result.notna().astype(float)
pp["shotgun"] = (pp.offense_formation == "SHOTGUN").astype(float)
pp["ytg"] = pp.yards_to_go.clip(upper=20).astype(float)
pp["edge"] = (pp.lined_up_position == "EDGE").astype(float)
pp["down"] = pp.down.astype(int)
pp = pp[["game_id", "play_id", "nfl_id", "pos", "player_get_off", "pass_play", "shotgun", "down", "ytg", "edge"]]
n_plays = pp.groupby("nfl_id").size()
ids = n_plays.index[n_plays >= 5].intersection(hoop.index).intersection(base.index)   # the analysis set
df = pp[pp.nfl_id.isin(ids)].copy()
pos = pl.nfl_position.reindex(ids)
yr = pl.draft_year.reindex(ids)
x_hoop = hoop.reindex(ids)

print("Data and definitions")
rep("Data", "DL rookies tracked (players.csv)", "118", f"{int(pl.nfl_position.isin(DL_POS).sum())}")
rep("Data", "of them with get-off", "115", f"{len(n_plays)}")
rep("Data", "analysis set (hoop rep + get-off)", "106", f"{len(ids)}")
print(f"  plays used {len(df)}, plays per player median {int(n_plays.reindex(ids).median())}")
lap("features")

# %% [markdown]
# ## 1b. The screen that picked hoop duration
#
# Hoop duration was not fixed before looking: in October it was the strongest of 30 drill features (six DL position
# drills x five traits: active duration, speed 0.5 s and 1.0 s after the first movement, peak 0.3 s acceleration, peak
# speed; best attempt = the shortest) against position-adjusted raw mean get-off (players with 30+ plays). To correct
# for that choice, the largest |Spearman rho| of the 30 is compared with its distribution under 20,000 shuffles of the
# target (a max-statistic permutation test; first run in `analysis/perm_screen.py`, same seed).

# %%
SCREEN_DRILLS = {"PASS_RUSH_DRILL": "rush", "FRONT_START_WAVE_DRILL_AND_LATERAL_REACTION": "wave",
                 "FOUR_BAG_AGILITY_DRILL": "bag4", "RUN_AND_CLUB_DRILL": "club", "BODY_CONTROL_DRILL": "body",
                 "RUN_THE_HOOP_DRILL": "hoop"}


def drill_feats(x, y):
    sp = np.hypot(np.gradient(x), np.gradient(y)) * HZ
    mv = np.nonzero(sp > 0.5)[0]
    if len(mv) < 5:
        return None
    a, b = mv[0], mv[-1]
    s_ = sp[a:b + 1]
    return dict(dur=(b - a) / HZ, v05=s_[5] if len(s_) > 5 else np.nan, v10=s_[10] if len(s_) > 10 else np.nan,
                amax=np.nanmax((s_[3:] - s_[:-3]) / 0.3) if len(s_) > 3 else np.nan, vmax=s_.max())


_sr = []
for (pid, dn, eid, att), g in ct[ct.drill_name.isin(SCREEN_DRILLS)].groupby(["nfl_id", "drill_name", "event_id",
                                                                                "attempt"]):
    g = g.sort_values("time")
    f = drill_feats(g.x.values, g.y.values)
    if f:
        f.update(nfl_id=pid, drill=SCREEN_DRILLS[dn])
        _sr.append(f)
SCR = pd.DataFrame(_sr).sort_values("dur").groupby(["nfl_id", "drill"]).first().unstack()
SCR.columns = [f"{b}_{a}" for a, b in SCR.columns]
_t = pp.groupby("nfl_id").player_get_off.agg(["mean", "size"])
_t = _t[_t["size"] >= 30]
_t["adj"] = _t["mean"] - _t.groupby(pl.nfl_position.reindex(_t.index))["mean"].transform("mean")
_ids = _t.index.intersection(SCR.index).intersection(cr.index)
_y = _t.loc[_ids, "adj"].values
_D = SCR.loc[_ids]
SCR_COLS = [k for k in sorted(_D.columns) if _D[k].notna().sum() >= 25]
_rng = np.random.default_rng(20261203)
_Y = np.vstack([_y] + [_rng.permutation(_y) for _ in range(20000)])   # row 0 = observed
_R = np.zeros((len(_Y), len(SCR_COLS)))
for j, k in enumerate(SCR_COLS):
    m = _D[k].notna().values
    a = rankdata(_D[k].values[m])
    b = rankdata(_Y[:, m], axis=1)
    a, b = a - a.mean(), b - b.mean(1, keepdims=True)
    _R[:, j] = (b @ a) / np.sqrt((b ** 2).sum(1) * (a ** 2).sum())
_obs = np.abs(_R[0])
_mx = np.abs(_R[1:]).max(1)
SCREEN_P = (1 + (_mx >= _obs.max()).sum()) / (len(_mx) + 1)
print("Feature screen")
rep("Data", "screen: players / features", "112 / 30", f"{len(_ids)} / {len(SCR_COLS)}")
rep("Data", "screen: strongest feature is hoop duration", "yes", "yes" if SCR_COLS[_obs.argmax()] == "hoop_dur" else "no")
rep("Data", "screen: max-statistic permutation p", "0.008", f"{SCREEN_P:.3f}")
print(f"  observed max |rho| {_obs.max():.3f}; null 95th percentile {np.quantile(_mx, 0.95):.3f}")
del _Y, _R
lap("feature screen")

# %% [markdown]
# ## 2. The target and the drill
#
# Get-off is noisy from play to play. We shrink each player's mean with a mixed model,
# `get_off ~ position + (1 | player)`, and use the player's random intercept (BLUP) as the target.
# Figure 3 draws the same idea in closed form, `tau2 / (tau2 + sigma2 / n)`, for all 115 players with get-off.

# %%
def mixed(formula, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.mixedlm(formula, data, groups=data["nfl_id"]).fit(reml=True, method=["bfgs", "powell"])


m0 = mixed("player_get_off ~ C(pos)", df)
blup = pd.Series({k: v.iloc[0] for k, v in m0.random_effects.items()}).reindex(ids)
tau2, s2 = float(m0.cov_re.iloc[0, 0]), float(m0.scale)
shrink = tau2 / (tau2 + s2 / n_plays.reindex(ids))
print("Shrinkage")
rep("Data", "ICC of get-off (MixedLM)", "0.060", f"{tau2 / (tau2 + s2):.3f}")
rep("Data", "median shrink factor", "0.94", f"{np.median(shrink):.2f}")

# closed form over all DL with get-off (Figure 3)
g5 = pp.assign(adj=pp.player_get_off - pp.groupby("pos").player_get_off.transform("mean"))
g5 = g5.groupby("nfl_id").adj.agg(["mean", "var", "size"])
s2c = np.average(g5["var"].fillna(0), weights=g5["size"] - 1)
tau2c = max(g5["mean"].var() - np.mean(s2c / g5["size"]), 1e-6)
g5["k"] = tau2c / (tau2c + s2c / g5["size"])
g5["shr"] = g5["k"] * g5["mean"]
rep("Data", "Fig 3 players", "115", f"{len(g5)}")
rep("Data", "shrink factor, < 30 plays (Fig 3)", "0.63", f"{g5.k[g5['size'] < 30].median():.2f}")
print(f"  closed-form ICC {tau2c / (tau2c + s2c):.3f}, median factor {g5.k.median():.2f}")

fig, ax = plt.subplots(figsize=(FIG_W, 5.2))
ax.axvspan(g5["size"].min() * 0.9, 30, color=LIGHT, alpha=0.6, zorder=0)
ax.text(29, g5["mean"].min(),"fewer than 30 plays:\nstrong pull to the mean",
        ha="right", va="bottom", fontsize=9, color="#555555")
for _, r in g5.iterrows():
    ax.plot([r["size"], r["size"]], [r["mean"], r["shr"]], color="#bbbbbb", lw=0.8, zorder=1)
ax.scatter(g5["size"], g5["mean"], s=14, color="#bab0ac", label="raw mean per player", zorder=2)
ax.scatter(g5["size"], g5["shr"], s=16, color=BLUE, label="shrunken mean (the target used)", zorder=3)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xscale("log")
ax.set_xlabel("plays with a recorded get-off (log scale)")
ax.set_ylabel("get-off vs position peers (s)\nlower = quicker")
ax.legend(frameon=False, fontsize=9, loc="upper right")
headline(fig, 3, "Shrinkage bites hardest below 30 plays, so low-play rookies cannot drive the result",
         f"All {len(g5)} DL / edge rookies with a recorded get-off. Grey: raw mean get-off minus the position mean; "
         f"blue: the same after mixed-model shrinkage. Median shrink factor "
         f"{g5.k.median():.2f} overall, {g5.k[g5['size'] < 30].median():.2f} below 30 plays (shaded).")
save(fig, "fig3_getoff_shrink.png")

# %% [markdown]
# **Figure 2: what the drill measures.** The three fastest and three slowest of the DL rookies with a hoop rep.

# %%
best = {p: v for p, v in hoop_tracks.items() if pl.nfl_position.get(p) in DL_POS}
order = sorted(best, key=lambda p: best[p][0])
fast, slow = order[:3], order[-3:]
print("Figure 2")
rep("Data", "Fig 2 DL with a hoop rep", "109", f"{len(best)}")
rep("Data", "Fig 2 three fastest (s)", "6.3–6.6", f"{best[fast[0]][0]:.1f}–{best[fast[-1]][0]:.1f}")
rep("Data", "Fig 2 three slowest (s)", "8.4–9.2", f"{best[slow[0]][0]:.1f}–{best[slow[-1]][0]:.1f}")
edge_set = {"DE", "OLB"}
rep("Data", "Fig 2 fastest all edge / slowest all DT", "yes",
    "yes" if all(pl.nfl_position[p] in edge_set for p in fast) and all(pl.nfl_position[p] == "DT" for p in slow) else "no")


def active_speed(p):
    _, x, y = best[p]
    sp = np.hypot(np.gradient(x), np.gradient(y)) * HZ
    mv = np.nonzero(sp > 0.5)[0]
    return sp[mv[0]:mv[-1] + 1]


def window_speed(p, t0=4.0, t1=5.5):
    """Mean speed over the same elapsed time, 4.0-5.5 s from the first movement (the fast group's second loop)."""
    return active_speed(p)[int(t0 * HZ):int(t1 * HZ) + 1].mean()


def own_loop_peak(p):
    """Peak speed in the runner's own second loop: second half of the circuit, leaving out the last 1 s run-out."""
    s = active_speed(p)
    return s[len(s) // 2:len(s) - 10].max()


rep("Data", "Fig 2 speed 4.0-5.5 s, fast / slow (yd/s)", "3.6–3.9 / 2.4–2.9",
    f"{min(map(window_speed, fast)):.1f}–{max(map(window_speed, fast)):.1f} / "
    f"{min(map(window_speed, slow)):.1f}–{max(map(window_speed, slow)):.1f}")
print("  figure reading: mean speed 4.0-5.5 s, fast " + ", ".join(f"{window_speed(p):.1f}" for p in fast)
      + " / slow " + ", ".join(f"{window_speed(p):.1f}" for p in slow) + " yd/s;  peak in own second loop, fast "
      + ", ".join(f"{own_loop_peak(p):.1f}" for p in fast) + " / slow " + ", ".join(f"{own_loop_peak(p):.1f}" for p in slow))

fig, ax = plt.subplots(1, 2, figsize=(FIG_W, 4.6), gridspec_kw={"width_ratios": [1, 1.3]})
ax[1].axvspan(4.0, 5.5, color=LIGHT, alpha=0.7, zorder=0)
ax[1].text(4.75, 0.2, "same moment:\n4.0–5.5 s", ha="center", va="bottom", fontsize=8.5, color="#555555")
for p, col in [(p, BLUE) for p in fast] + [(p, RED) for p in slow]:
    dur, x, y = best[p]
    sp = np.hypot(np.gradient(x), np.gradient(y)) * HZ
    mv = np.nonzero(sp > 0.5)[0]
    a, b = mv[0], mv[-1]
    ax[0].plot(x[a:b + 1] - x[a], y[a:b + 1] - y[a], color=col, lw=1.4, alpha=0.85)
    ax[1].plot(np.arange(b - a + 1) / HZ, sp[a:b + 1], color=col, lw=1.4, alpha=0.85,
               label=f"{pl.display_name.get(p, p)} ({pl.nfl_position.get(p, '')}) {dur:.1f} s")
ax[0].set_aspect("equal")
ax[0].set_xlabel("yards from the start")
ax[0].set_ylabel("yards from the start")
ax[0].set_title("tracked path of the best rep", fontsize=10, loc="left")
ax[1].set_xlabel("seconds from the first movement")
ax[1].set_ylabel("speed (yd/s)")
ax[1].set_title("speed along the circuit", fontsize=10, loc="left")
ax[1].legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
ax[1].set_ylim(0, 9.5)
headline(fig, 2, "The hoop rewards keeping speed through the bend",
         f"Run the hoop: the three fastest (blue, {best[fast[0]][0]:.1f}–{best[fast[-1]][0]:.1f} s, all edge rushers) "
         f"and the three slowest (red, {best[slow[0]][0]:.1f}–{best[slow[-1]][0]:.1f} s, all interior tackles) of the "
         f"{len(best)} DL rookies with a tracked rep. At the same moment (shaded) the fast group moves at "
         f"{min(map(window_speed, fast)):.1f}–{max(map(window_speed, fast)):.1f} yd/s, the slow group at "
         f"{min(map(window_speed, slow)):.1f}–{max(map(window_speed, slow)):.1f}. Fast and slow also differ by position, so this shows "
         f"what the drill measures, not the effect size; every estimate in the write-up adjusts for position.")
save(fig, "fig2_hoop_paths.png")
lap("target and drill")

# %% [markdown]
# ## 3. Result 1: the drill predicts game get-off
#
# Out-of-sample R² from ridge regression, 20 repeats of 5-fold cross-validation over players (predictions averaged
# over repeats). The uplift is the R² of base + hoop minus that of the base, with a player bootstrap interval on the
# paired squared errors (2,000 resamples).
#
# Two targets: the raw mean get-off (position-adjusted, players with at least 30 plays: n=103) and the shrunken
# target of section 2 (n=106).

# %%
def cv_pred(X, y, reps=20):
    P = np.zeros((reps, len(y)))
    for r in range(reps):
        for tr, te in KFold(5, shuffle=True, random_state=r).split(X):
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              RidgeCV(alphas=np.logspace(-1, 3, 20)))
            m.fit(X.iloc[tr], y.iloc[tr])
            P[r, te] = m.predict(X.iloc[te])
    return P.mean(0)


def cv_test(y, B, C):
    sst = ((y - y.mean()) ** 2).sum()
    p0, p1, pc = cv_pred(B, y), cv_pred(B.join(C), y), cv_pred(C, y)
    e0, e1 = (y - p0) ** 2, (y - p1) ** 2
    rng = np.random.default_rng(0)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        bs.append((e0.values[i] - e1.values[i]).sum() / ((y.values[i] - y.values[i].mean()) ** 2).sum())
    return dict(base=1 - e0.sum() / sst, both=1 - e1.sum() / sst, alone=1 - ((y - pc) ** 2).sum() / sst,
                up=(e0.sum() - e1.sum()) / sst, ci90=np.percentile(bs, [5, 95]), ci95=np.percentile(bs, [2.5, 97.5]))


# raw target, >= 30 plays
t30 = pp.groupby("nfl_id").player_get_off.agg(["mean", "size"])
t30 = t30[t30["size"] >= 30]
t30["adj"] = t30["mean"] - t30.groupby(pl.nfl_position.reindex(t30.index))["mean"].transform("mean")
ids30 = t30.index.intersection(hoop.index).intersection(base.index)
y_raw = t30.loc[ids30, "adj"]
raw = cv_test(y_raw, base.reindex(ids30), hoop.reindex(ids30).to_frame())
shr = cv_test(blup, base.reindex(ids), x_hoop.to_frame())
print("Result 1")
yr30 = pl.draft_year.reindex(ids30)
for v, w in ((2023, "+0.10 (n=30)"), (2024, "+0.49 (34)"), (2025, "+0.33 (39)")):
    k = yr30 == v
    nn = f"(n={int(k.sum())})" if v == 2023 else f"({int(k.sum())})"
    rep("R1", f"rho hoop vs raw get-off, {v}", w, f"{spearmanr(hoop[ids30][k], y_raw[k])[0]:+.2f} {nn}")
rep("R1", "CV R2 base (stopwatch + draft slot)", "−0.006", f"{raw['base']:+.3f}".replace("-", "−"))
rep("R1", "CV R2 hoop alone, raw target", "+0.082", f"{raw['alone']:+.3f}")
rep("R1", "CV R2 hoop alone, shrunken target", "+0.096", f"{shr['alone']:+.3f}")
rep("R1", "R2 uplift over base (shrunken)", "+0.036", f"{shr['up']:+.3f}")
rep("R1", "CV R2 base, shrunken target (Fig 1)", "+0.015", f"{shr['base']:+.3f}")
rep("R1", "uplift 90% interval (Fig 1 panel)", "[+0.007, +0.062]", f"[{shr['ci90'][0]:+.3f}, {shr['ci90'][1]:+.3f}]")
rep("R1", "uplift 95% interval (Fig 1 panel)", "[+0.001, +0.066]", f"[{shr['ci95'][0]:+.3f}, {shr['ci95'][1]:+.3f}]")
print(f"  same uplift, 2.5-97.5 pct interval: [{shr['ci95'][0]:+.3f}, {shr['ci95'][1]:+.3f}];  raw target: base+hoop "
      f"{raw['both']:+.3f}, uplift {raw['up']:+.3f} [{raw['ci90'][0]:+.3f}, {raw['ci90'][1]:+.3f}];  shrunken base "
      f"{shr['base']:+.3f}")

# Figure 1 is drawn at the end of section 4, where the pooled interval of the rank correlation is computed.

# %% [markdown]
# **Play level.** A mixed model on every play, with the hoop (standardized) as a player-level fixed effect beside the
# position and the nine base covariates (standardized, median-imputed), and a player random intercept.

# %%
CTX = "pass_play + shotgun + C(down) + ytg + edge"
P = base.reindex(ids)[BASE9].copy()
P = (P.fillna(P.median()) - P.fillna(P.median()).mean()) / P.fillna(P.median()).std()
P.columns = ["b_" + c for c in P.columns]
P["z_hoop"] = (x_hoop - x_hoop.mean()) / x_hoop.std()
dfb = df.join(P, on="nfl_id")
BTERMS = " + ".join("b_" + c for c in BASE9)
m_base = mixed(f"player_get_off ~ C(pos) + {BTERMS} + z_hoop", dfb)
ci = m_base.conf_int().loc["z_hoop"]
CI_BASE, P_BASE = ci.copy(), m_base.pvalues["z_hoop"]
rep("R1", "hoop sd (s)", "0.446", f"{x_hoop.std():.3f}")
rep("R1", "play-level beta per sd, base-adjusted (s)", "+0.021", f"{m_base.fe_params['z_hoop']:+.3f}")
rep("R1", "its 95% CI", "[+0.005, +0.037]", f"[{ci[0]:+.3f}, {ci[1]:+.3f}]")
rep("R1", "its p", "0.01", f"{m_base.pvalues['z_hoop']:.2f}")
lap("Result 1")

# %% [markdown]
# **Forward check of Result 1** (added 2026-12-04, rule fixed before the run in `analysis/judge_gaps.py`): fit on the
# 2023-24 classes only, score the 2025 class. The target is shrunken get-off with the position effects and variance
# components estimated on 2023-24 plays only. Pass rule: Spearman of the hoop-only prediction with the 2025 target
# at least 0.20, with a 90% player-bootstrap interval above zero.

# %%
def ridge_fit(Xtr, ytr, Xte):
    m_ = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20)))
    return m_.fit(Xtr, ytr).predict(Xte)


_go = pp.assign(year=pl.draft_year.reindex(pp.nfl_id).values)
_tr = _go[_go.year < 2025]
m_tr = mixed("player_get_off ~ C(pos)", _tr)
_t2, _s2 = float(m_tr.cov_re.iloc[0, 0]), float(m_tr.scale)
_pe = {p_: m_tr.fe_params["Intercept"] + m_tr.fe_params.get(f"C(pos)[T.{p_}]", 0.0) for p_ in DL_POS}
_ag = _go.assign(res=_go.player_get_off - _go.pos.map(_pe)).groupby("nfl_id").res.agg(["mean", "size"])
y_fw = (_t2 / (_t2 + _s2 / _ag["size"]) * _ag["mean"]).reindex(ids)
tr_fw, te_fw = ids[(yr < 2025).values], ids[(yr == 2025).values]
Xh_fw, Xb_fw = x_hoop.to_frame(), base.reindex(ids)[BASE9]
p_h = ridge_fit(Xh_fw.loc[tr_fw], y_fw[tr_fw], Xh_fw.loc[te_fw])
p_b = ridge_fit(Xb_fw.loc[tr_fw], y_fw[tr_fw], Xb_fw.loc[te_fw])
p_bh = ridge_fit(Xb_fw.loc[tr_fw].join(Xh_fw.loc[tr_fw]), y_fw[tr_fw], Xb_fw.loc[te_fw].join(Xh_fw.loc[te_fw]))
y25 = y_fw[te_fw].values
_rng = np.random.default_rng(1204)
_bi = [_rng.integers(0, len(y25), len(y25)) for _ in range(4000)]
r_fw = spearmanr(p_h, y25)[0]
ci_fw = np.nanpercentile([spearmanr(p_h[i], y25[i])[0] for i in _bi], [5, 95])
e0_, e1_ = (y25 - p_b) ** 2, (y25 - p_bh) ** 2
g_fw = (e0_.sum() - e1_.sum()) / ((y25 - y25.mean()) ** 2).sum()
ci_g = np.percentile([(e0_[i] - e1_[i]).sum() / ((y25[i] - y25[i].mean()) ** 2).sum() for i in _bi], [5, 95])
print("Result 1: forward check")
rep("R1", "forward: 2023-24 players / 2025 players", "65 / 41", f"{len(tr_fw)} / {len(te_fw)}")
rep("R1", "forward: rho hoop-only prediction, 2025", "+0.38", f"{r_fw:+.2f}")
rep("R1", "forward: its 90% interval", "[+0.13, +0.59]", f"[{ci_fw[0]:+.2f}, {ci_fw[1]:+.2f}]")
rep("R1", "forward: pass rule met", "yes", "yes" if r_fw >= 0.2 and ci_fw[0] > 0 else "no")
rep("R1", "forward: R2 gain of hoop over base on 2025", "+0.069", f"{g_fw:+.3f}")
rep("R1", "forward: its 90% interval", "[+0.016, +0.139]", f"[{ci_g[0]:+.3f}, {ci_g[1]:+.3f}]")
print(f"  2025 R2: base {1 - e0_.sum() / ((y25 - y25.mean()) ** 2).sum():+.3f}, base + hoop "
      f"{1 - e1_.sum() / ((y25 - y25.mean()) ** 2).sum():+.3f}")
lap("Result 1 forward")

# %% [markdown]
# ## 4. Result 2: it is not just usage
#
# First, how the hoop relates to deployment (each player's share of plays, position-adjusted). Then the same play-level
# model with the situation of each play added, and a player cluster bootstrap of that coefficient (200 resamples of
# whole players). Last, the rank correlation inside each situation (Figures 4 and 5).

# %%
dep = df.assign(third=(df.down >= 3).astype(float)).groupby("nfl_id")[["pass_play", "shotgun", "third", "edge"]].mean()
dep = dep.reindex(ids) - dep.reindex(ids).groupby(pos).transform("mean")
print("Result 2")
for c, w in (("edge", "−0.37"), ("third", "−0.32"), ("shotgun", "−0.25")):
    rep("R2", f"rho hoop vs {c} share", w, f"{spearmanr(x_hoop, dep[c])[0]:+.2f}".replace("-", "−"))

F_CTX = f"player_get_off ~ C(pos) + {BTERMS} + {CTX} + z_hoop"
m_ctx = mixed(F_CTX, dfb)
ci = m_ctx.conf_int().loc["z_hoop"]
CI_CTX = ci.copy()
rep("R2", "beta with situation controls (s)", "+0.013", f"{m_ctx.fe_params['z_hoop']:+.3f}")
rep("R2", "its 95% CI", "[−0.002, +0.027]", f"[{ci[0]:+.3f}, {ci[1]:+.3f}]".replace("-", "−"))
rep("R2", "its p", "0.09", f"{m_ctx.pvalues['z_hoop']:.2f}")

GROUPS_B = {i: g for i, g in dfb.groupby("nfl_id")}


def boot_ctx(pick):
    bd = pd.concat([GROUPS_B[i].assign(nfl_id=k) for k, i in enumerate(pick)], ignore_index=True)
    try:
        return mixed(F_CTX, bd).fe_params["z_hoop"]
    except Exception:  # noqa: BLE001
        return np.nan


rng = np.random.default_rng(0)
picks = [rng.choice(np.array(ids), len(ids)) for _ in range(200)]
bs = np.array([b for b in pmap(boot_ctx, picks) if b == b])
rep("R2", "cluster bootstrap share > 0", "96%", f"{100 * np.mean(bs > 0):.0f}%")
BOOT_POS_CTX = 100 * np.mean(bs > 0)
print(f"  ({len(bs)} bootstrap fits, 95% [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}])")
lap("situation model + bootstrap")

# %%
def rho_ci(x, y, B=4000, seed=0):
    x, y = np.asarray(x), np.asarray(y)
    rng_ = np.random.default_rng(seed)
    bs_ = [spearmanr(x[i], y[i])[0] for i in (rng_.integers(0, len(x), len(x)) for _ in range(B))]
    lo, hi = np.nanpercentile(bs_, [2.5, 97.5])
    return spearmanr(x, y)[0], lo, hi, len(x)


SITS = [("Pass plays", lambda d: d.pass_play == 1, "+0.34"), ("Run plays", lambda d: d.pass_play == 0, "+0.25"),
        ("Pass from shotgun", lambda d: (d.pass_play == 1) & (d.shotgun == 1), "+0.27"),
        ("1st & 2nd down", lambda d: d.down <= 2, "+0.32"), ("3rd & 4th down", lambda d: d.down >= 3, "+0.36")]
forest = [("All plays (pooled)", "pooled") + rho_ci(x_hoop, blup)]
scat = {}
for lab, f, _ in SITS:
    t = df[f(df)].groupby("nfl_id").player_get_off.agg(["mean", "size"])
    t = t[t["size"] >= 10]
    i = t.index.intersection(ids)
    a = t.loc[i, "mean"] - t.loc[i, "mean"].groupby(pos.reindex(i)).transform("mean")
    forest.append((lab, "situation") + rho_ci(x_hoop[i], a))
    scat[lab] = (x_hoop[i], a)
for v in (2023, 2024, 2025):
    k = yr == v
    forest.append((f"{v} draft class", "year") + rho_ci(x_hoop[k], blup[k]))
FR = pd.DataFrame(forest, columns=["label", "group", "rho", "lo", "hi", "n"]).set_index("label")
print(FR.round(3).to_string())
r = FR.loc["All plays (pooled)"]
rep("R2", "within: pooled rho", "+0.37", f"{r.rho:+.2f}")
rep("R2", "within: pooled 95% CI", "[+0.20, +0.51]", f"[{r.lo:+.2f}, {r.hi:+.2f}]")
for lab, _, w in SITS:
    rep("R2", f"within: {lab}", w, f"{FR.loc[lab, 'rho']:+.2f}")
rep("R1", "rho hoop vs shrunken get-off, 2023 / 2024 / 2025", "+0.07 / +0.52 / +0.37",
    " / ".join(f"{FR.loc[f'{v} draft class', 'rho']:+.2f}" for v in (2023, 2024, 2025)))
rep("R2", "all five situation CIs above 0", "yes", "yes" if (FR[FR.group == "situation"].lo > 0).all() else "no")

fig, ax = plt.subplots(figsize=(FIG_W, 6.2))
rows = list(FR.itertuples())
ys = np.arange(len(rows))[::-1].astype(float)
ys[[i for i, rr in enumerate(rows) if rr.group == "pooled"]] += 0.4
ys[[i for i, rr in enumerate(rows) if rr.group == "year"]] -= 0.4
for yy, rr in zip(ys, rows):
    col = {"pooled": INK, "situation": BLUE, "year": GREY}[rr.group]
    ax.plot([rr.lo, rr.hi], [yy, yy], color=col, lw=2.2)
    ax.scatter([rr.rho], [yy], color=col, s=90 if rr.group == "pooled" else 55, zorder=3,
               marker="D" if rr.group == "pooled" else "o")
    ax.text(0.86, yy, f"{rr.rho:+.2f} [{rr.lo:+.2f}, {rr.hi:+.2f}]   n {rr.n}", va="center", fontsize=9.5,
            family="DejaVu Sans Mono")
ax.axvline(FR.loc["All plays (pooled)", "rho"], color=INK, lw=0.8, ls=":")
ax.set_yticks(ys)
ax.set_yticklabels([rr.Index for rr in rows])
for t_, rr in zip(ax.get_yticklabels(), rows):
    t_.set_color({"pooled": INK, "situation": BLUE, "year": "#555555"}[rr.group])
    if rr.group == "pooled":
        t_.set_weight("bold")
ax.text(0.86, ys[0] + 0.75, "ρ [95% CI]" + " " * 13 + "n", fontsize=9, color="#555555", family="DejaVu Sans Mono")
ax.axvline(0, color=GREY, lw=1)
ax.set_xlim(-0.35, 1.5)
ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8])
ax.set_xlabel("Spearman ρ between hoop time and get-off (positive = faster hoop, quicker get-off)")
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_bounds(-0.35, 0.8)
ax.tick_params(axis="y", length=0)
headline(fig, 4, "Faster through the hoop, quicker off the ball, inside every situation",
         f"{len(ids)} DL / edge rookies, 2023–25 drafts. Blue rows compare players on the same kind of play only "
         "(get-off averaged within the situation, players with 10+ such plays, position-adjusted); grey rows split by "
         "draft class. Bars: player bootstrap 95% intervals; dotted line: pooled ρ. Play-level mixed model, get-off per "
         f"SD of hoop time: {m_base.fe_params['z_hoop']:+.3f} s [{CI_BASE[0]:+.3f}, {CI_BASE[1]:+.3f}], p "
         f"{P_BASE:.2f}, with position and the stopwatch base; {m_ctx.fe_params['z_hoop']:+.3f} s "
         f"[{CI_CTX[0]:+.3f}, {CI_CTX[1]:+.3f}], p {m_ctx.pvalues['z_hoop']:.2f}, with each play's situation added "
         f"({BOOT_POS_CTX:.0f}% of whole-player resamples positive).".replace("-0", "−0"))
save(fig, "fig4_within_forest.png")

# %% [markdown]
# **Figure 1, redrawn 2026-12-12 so the claim reads at a glance.** The 106-point cloud is wide (ρ +0.37), so the left
# panel now adds the mean get-off of each fifth of hoop time with a player-bootstrap 95% interval (players resampled
# within each fifth, 4,000 resamples). Pass rule, fixed before the run: the slowest fifth minus the fastest fifth is
# above zero and its 95% interval excludes zero. Beside it (reported, no rule): the same contrast with fifths taken
# within position, since hoop time differs by position (edge rushers are faster). The subtitle is cut to two lines;
# the play-level interval moves to Figure 4 (the usage figure) and the new-class numbers move into the right panel.

# %%
def fifths(groups, y, B=4000, seed=1212):
    """Mean of y per fifth, bootstrap 95% CI per fifth, and slowest-minus-fastest contrast with its 95% CI."""
    g = pd.Series(groups, index=y.index)
    rng_ = np.random.default_rng(seed)
    mean = y.groupby(g).mean()
    bs = np.empty((B, 5))
    vals = [y[g == k].values for k in range(5)]
    for b_ in range(B):
        bs[b_] = [rng_.choice(v, len(v)).mean() for v in vals]
    ci_k = np.percentile(bs, [2.5, 97.5], axis=0)
    d_bs = bs[:, 4] - bs[:, 0]
    return mean, ci_k, mean[4] - mean[0], np.percentile(d_bs, [2.5, 97.5]), [len(v) for v in vals]


q_raw = pd.qcut(x_hoop.rank(method="first"), 5, labels=False).values
F_mean, F_ci, F_d, F_dci, F_n = fifths(q_raw, blup)
F_x = x_hoop.groupby(q_raw).mean().values
q_pos = pd.qcut(x_hoop.groupby(pos).rank(pct=True, method="first").rank(method="first"), 5, labels=False).values
_, _, FP_d, FP_dci, _ = fifths(q_pos, blup)
print("Figure 1: fifths of hoop time")
print("  fifth sizes", F_n, " hoop means", np.round(F_x, 2), " get-off means", np.round(F_mean.values, 3))
rep("Fig1", "slowest minus fastest fifth of hoop time, get-off (s)", "+0.06", f"{F_d:+.2f}")
rep("Fig1", "its 95% interval", "[+0.02, +0.09]", f"[{F_dci[0]:+.2f}, {F_dci[1]:+.2f}]")
rep("Fig1", "pass rule met (interval above zero)", "yes", "yes" if F_dci[0] > 0 else "no")
rep("Fig1", "same, fifths within position (s)", "+0.07", f"{FP_d:+.2f}")
rep("Fig1", "its 95% interval", "[+0.04, +0.10]", f"[{FP_dci[0]:+.2f}, {FP_dci[1]:+.2f}]")

# Figure 1: the claim in one picture (shrunken target, n=106, the same set as the R² on its right)
fig, ax = plt.subplots(1, 2, figsize=(FIG_W, 5.6), gridspec_kw={"width_ratios": [3, 2]})
for v in (2023, 2024, 2025):
    k = yr == v
    ax[0].scatter(x_hoop[k], blup[k], s=18, color=YEAR_COL[v], alpha=0.45, edgecolor="none",
                  label=f"{v} class: ρ {spearmanr(x_hoop[k], blup[k])[0]:+.2f} (n={int(k.sum())})")
ax[0].plot(F_x, F_mean.values, color=INK, lw=1.6, zorder=4)
ax[0].errorbar(F_x, F_mean.values, yerr=[F_mean.values - F_ci[0], F_ci[1] - F_mean.values], fmt="D", ms=7,
               color=INK, mfc=INK, mec="white", ecolor=INK, elinewidth=1.6, capsize=3, zorder=5,
               label="mean of each fifth of hoop time, 95% CI")
ax[0].axhline(0, color=GREY, lw=0.7, ls=":", zorder=0)
ax[0].set_xlabel("run-the-hoop time at the Combine (s)   ← faster")
ax[0].set_ylabel("game get-off vs position peers (s)\n← quicker off the ball")
lo_, hi_ = blup.min(), blup.max()
ax[0].set_ylim(lo_ - 0.01, hi_ + 0.40 * (hi_ - lo_))
ax[0].legend(frameon=False, fontsize=8.3, loc="upper left", handletextpad=0.3)
ax[0].annotate(f"fastest fifth gets off {F_d:.2f} s\nquicker than the slowest fifth,\n"
               f"95% [{F_dci[0]:.2f}, {F_dci[1]:.2f}]; fifths within\nposition: {FP_d:.2f} s".replace("-0", "−0"),
               xy=(F_x[0], F_mean.values[0]), xytext=(F_x[0] + 1.05, lo_ + 0.005), fontsize=8.8, color=INK,
               ha="left", va="bottom", arrowprops=dict(arrowstyle="->", color=INK, lw=0.9))
r1 = [("stopwatch drills\n+ draft slot", shr["base"], GREY), ("hoop time\nalone", shr["alone"], BLUE),
      ("stopwatch + draft\nslot + hoop time", shr["both"], "#1b4f91")]
yb = np.arange(len(r1))[::-1]
ax[1].barh(yb, [v for _, v, _ in r1], color=[c for _, _, c in r1], height=0.6)
for yy, (_, v, _) in zip(yb, r1):
    ax[1].text(v + 0.003 if v >= 0 else 0.003, yy, f"{v:+.3f}", va="center", fontsize=9.5)
ax[1].set_yticks(yb, [t for t, _, _ in r1])
ax[1].axvline(0, color=INK, lw=0.8)
ax[1].set_xlim(min(0, shr["base"]) - 0.01, max(v for _, v, _ in r1) + 0.04)
ax[1].set_xticks([0, 0.05, 0.10])
ax[1].set_xlabel("out-of-sample R² for game get-off")
ax[1].annotate("", xy=(shr["both"], yb[2] - 0.45), xytext=(shr["base"], yb[2] - 0.45),
               arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
FIG1_RIGHT = (f"hoop adds {shr['up']:+.3f}\n90% [{shr['ci90'][0]:+.3f}, {shr['ci90'][1]:+.3f}]\n"
              f"95% [{shr['ci95'][0]:+.3f}, {shr['ci95'][1]:+.3f}]")
FIG1_NEW = (f"Unseen 2025 class (fit on {len(tr_fw)}, scored on {len(te_fw)}):\nranks it at ρ {r_fw:+.2f}, "
            f"90% [{ci_fw[0]:+.2f}, {ci_fw[1]:+.2f}]\nadds {g_fw:+.3f} R², 90% [{ci_g[0]:+.3f}, {ci_g[1]:+.3f}]")
ax[1].text(0.004, yb[2] - 0.55, FIG1_RIGHT, ha="left", va="top", fontsize=8.8)
ax[1].text(0.0, yb[2] - 1.65, FIG1_NEW, ha="left", va="top", fontsize=8.8, color="#1b4f91",
           bbox=dict(boxstyle="round,pad=0.35", fc="#eef4fb", ec="none"))
ax[1].set_ylim(yb[2] - 2.75, yb[0] + 0.5)
ax[1].tick_params(axis="y", length=0)
r_ = FR.loc["All plays (pooled)"]
FIG1_SUB = (f"{len(ids)} DL / edge rookies, 2023–25 drafts. Left: Combine hoop time against shrunken game get-off, "
            f"ρ {r_.rho:+.2f} [{r_.lo:+.2f}, {r_.hi:+.2f}]. Right: ridge, 20 × 5-fold cross-validation over players. "
            "Intervals: player bootstrap.").replace("-0", "−0")
headline(fig, 1, "Rookies who run the hoop faster get off the ball faster, and the stopwatch drills miss it",
         FIG1_SUB)
CAPTIONS[-1] += ("In figure: " + FIG1_RIGHT + " " + FIG1_NEW + " slowest fifth vs fastest fifth "
                 f"{F_d:+.2f} [{F_dci[0]:+.2f}, {F_dci[1]:+.2f}], within position {FP_d:+.2f}\n").replace("\n", " ")
save(fig, "fig1_hoop_getoff.png")
print(f"  Figure 1 reading: shrunken base {shr['base']:+.3f}, hoop alone {shr['alone']:+.3f}, base + hoop "
      f"{shr['both']:+.3f}")
lap("Result 2")

# %% [markdown]
# ## 4b. Result 3: quicker get-off wins snaps, and the hoop predicts pressure
#
# Added 2026-12-04 (questions fixed before the run in `analysis/judge_gaps.py`). Every DL pass-rush snap with a recorded
# get-off, players with 20+ such snaps. Pressure as in section 7 (time to pressure, hurry or sack).
#
# * Does get-off matter? Logistic GEE clustered by player: pressure ~ position + situation + the snap's get-off minus
#   the player's own mean (z, within) + the player's mean (z, between). Pass rule: the within coefficient's 95% interval
#   below zero.
# * Does the hoop predict pressure directly? The same GEE with position + the nine base covariates + z(faster hoop),
#   for the rookies with a hoop rep; a player cluster bootstrap and the three classes separately.

# %%
rr = pp_all.copy()
rr["pos"] = pl.nfl_position.reindex(rr.nfl_id).values
rr = rr[rr.pos.isin(DL_POS) & rr.blitzing.astype(str).str.upper().isin(["TRUE", "1", "1.0"])].dropna(
    subset=["player_get_off"]).copy()
rr["pr"] = (rr.time_to_pressure.notna() | rr.time_to_qb_hurry.notna() | (rr.sack.fillna(0) > 0)).astype(float)
rr["shotgun"] = (rr.offense_formation == "SHOTGUN").astype(float)
rr["ytg"] = rr.yards_to_go.clip(upper=20).astype(float)
rr["edge"] = (rr.lined_up_position == "EDGE").astype(float)
rr["down"] = rr.down.fillna(1).astype(int)
rr["year"] = pl.draft_year.reindex(rr.nfl_id).values
rr = rr[rr.player_get_off.between(rr.player_get_off.quantile(0.001), rr.player_get_off.quantile(0.999))]
rr = rr[rr.nfl_id.isin(rr.groupby("nfl_id").size().loc[lambda c: c >= 20].index)].copy()
_pm = rr.groupby("nfl_id").player_get_off.transform("mean")
SD_W, SD_B = (rr.player_get_off - _pm).std(), rr.groupby("nfl_id").player_get_off.mean().std()
rr["dev"] = rr.player_get_off - _pm
rr["z_w"], rr["z_b"] = rr.dev / SD_W, (_pm - _pm.mean()) / SD_B


def gee_b(formula, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.gee(formula, "nfl_id", data, family=sm.families.Binomial(),
                       cov_struct=sm.cov_struct.Exchangeable()).fit()


CTX_P = "C(pos) + shotgun + C(down) + ytg + edge"
m_w = gee_b(f"pr ~ {CTX_P} + z_w + z_b", rr)
ci_w, ci_b = m_w.conf_int().loc["z_w"], m_w.conf_int().loc["z_b"]
base_rate = rr.pr.mean()


def rate_shift(dlogit):
    lo_ = np.log(base_rate / (1 - base_rate))
    return 1 / (1 + np.exp(-(lo_ + dlogit)))


print("Result 3: get-off and pressure")
rep("R3g", "DL pass-rush snaps with get-off / players", "32,821 / 113", f"{len(rr):,} / {rr.nfl_id.nunique()}")
rep("R3g", "pressure rate", "0.105", f"{base_rate:.3f}")
rep("R3g", "within-player OR per SD quicker", "1.30", f"{np.exp(-m_w.params['z_w']):.2f}")
rep("R3g", "its 95% CI", "[1.24, 1.35]", f"[{np.exp(-ci_w[1]):.2f}, {np.exp(-ci_w[0]):.2f}]")
rep("R3g", "within-player SD (s)", "0.25", f"{SD_W:.2f}")
rep("R3g", "pass rule met (interval below 1)", "yes", "yes" if ci_w[1] < 0 else "no")
rep("R3g", "0.1 s quicker on a snap: pressure", "0.105 → 0.115",
    f"{base_rate:.3f} → {rate_shift(-m_w.params['z_w'] * 0.1 / SD_W):.3f}")
rep("R3g", "between-player OR per SD quicker", "1.26", f"{np.exp(-m_w.params['z_b']):.2f}")
rep("R3g", "its 95% CI", "[1.14, 1.40]", f"[{np.exp(-ci_b[1]):.2f}, {np.exp(-ci_b[0]):.2f}]")
rep("R3g", "between-player SD (s)", "0.11", f"{SD_B:.2f}")

ids_hp = pd.Index(rr.nfl_id.unique()).intersection(hoop.index).intersection(base.index)
Zh = base.reindex(ids_hp)[BASE9]
Zh = (Zh.fillna(Zh.median()) - Zh.fillna(Zh.median()).mean()) / Zh.fillna(Zh.median()).std()
Zh.columns = ["b_" + c for c in BASE9]
Zh["z_fast"] = -(hoop[ids_hp] - hoop[ids_hp].mean()) / hoop[ids_hp].std()
dhp = rr[rr.nfl_id.isin(ids_hp)].join(Zh, on="nfl_id")
F_HP = f"pr ~ C(pos) + {BTERMS} + z_fast"
m_hp = gee_b(F_HP, dhp)
ci_hp = m_hp.conf_int().loc["z_fast"]
m_hpc = gee_b(f"pr ~ {CTX_P} + {BTERMS} + z_fast", dhp)
m_hpg = gee_b(f"pr ~ C(pos) + {BTERMS} + z_fast + z_b + z_w", dhp)
rep("R3g", "hoop -> pressure: players / snaps", "104 / 30,310", f"{dhp.nfl_id.nunique()} / {len(dhp):,}")
rep("R3g", "hoop -> pressure OR per SD faster (pos + base9)", "1.13", f"{np.exp(m_hp.params['z_fast']):.2f}")
rep("R3g", "its 95% CI", "[1.05, 1.21]", f"[{np.exp(ci_hp[0]):.2f}, {np.exp(ci_hp[1]):.2f}]")
rep("R3g", "its p", "0.0008", f"{m_hp.pvalues['z_fast']:.4f}")
rep("R3g", "with situation controls, OR", "1.11", f"{np.exp(m_hpc.params['z_fast']):.2f}")
rep("R3g", "with the player's get-off added, OR", "1.11", f"{np.exp(m_hpg.params['z_fast']):.2f}")
GROUPS_HP = {i: g for i, g in dhp.groupby("nfl_id")}


def boot_hp(pick):
    bd = pd.concat([GROUPS_HP[i].assign(nfl_id=k) for k, i in enumerate(pick)], ignore_index=True)
    try:
        return gee_b(F_HP, bd).params["z_fast"]
    except Exception:  # noqa: BLE001
        return np.nan


_rng = np.random.default_rng(1205)
_arr = np.array(list(GROUPS_HP))
bs_hp = np.array([b for b in pmap(boot_hp, [_rng.choice(_arr, len(_arr)) for _ in range(300)]) if b == b])
rep("R3g", "hoop -> pressure, player bootstrap share > 0", "98%", f"{100 * np.mean(bs_hp > 0):.0f}%")
yr_or = {}
for v in (2023, 2024, 2025):
    m_y = gee_b("pr ~ C(pos) + z_fast", dhp[dhp.year == v])
    yr_or[v] = np.exp(m_y.params["z_fast"])
rep("R3g", "OR by class 2023 / 2024 / 2025 (position only)", "1.31 / 1.17 / 1.08",
    " / ".join(f"{yr_or[v]:.2f}" for v in (2023, 2024, 2025)))
_chain = rate_shift(-m_w.params["z_b"] * m_base.fe_params["z_hoop"] / SD_B)
rep("R3g", "via get-off alone: pressure per SD faster hoop", "0.105 → 0.109", f"{base_rate:.3f} → {_chain:.3f}")
_direct = rate_shift(m_hp.params["z_fast"])
rep("R3g", "1 SD faster hoop: pressure rate (OR applied to the base rate)", "0.105 → 0.117",
    f"{base_rate:.3f} → {_direct:.3f}")
rep("R3g", "extra pressures per 400 rushes", "about 5", f"about {round(400 * (_direct - base_rate)):.0f}")


# Figure 5: left, the same rusher on quicker and slower snaps; right, pressure vs position peers by hoop third
def boot_rate(d, B=1000, seed=0):
    g_ = d.groupby("nfl_id").pr.agg(["sum", "size"])
    rng_ = np.random.default_rng(seed)
    v = [(lambda i: g_["sum"].values[i].sum() / g_["size"].values[i].sum())(rng_.integers(0, len(g_), len(g_)))
         for _ in range(B)]
    return d.pr.mean(), *np.percentile(v, [2.5, 97.5])


BK = [(-9, -0.15, "0.15 s+\nquicker"), (-0.15, -0.05, "0.05–0.15\nquicker"), (-0.05, 0.05, "about\nusual"),
      (0.05, 0.15, "0.05–0.15\nslower"), (0.15, 9, "0.15 s+\nslower")]
left = [(lab, *boot_rate(rr[(rr.dev >= a) & (rr.dev < b)])) for a, b, lab in BK]
m_pos = gee_b(f"pr ~ {CTX_P}", dhp)
dhp = dhp.assign(exp=m_pos.fittedvalues.values)
# the GEE weights players, not snaps, so its fitted total is 7% below the observed one; rescale so that 1.00 is the average
EXP_SCALE = dhp.pr.sum() / dhp.exp.sum()
dhp["exp"] *= EXP_SCALE
zpos = Zh.z_fast.groupby(pl.nfl_position.reindex(ids_hp)).transform(lambda v: (v - v.mean()) / v.std())
terc = pd.qcut(zpos, 3, labels=["slowest third", "middle third", "fastest third"])
right = []
for k_, lab in enumerate(["slowest third", "middle third", "fastest third"]):
    dd_ = dhp[dhp.nfl_id.isin(terc.index[terc == lab])]
    g_ = dd_.groupby("nfl_id")[["pr", "exp"]].sum()
    rng_ = np.random.default_rng(k_)
    v = [(lambda i: g_.pr.values[i].sum() / g_.exp.values[i].sum())(rng_.integers(0, len(g_), len(g_)))
         for _ in range(1000)]
    right.append((lab, g_.pr.sum() / g_.exp.sum(), *np.percentile(v, [2.5, 97.5]), len(g_)))
rep("R3g", "Fig 5: pressure, 0.15 s+ quicker vs 0.15 s+ slower", "0.131 vs 0.073",
    f"{left[0][1]:.3f} vs {left[-1][1]:.3f}")
rep("R3g", "Fig 5: hoop thirds vs expected, slowest / fastest", "0.93 / 1.08",
    f"{right[0][1]:.2f} / {right[-1][1]:.2f}")
rep("R3g", "fastest third / slowest third", "1.15", f"{right[-1][1] / right[0][1]:.2f}")

# --- checks added 2026-12-21 (questions fixed before the run in `analysis/judge2.py`): quick throws; path length; interior vs edge
_k = ["game_id", "play_id"]
_db = pd.read_csv(os.path.join(DATA, "player_play.csv"), usecols=_k + ["dropback_duration"]).dropna().groupby(_k).dropback_duration.median()
_q = rr.join(_db, on=_k)
_q = _q[_q.dropback_duration >= 2.5]
m_q = gee_b(f"pr ~ {CTX_P} + z_w + z_b", _q)
rep("R3g", "within-player OR, ball held 2.5 s or longer", "1.29", f"{np.exp(-m_q.params['z_w']):.2f}")
_len = {}
for _p, (_d, _x, _y) in hoop_tracks.items():
    _mv = np.nonzero(np.hypot(np.gradient(_x), np.gradient(_y)) * HZ > 0.5)[0]
    _len[_p] = np.hypot(np.diff(_x[_mv[0]:_mv[-1] + 1]), np.diff(_y[_mv[0]:_mv[-1] + 1])).sum()
_P = pd.DataFrame({"t": blup, "dur": hoop.reindex(blup.index), "len": pd.Series(_len).reindex(blup.index),
                   "pos": pl.nfl_position.reindex(blup.index)}).dropna()
_rk = _P[["t", "dur", "len"]].rank()
_res = lambda c_: _rk[c_] - np.polyval(np.polyfit(_rk.len, _rk[c_], 1), _rk.len)  # noqa: E731
rep("R1", "partial rho, get-off vs hoop time given path length", "+0.23", f"{np.corrcoef(_res('t'), _res('dur'))[0, 1]:+.2f}")
rep("R1", "rho, get-off vs mean speed through the hoop", "−0.17", f"{spearmanr(_P.t, _P.len / _P.dur)[0]:+.2f}".replace("-", "−"))
_P["dr"] = _P.dur - _P.groupby("pos").dur.transform("mean")
for _n, _ps, _w in (("interior", ["DT", "NT"], "+0.56"), ("edge", ["DE", "OLB"], "+0.30")):
    _s = _P[_P.pos.isin(_ps)]
    rep("R1", f"rho within {_n} linemen (n {len(_s)})", _w, f"{spearmanr(_s.t, _s.dr)[0]:+.2f}")

fig, ax = plt.subplots(1, 2, figsize=(FIG_W, 5.0), gridspec_kw={"width_ratios": [1.25, 1]})
xs_ = np.arange(len(left))
ax[0].bar(xs_, [v[1] for v in left], color=[BLUE, BLUE, GREY, RED, RED], alpha=0.85, width=0.65)
ax[0].errorbar(xs_, [v[1] for v in left], yerr=[[v[1] - v[2] for v in left], [v[3] - v[1] for v in left]],
               fmt="none", ecolor=INK, lw=1.1, capsize=3)
for x_, v in zip(xs_, left):
    ax[0].text(x_, v[3] + 0.003, f"{100 * v[1]:.1f}%", ha="center", fontsize=9)
ax[0].set_xticks(xs_, [v[0] for v in left], fontsize=8.5)
ax[0].set_xlabel("get-off on the snap vs the same player's own average")
ax[0].set_ylabel("pressure rate per pass rush")
ax[0].set_title("the same rusher, quicker and slower snaps", fontsize=10, loc="left")
ax[0].set_yticks([0, 0.04, 0.08, 0.12])
ax[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
xr = np.arange(len(right))
ax[1].bar(xr, [v[1] for v in right], color=[GREY, "#8fb4e3", BLUE], width=0.6)
ax[1].errorbar(xr, [v[1] for v in right], yerr=[[v[1] - v[2] for v in right], [v[3] - v[1] for v in right]],
               fmt="none", ecolor=INK, lw=1.1, capsize=3)
for x_, v in zip(xr, right):
    ax[1].text(x_, v[3] + 0.02, f"×{v[1]:.2f}", ha="center", fontsize=9.5)
ax[1].axhline(1, color=INK, lw=0.8, ls=":")
ax[1].set_ylim(0.6, 1.45)
ax[1].set_xticks(xr, [f"{v[0]}\n(n={v[4]})" for v in right], fontsize=8.5)
ax[1].set_xlabel("hoop time, third within position")
ax[1].set_ylabel("pressures / expected for\nposition and situation")
ax[1].set_title("rookies by hoop time", fontsize=10, loc="left")
headline(fig, 5, "Quicker get-off wins snaps, and fast-hoop rookies pressure more",
         f"Left: {len(rr):,} pass-rush snaps of {rr.nfl_id.nunique()} DL / edge rookies, grouped by how far the snap's "
         f"get-off sits from the player's own average; logistic GEE odds ratio "
         f"{np.exp(-m_w.params['z_w']):.2f} [{np.exp(-ci_w[1]):.2f}, {np.exp(-ci_w[0]):.2f}] per {SD_W:.2f} s quicker. "
         f"Right: {dhp.nfl_id.nunique()} rookies with a hoop rep, "
         f"pressures divided by the number expected from position and situation (1 = average); odds ratio "
         f"{np.exp(m_hp.params['z_fast']):.2f} [{np.exp(ci_hp[0]):.2f}, {np.exp(ci_hp[1]):.2f}] per SD faster hoop "
         f"after the stopwatch drills and draft slot (p {m_hp.pvalues['z_fast']:.4f}; "
         f"{100 * np.mean(bs_hp > 0):.0f}% of whole-player resamples positive). "
         "Bars and brackets: 95% intervals (player bootstrap; GEE robust for the odds ratios).")
save(fig, "fig5_getoff_pressure.png")
lap("Result 3: pressure")

# %% [markdown]
# ## 5. Robustness: the 2023 class
#
# The weak year. Its position mix, the three players that hold the correlation down most, and a heterogeneity test
# across the three classes (Cochran's Q on Fisher z; the Spearman standard error uses 1.06 / (n - 3)).

# %%
print("Robustness")
r23 = FR.loc["2023 draft class"]
rep("Rob", "2023 rho", "+0.07", f"{r23.rho:+.2f}")
rep("Rob", "2023 95% CI", "[−0.27, +0.42]", f"[{r23.lo:+.2f}, {r23.hi:+.2f}]".replace("-", "−"))
rep("Rob", "2023 players", "31", f"{r23.n}")
k23 = (yr == 2023) & (pos == "OLB")
rep("Rob", "2023 OLB rho", "−0.43", f"{spearmanr(x_hoop[k23], blup[k23])[0]:+.2f}".replace("-", "−"))
rep("Rob", "2023 OLB players", "9", f"{int(k23.sum())}")
x3, y3 = x_hoop[yr == 2023], blup[yr == 2023]
loo = pd.Series({i: spearmanr(x3.drop(i), y3.drop(i))[0] for i in x3.index})
drop3 = list((loo - r23.rho).sort_values(ascending=False).index[:3])
rep("Rob", "2023 rho without the 3 most suppressing players", "+0.23",
    f"{spearmanr(x3.drop(drop3), y3.drop(drop3))[0]:+.2f}")
print("  those three: " + ", ".join(f"{pl.display_name[j]} ({pos[j]}, hoop {x3[j]:.2f} s, get-off {y3[j]:+.3f})"
                                    for j in drop3))
zs = np.array([np.arctanh(FR.loc[f"{v} draft class", "rho"]) for v in (2023, 2024, 2025)])
w = np.array([(FR.loc[f"{v} draft class", "n"] - 3) / 1.06 for v in (2023, 2024, 2025)])
zbar = (w * zs).sum() / w.sum()
Q = (w * (zs - zbar) ** 2).sum()
rep("Rob", "Cochran's Q p across years", "0.16", f"{chi2.sf(Q, 2):.2f}")
rep("Rob", "pooled (Fisher) rho", "+0.34", f"{np.tanh(zbar):+.2f}")
lap("robustness")

# %% [markdown]
# ## 6. The same physical traits in drills and in games
#
# For Results 3 and 4 we measure the same quantity on both sides with the same code: positions smoothed with a 3-frame
# mean, speed at 10 Hz, start of motion = first frame above 0.5 yd/s.
#
# * `v10`: speed 1.0 s after the start; `vmax`: top speed; `amax`: peak 0.3 s acceleration in the first 2 s;
#   `dmax`: peak 0.3 s deceleration from at least 3 yd/s.
# * Drill traits: the 40-yard dash (cut at 40 yd) gives `D_v10_40` and `D_vmax40` (mean over attempts); `D_acc` and
#   `D_dec` are z-scored within each drill and averaged over a player's drills.
# * Game traits: per play from the snap (6 s window); the player's value is the 80th percentile over his plays (90th
#   for top speed on deep routes for receivers).
#
# The game files are read in chunks, keeping only the columns we need. This is the slow step (a few minutes).

# %%
GROUP = {"WR": "WR", "TE": "TE", "CB": "CB", "DB": "CB", "SS": "S", "FS": "S", "DE": "EDGE", "OLB": "EDGE",
         "DT": "DT", "NT": "DT", "T": "OL", "G": "OL", "C": "OL"}
GROUPS = ["WR", "TE", "CB", "S", "EDGE", "DT", "OL"]
DEEP, BREAK = {"GO", "POST", "CORNER", "WHEEL"}, {"HITCH", "OUT", "IN"}
DT_, GT_ = ["D_vmax40", "D_v10_40", "D_acc", "D_dec"], ["G_vmax", "G_v10", "G_amax", "G_dec"]
PRIMARY = {"WR": ("D_vmax40", "G_vmax"), "TE": ("D_vmax40", "G_vmax"), "CB": ("D_v10_40", "G_v10"),
           "S": ("D_v10_40", "G_v10"), "EDGE": ("D_v10_40", "G_v10"), "DT": ("D_v10_40", "G_v10"),
           "OL": ("D_acc", "G_amax")}
STOPWATCH = {"D_vmax40": "forty", "D_v10_40": "ten_yd_split", "D_acc": "three_cone", "D_dec": "three_cone"}
grp = pl.nfl_position.map(GROUP)


def smooth(a, k=3):
    a = np.asarray(a, float)
    if len(a) < k:
        return a
    return np.convolve(np.pad(a, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")


def trait_feats(x, y, start=0, stop=None, o=None):
    xs, ys = smooth(x), smooth(y)
    vx, vy = np.gradient(xs) * HZ, np.gradient(ys) * HZ
    sp = np.hypot(vx, vy)
    stop = len(sp) if stop is None else min(stop, len(sp))
    s = sp[start:stop]
    if len(s) < 15:
        return None
    mv = np.nonzero(s > 0.5)[0]
    if not len(mv) or mv[0] > 20:
        return None
    m0 = mv[0]
    r = {"vmax": s.max(), "v10": s[m0 + 10] if len(s) > m0 + 10 else np.nan}
    a = s[m0:m0 + 20]
    r["amax"] = ((a[3:] - a[:-3]) / 0.3).max() if len(a) > 4 else np.nan
    d = (s[:-3] - s[3:]) / 0.3
    d = d[s[:-3] >= 3.0]
    r["dmax"] = d.max() if len(d) else np.nan
    if o is not None:     # back-pedal: heading vs body orientation over the first second of motion
        a0, b0 = start + m0 + 1, min(stop, start + m0 + 11)
        hd = np.degrees(np.arctan2(vx[a0:b0], vy[a0:b0])) % 360
        gap = np.abs((np.asarray(o, float)[a0:b0] - hd + 180) % 360 - 180)
        r["back"] = float(np.nanmean(gap)) if b0 > a0 else np.nan
    if r["vmax"] > 12.5 or (r["amax"] == r["amax"] and r["amax"] > 15):   # tracking glitch
        return None
    return r


# drill traits
rows = []
c_sorted = ct.sort_values(["nfl_id", "event_id", "drill_name", "attempt", "time"])
for (pid, eid, dn, att), g in c_sorted.groupby(["nfl_id", "event_id", "drill_name", "attempt"], sort=False):
    x, y = g.x.values, g.y.values
    stop = None
    if dn == "FORTY_YARD_DASH":          # cut at 40 yd of travel from the start of motion
        sp = np.hypot(np.diff(smooth(x)), np.diff(smooth(y)))
        mv = np.nonzero(sp * HZ > 0.5)[0]
        if not len(mv):
            continue
        cum = np.cumsum(sp[mv[0]:])
        if cum[-1] < 35:
            continue
        k = np.nonzero(cum >= 40)[0]
        stop = mv[0] + k[0] + 2 if len(k) else None
    r = trait_feats(x, y, 0, stop)
    if r is None:
        continue
    if dn == "FORTY_YARD_DASH":
        r["dmax"] = np.nan
    r.update(nfl_id=pid, drill=dn, att=att)
    rows.append(r)
dt = pd.DataFrame(rows)
f40 = dt[dt.drill == "FORTY_YARD_DASH"].sort_values(["nfl_id", "att"])
D = f40.groupby("nfl_id")[["vmax", "v10"]].mean().rename(columns={"vmax": "D_vmax40", "v10": "D_v10_40"})
pm = dt.groupby(["nfl_id", "drill"])[["amax", "dmax"]].mean().reset_index()
for col in ("amax", "dmax"):
    gg = pm.groupby("drill")[col]
    pm[col + "_z"] = (pm[col] - gg.transform("mean")) / gg.transform("std")
D = D.join(pm.groupby("nfl_id").amax_z.mean().rename("D_acc"), how="outer")
D = D.join(pm[pm.drill != "FORTY_YARD_DASH"].groupby("nfl_id").dmax_z.mean().rename("D_dec"), how="outer")
print("drill attempts", len(dt), " players with drill traits", len(D))
lap("drill traits")

# %%
CACHE = os.environ.get("BDB_CACHE")          # optional, for repeated local runs only
gp_path = os.path.join(CACHE, "nb_game_plays.parquet") if CACHE else None
if gp_path and os.path.exists(gp_path):
    gp = pd.read_parquet(gp_path)
else:
    keep = set(pl.index[pl.nfl_position.isin(GROUP.keys())])
    ppk = pp_all[pp_all.nfl_id.isin(keep)][["game_id", "play_id", "nfl_id", "route_ran", "pass_result",
                                             "play_nullified_by_penalty"]].drop_duplicates(["game_id", "play_id", "nfl_id"])
    rows = []
    for season in (2023, 2024, 2025):
        parts = [ch[ch.nfl_id.isin(keep)] for ch in pd.read_csv(
            os.path.join(DATA, f"game_tracking_{season}.csv"), chunksize=4_000_000,
            usecols=["game_id", "play_id", "nfl_id", "time", "x", "y", "o", "event"])]
        g = pd.concat(parts, ignore_index=True).sort_values(["game_id", "play_id", "nfl_id", "time"])
        del parts
        key = g[["game_id", "play_id", "nfl_id"]].values
        brk = np.r_[0, np.nonzero((np.diff(key, axis=0) != 0).any(1))[0] + 1, len(g)]
        x, y, o = g.x.values, g.y.values, g.o.values
        snap = np.isin(g.event.values, ["ball_snap", "snap_direct"])
        del g
        for i0, i1 in zip(brk[:-1], brk[1:]):
            sn = np.nonzero(snap[i0:i1])[0]
            if not len(sn):
                continue
            r = trait_feats(x[i0:i1], y[i0:i1], sn[0], sn[0] + 60, o[i0:i1])
            if r is None:
                continue
            r.update(game_id=key[i0, 0], play_id=key[i0, 1], nfl_id=key[i0, 2], season=season)
            rows.append(r)
        print(f"  season {season}: player-plays so far {len(rows)}  ({time.time() - T0:.0f} s)")
    gp = pd.DataFrame(rows).merge(ppk, on=["game_id", "play_id", "nfl_id"], how="left")
    gp = gp[gp.play_nullified_by_penalty.fillna("N") != "Y"].drop(columns="play_nullified_by_penalty")
    if gp_path:
        gp.to_parquet(gp_path)

gq = gp.sort_values(["nfl_id", "game_id", "play_id"]).copy()
gq["grp"] = gq.nfl_id.map(grp)
gq["route"] = gq.route_ran.fillna("")
recv, db = gq.grp.isin(["WR", "TE"]), gq.grp.isin(["CB", "S"])
subsets = {"G_vmax": (np.where(recv, gq.route.isin(DEEP), True), "vmax", 0.9),
           "G_v10": (np.ones(len(gq), bool), "v10", 0.8),
           "G_amax": (np.ones(len(gq), bool), "amax", 0.8),
           "G_dec": (np.where(recv, gq.route.isin(BREAK), np.where(db, gq.back > 110, True)), "dmax", 0.8)}
G = {}
for name, (mask, col, q) in subsets.items():
    s = gq[mask & gq[col].notna()]
    nn = s.groupby("nfl_id").size()
    s = s[s.nfl_id.isin(nn.index[nn >= (10 if name in ("G_vmax", "G_dec") else 30)])]
    G[name] = s.groupby("nfl_id")[col].quantile(q)
G = pd.DataFrame(G)
J = D.join(G, how="inner").join(grp.rename("grp")).join(pl[["draft_year", "display_name"]]).join(
    cr[["forty", "ten_yd_split", "three_cone", "combine_weight"]])
print("game player-plays", len(gp), " players with game traits", len(G), " joined", len(J))
lap("game traits")

# %% [markdown]
# ## 7. Result 4: the first second of the 40, and pressure
#
# **Translation.** The tracked 40-yard speed at 1.0 s (`v10`) against the same speed in games, for cornerbacks and
# defensive tackles; and the partial rank correlation after the stopwatch 10-yard split and the weight.

# %%
def rho(a, b):
    return np.corrcoef(rankdata(a), rankdata(b))[0, 1]


def partial(a, b, Z):
    def res(v):
        A = np.column_stack([np.ones(len(v))] + [rankdata(z) for z in Z.T])
        rv = rankdata(v)
        return rv - A @ np.linalg.lstsq(A, rv, rcond=None)[0]
    return np.corrcoef(res(a), res(b))[0, 1]


print("Result 3: translation")
PART, SPLIT_R = {}, {}
for g_, w_r, w_p in (("CB", "+0.41", "+0.37"), ("DT", "+0.44", "+0.32")):
    k = J[J.grp == g_][["D_v10_40", "G_v10", "ten_yd_split", "combine_weight"]]
    s = k[["D_v10_40", "G_v10"]].dropna()
    kw = k.dropna()
    rep("R3", f"{g_} drill v10 vs game burst rho", w_r, f"{rho(s.D_v10_40.values, s.G_v10.values):+.2f}")
    rep("R3", f"{g_} beyond split + weight (partial rho)", w_p,
        f"{partial(kw.D_v10_40.values, kw.G_v10.values, kw[['ten_yd_split', 'combine_weight']].values):+.2f}")
    PART[g_] = partial(kw.D_v10_40.values, kw.G_v10.values, kw[['ten_yd_split', 'combine_weight']].values)
    s2_ = k[["ten_yd_split", "G_v10"]].dropna()
    SPLIT_R[g_] = rho(-s2_.ten_yd_split.values, s2_.G_v10.values)   # sign: positive = quicker split, quicker in games
    print(f"    n {len(s)} (partial n {len(kw)}), stopwatch split alone vs game burst {SPLIT_R[g_]:+.2f}")

# %% [markdown]
# **Figure 6.** For each position, the two players whose stopwatch 10-yard splits are within 0.02 s of each other but
# whose tracked `v10` differs most (both with a short creep before the real start: time from 0.5 to 2 yd/s at or below
# the group median, so the gap is in the rise itself, not in where time zero falls).

# %%
c40 = ct[ct.drill_name == "FORTY_YARD_DASH"]
on_rows = []
for (pid, _, _), g in c40.groupby(["nfl_id", "event_id", "attempt"]):
    g = g.sort_values("time")
    sp = np.hypot(np.gradient(smooth(g.x.values)), np.gradient(smooth(g.y.values))) * HZ
    m05, m2 = np.nonzero(sp > 0.5)[0], np.nonzero(sp > 2.0)[0]
    on_rows.append({"nfl_id": pid, "creep": (m2[0] - m05[0]) / HZ if len(m05) and len(m2) else np.nan})
creep = pd.DataFrame(on_rows).groupby("nfl_id").creep.mean()


def speed_curves(pid, t_max=2.0):
    out = []
    for _, g in c40[c40.nfl_id == pid].groupby(["event_id", "attempt"]):
        g = g.sort_values("time")
        sp = np.hypot(np.gradient(smooth(g.x.values)), np.gradient(smooth(g.y.values))) * HZ
        mv = np.nonzero(sp > 0.5)[0]
        if len(mv):
            out.append(sp[mv[0]:mv[0] + int(t_max * HZ) + 1])
    return out


fig, ax = plt.subplots(2, 2, figsize=(FIG_W, 8.2), gridspec_kw={"width_ratios": [3, 2]})
V10N = {}
for row, g_ in enumerate(["CB", "DT"]):
    kk = J[J.grp == g_].dropna(subset=["D_v10_40", "G_v10", "ten_yd_split"]).join(creep)
    ok = kk.index[kk.creep <= kk.creep.median()]
    bestp = None
    for a, b in itertools.combinations(ok, 2):
        if abs(kk.ten_yd_split[a] - kk.ten_yd_split[b]) <= 0.02 + 1e-9:
            dv = abs(kk.D_v10_40[a] - kk.D_v10_40[b])
            if bestp is None or dv > bestp[0]:
                bestp = (dv, a, b)
    pair = sorted(bestp[1:], key=lambda i: -kk.D_v10_40[i])
    print(f"  Figure 6 {g_} pair: " + "  vs  ".join(f"{kk.display_name[i]} split {kk.ten_yd_split[i]:.2f} v10 "
                                                     f"{kk.D_v10_40[i]:.2f}" for i in pair))
    for i, col in zip(pair, [BLUE, ORANGE]):
        cur = speed_curves(i)
        L = min(len(u) for u in cur)
        for u in cur:
            ax[row, 0].plot(np.arange(len(u)) / HZ, u, color=col, lw=0.8, alpha=0.35)
        ax[row, 0].plot(np.arange(L) / HZ, np.mean([u[:L] for u in cur], axis=0), color=col, lw=2.2,
                        label=f"{kk.display_name[i]}: split {kk.ten_yd_split[i]:.2f} s, {kk.D_v10_40[i]:.1f} yd/s at "
                              f"1.0 s; in games {kk.G_v10[i]:.2f}")
    ax[row, 0].axvline(1.0, color="#999", lw=0.8, ls=":")
    ax[row, 0].set_xlim(0, 2)
    ax[row, 0].set_xlabel("seconds from the first movement in the 40-yard dash")
    ax[row, 0].set_ylabel("tracked speed (yd/s)")
    ax[row, 0].set_title(f"{g_}: same stopwatch 10-yard split, different first second", fontsize=10.5, loc="left",
                         weight="bold")
    ax[row, 0].legend(frameon=False, fontsize=8, loc="upper left")
    ax[row, 0].text(1.02, 0.3, "1.0 s", fontsize=8.5, color="#555555")
    s = kk[["D_v10_40", "G_v10", "draft_year"]]
    for v in (2023, 2024, 2025):
        m = s.draft_year == v
        ax[row, 1].scatter(s.D_v10_40[m], s.G_v10[m], s=16, color=YEAR_COL[v], alpha=0.75, label=f"{v} draft class")
    for i in pair:
        ax[row, 1].scatter([kk.D_v10_40[i]], [kk.G_v10[i]], s=70, facecolor="none", edgecolor=INK, lw=1.4)
    bb = np.polyfit(s.D_v10_40, s.G_v10, 1)
    xs = np.linspace(s.D_v10_40.min(), s.D_v10_40.max(), 50)
    ax[row, 1].plot(xs, np.polyval(bb, xs), color=INK, lw=1)
    ax[row, 1].set_xlabel("Combine: 40-yd speed at 1.0 s (yd/s)")
    ax[row, 1].set_ylabel("games: speed 1.0 s after\nfirst movement (yd/s)")
    ax[row, 1].set_title(f"{g_}, all {len(s)} players: ρ {rho(s.D_v10_40.values, s.G_v10.values):+.2f}", fontsize=10.5,
                         loc="left", weight="bold")
    ax[row, 1].legend(frameon=False, fontsize=7.5, loc="lower right")
    V10N[g_] = len(s)
headline(fig, 6, "Same 10-yard split, different first second, and the first second shows up in games",
         "Left: the two players (circled on the right) whose stopwatch 10-yard splits are within 0.02 s but whose "
         "tracked speed 1.0 s into the 40 differs most; thin lines are single reps, thick the mean. Right: tracked "
         f"speed at 1.0 s against the same quantity measured after the snap in games (cornerbacks n={V10N['CB']}, "
         f"defensive tackles n={V10N['DT']}). For cornerbacks the stopwatch split alone barely tracks game burst "
         f"(ρ {SPLIT_R['CB']:+.2f}); the tracked first second still correlates {PART['CB']:+.2f} (CB) and {PART['DT']:+.2f} (DT) "
         "after removing the split and weight.".replace("-0", "−0"))
save(fig, "fig6_forty_curve.png")
lap("Figure 6")

# %% [markdown]
# **Pressure.** Every pass-rush snap of a DT / NT rookie with a tracked 40 (`blitzing` true in `player_play`).
# Pressure = a recorded time to pressure, a QB hurry or a sack. The pre-registered model is a logistic GEE clustered
# by player (exchangeable), with the position, the small base (forty, 10-yd split, weight, log draft slot;
# standardized, median-imputed) and z(v10).

# %%
pr = pp_all.copy()
pr["pos"] = pl.nfl_position.reindex(pr.nfl_id).values
pr = pr[pr.pos.isin(DL_POS) & pr.blitzing.astype(str).str.upper().isin(["TRUE", "1", "1.0"])].copy()
pr["pr"] = (pr.time_to_pressure.notna() | pr.time_to_qb_hurry.notna() | (pr.sack.fillna(0) > 0)).astype(float)
pr["shotgun"] = (pr.offense_formation == "SHOTGUN").astype(float)
pr["ytg"] = pr.yards_to_go.clip(upper=20).astype(float)
pr["edge"] = (pr.lined_up_position == "EDGE").astype(float)
pr["down"] = pr.down.fillna(1).astype(int)
pr = pr[["game_id", "play_id", "nfl_id", "pos", "pr", "shotgun", "down", "ytg", "edge"]]
cnt = pr.groupby("nfl_id").pr.agg(["sum", "size"])


def zcols(cols, idx):
    Z = base_log.reindex(idx)[cols].copy()
    Z = Z.fillna(Z.median())
    Z = (Z - Z.mean()) / Z.std()
    Z.columns = ["b_" + c for c in cols]
    return Z


def gee(formula, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return smf.gee(formula, "nfl_id", data, family=sm.families.Binomial(),
                       cov_struct=sm.cov_struct.Exchangeable()).fit()


def rush_set(keep_pos):
    idx = cnt.index[pl.nfl_position.reindex(cnt.index).isin(keep_pos)]
    idx = idx[D.reindex(idx).D_v10_40.notna().values]
    v = D.reindex(idx).D_v10_40
    X = zcols(FULL, idx).assign(z_v10=(v - v.mean()) / v.std())
    return idx, v, pr[pr.nfl_id.isin(idx)].join(X, on="nfl_id")


S_TERMS = " + ".join("b_" + c for c in SMALL)
F_TERMS = " + ".join("b_" + c for c in FULL)
F_PRIM = f"pr ~ C(pos) + {S_TERMS} + z_v10"
ids_dt, v_dt, dpr = rush_set(["DT", "NT"])
print("Result 3: pressure")
rep("R3", "DT/NT rookies with v10 and rush snaps", "41", f"{len(ids_dt)}")
rep("R3", "pass-rush snaps", "10,600", f"{len(dpr):,}")
m_p = gee(F_PRIM, dpr)
b_p, ci_p = m_p.params["z_v10"], m_p.conf_int().loc["z_v10"]
rep("R3", "GEE beta per sd of v10", "+0.146", f"{b_p:+.3f}")
rep("R3", "odds ratio", "1.16", f"{np.exp(b_p):.2f}")
rep("R3", "odds ratio 95% CI", "1.03–1.30", f"{np.exp(ci_p[0]):.2f}–{np.exp(ci_p[1]):.2f}")
rep("R3", "95% CI (of beta)", "[+0.026, +0.265]", f"[{ci_p[0]:+.3f}, {ci_p[1]:+.3f}]")
rep("R3", "p", "0.017", f"{m_p.pvalues['z_v10']:.3f}")
rep("R3", "with the full base", "+0.154", f"{gee(f'pr ~ C(pos) + {F_TERMS} + z_v10', dpr).params['z_v10']:+.3f}")
rep("R3", "with situation controls", "+0.157",
    f"{gee(f'pr ~ C(pos) + {S_TERMS} + shotgun + C(down) + ytg + edge + z_v10', dpr).params['z_v10']:+.3f}")
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM  # noqa: E402

glmm = BinomialBayesMixedGLM.from_formula(F_PRIM, {"player": "0 + C(nfl_id)"}, dpr).fit_vb()
rep("R3", "GLMM with a player intercept", "+0.145", f"{glmm.fe_mean[list(glmm.model.exog_names).index('z_v10')]:+.3f}")

GROUPS_P = {i: g for i, g in dpr.groupby("nfl_id")}


def boot_gee(pick):
    bd = pd.concat([GROUPS_P[i].assign(nfl_id=k) for k, i in enumerate(pick)], ignore_index=True)
    try:
        return gee(F_PRIM, bd).params["z_v10"]
    except Exception:  # noqa: BLE001
        return np.nan


rng = np.random.default_rng(0)
arr = np.array(list(GROUPS_P))
bs = np.array([b for b in pmap(boot_gee, [rng.choice(arr, len(arr)) for _ in range(300)]) if b == b])
rep("R3", "player bootstrap share > 0", "92%", f"{100 * np.mean(bs > 0):.0f}%")
rep("R3", "player bootstrap 95% interval", "[−0.04, +0.30]",
    f"[{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]".replace("-", "−"))
ids_dl, _, dpr_dl = rush_set(DL_POS)
m_dl = gee(f"pr ~ C(pos) + {S_TERMS} + z_v10", dpr_dl)
rep("R3", "all DL beta", "+0.075", f"{m_dl.params['z_v10']:+.3f}")
rep("R3", "all DL p", "0.13", f"{m_dl.pvalues['z_v10']:.2f}")
lap("pressure GEE + bootstrap")

# %% [markdown]
# **The 2025 class.** Its own coefficient, the effect of leaving out each 2025 player, how often a random group of 14
# of the 41 players is as low (1,000 draws), and a Wald test of v10 x draft year.

# %%
yr_dt = pl.draft_year.reindex(ids_dt)
dpr["yr"] = yr_dt.reindex(dpr.nfl_id).values
k25 = ids_dt[(yr_dt == 2025).values]
d25 = dpr[dpr.nfl_id.isin(k25)]
m25 = gee(F_PRIM, d25)
b25, ci25 = m25.params["z_v10"], m25.conf_int().loc["z_v10"]
rep("R3", "2025 class beta", "−0.21", f"{b25:+.2f}".replace("-", "−"))
rep("R3", "2025 class 95% CI", "[−0.51, +0.10]", f"[{ci25[0]:+.2f}, {ci25[1]:+.2f}]".replace("-", "−"))
rep("R3", "2025 class players", "14", f"{len(k25)}")
brinson = pl.index[pl.display_name == "Warren Brinson"].intersection(k25)
loo_b = gee(F_PRIM, d25[~d25.nfl_id.isin(brinson)]).params["z_v10"]
rep("R3", "2025 without Warren Brinson", "+0.00", f"{loo_b:+.2f}")
others = [gee(F_PRIM, d25[d25.nfl_id != i]).params["z_v10"] for i in k25 if i not in brinson]
print(f"  leaving out any other 2025 player: {min(others):+.2f} to {max(others):+.2f}")
for t in (2023, 2024):
    print(f"  {t} class beta {gee(F_PRIM, dpr[dpr.yr == t]).params['z_v10']:+.3f}")


def perm_gee(pick):
    try:
        return gee(F_PRIM, pd.concat([GROUPS_P[i] for i in pick], ignore_index=True)).params["z_v10"]
    except Exception:  # noqa: BLE001
        return np.nan


rng = np.random.default_rng(0)
low = np.array([b for b in pmap(perm_gee, [rng.choice(np.array(ids_dt), len(k25), replace=False) for _ in range(1000)])
                if b == b])
rep("R3", "random 14-player group as low as 2025", "3.2%", f"{100 * np.mean(low <= b25):.1f}%")
mi = gee(f"pr ~ C(pos) + {S_TERMS} + z_v10 * C(yr)", dpr)
names = [n for n in mi.params.index if n.startswith("z_v10:")]
Rm = np.zeros((len(names), len(mi.params)))
for r_, n_ in enumerate(names):
    Rm[r_, list(mi.params.index).index(n_)] = 1
wt = mi.wald_test(Rm, scalar=True)
rep("R3", "Wald p, v10 x year", "0.14", f"{float(wt.pvalue):.2f}")

# %% [markdown]
# **Pressure by third of v10** (quoted in the text; its figure was dropped on 2026-12-07 for the player card).
# Pooled pressure rate by tercile of v10 with a player cluster bootstrap (2,000; the generator continues from the
# permutation above, so the digits are the same as when this was Figure 7).

# %%
tert = pd.qcut(v_dt, 3, labels=["low", "mid", "high"])
trows = []
for t in ["low", "mid", "high"]:
    per = dpr[dpr.nfl_id.isin(tert.index[tert == t])].groupby("nfl_id").pr.agg(["sum", "size"])
    bsr = []
    for _ in range(2000):
        s = per.iloc[rng.integers(0, len(per), len(per))]
        bsr.append(s["sum"].sum() / s["size"].sum())
    trows.append((t, len(per), per["sum"].sum() / per["size"].sum(), *np.percentile(bsr, [2.5, 97.5]),
                  v_dt[tert == t].min(), v_dt[tert == t].max()))
for (t, n_, rate, lo, hi, _, _), w in zip(trows, ("0.060 [0.045, 0.069]", "0.067 [0.041, 0.083]",
                                                  "0.081 [0.065, 0.091]")):
    rep("R3", f"pressure rate, {t} v10 tercile", w, f"{rate:.3f} [{lo:.3f}, {hi:.3f}]")
rep("R3", "high / low tercile ratio", "1.35", f"{trows[2][2] / trows[0][2]:.2f}")
rep("R3", "monotone low < mid < high", "yes", "yes" if trows[0][2] < trows[1][2] < trows[2][2] else "no")

lap("Result 3")

# %% [markdown]
# ## 8. Result 4 (continued): the map, and does it hold for the next class?
#
# Fixed before the run: for each position group, OLS on standardized inputs fitted on the 2023 and 2024 classes only,
# then used on the 2025 class.
#
# * S = stopwatch + weight, D = drill trait, F = drill trait + stopwatch + weight.
# * Pairs: the seven primary drill-to-game pairs (one per group), then every other pair with a Benjamini-Hochberg
#   q below 0.10 among all drill x game pairs of the in-sample map.
# * Primary metric: the pooled Spearman correlation of F's predictions with the observed trait over the seven
#   primaries, both ranked within group, with a 90% player bootstrap interval.
# * Pass rule: a pooled correlation of at least 0.2 with the interval above zero.

# %%
def p_rho(r, n):
    z = np.arctanh(np.clip(r, -0.999, 0.999)) * np.sqrt(max(n - 3, 1) / 1.06)
    return 2 * norm.sf(abs(z))


def bh(p):
    p = np.asarray(p)
    o = np.argsort(p)
    m = len(p)
    q = np.empty(m)
    q[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.minimum(q, 1)


pairs_all = []
for g_ in GROUPS:
    k = J[J.grp == g_]
    for d_ in DT_:
        for t_ in GT_:
            s = k[[d_, t_]].dropna()
            if len(s) >= 15:
                r_ = rho(s[d_].values, s[t_].values)
                pairs_all.append(dict(grp=g_, drill=d_, game=t_, n=len(s), rho=r_, p=p_rho(r_, len(s)),
                                      primary=PRIMARY[g_] == (d_, t_)))
MAP = pd.DataFrame(pairs_all)
MAP["q"] = bh(MAP.p.values)
print(f"in-sample map: {len(MAP)} pairs, BH q < 0.10: {int((MAP.q < 0.10).sum())}")


def rho_within_class(k, d_, t_):
    """Spearman with ranks taken inside each draft class, so class-level shifts cannot make a correlation."""
    s = k[[d_, t_, "draft_year"]].dropna()
    rk = s.groupby("draft_year")[[d_, t_]].rank(pct=True)
    return rho(rk[d_].values, rk[t_].values)


MAP["rho_wc"] = [rho_within_class(J[J.grp == r_.grp], r_.drill, r_.game) for r_ in MAP.itertuples()]
SIG = MAP[MAP.q < 0.10]
ART = SIG[(SIG.rho * SIG.rho_wc <= 0) | (SIG.rho_wc.abs() < SIG.rho.abs() / 3)]   # vanishes inside the classes
print(SIG.round(3).to_string(index=False))
rep("R4", "map: drill x game pairs tested", "112", f"{len(MAP)}")
rep("R4", "map: pairs with BH q < 0.10", "10", f"{len(SIG)}")
rep("R4", "map: of those, artefacts of class shifts", "1", f"{len(ART)}")
art = ART.iloc[0]
rep("R4", "map: the artefact pooled -> within class", "−0.31 → −0.01",
    f"{art.rho:+.2f} → {art.rho_wc:+.2f}".replace("-", "−"))
for g_, w_ in (("S", "+0.03"), ("EDGE", "+0.02"), ("OL", "−0.05")):
    r_ = MAP[(MAP.grp == g_) & MAP.primary].iloc[0]
    rep("R4", f"map: {g_} fixed pair rho", w_, f"{r_.rho:+.2f}".replace("-", "−"))
r_ = MAP[(MAP.grp == "EDGE") & (MAP.drill == "D_v10_40") & (MAP.game == "G_vmax")].iloc[0]
rep("R4", "map: EDGE 40-yd first second -> game top speed", "+0.47", f"{r_.rho:+.2f}")

# %% [markdown]
# **Figure 7: the map.** Every drill x game pair for every position group, the pair fixed in advance boxed, the pairs
# that survive Benjamini-Hochberg at q < 0.10 in bold, and the one that is only a shift between draft classes struck.

# %%
D_WORDS = ["40 top speed", "40 speed at 1.0 s", "acceleration,\nall drills", "deceleration,\nall drills"]
G_WORDS = ["top\nspeed", "speed\nat 1.0 s", "peak\naccel.", "peak\ndecel."]
GRP_WORDS = {"WR": "WR", "TE": "TE", "CB": "CB", "S": "Safety", "EDGE": "Edge", "DT": "DT / NT", "OL": "OL"}
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
CMAP = LinearSegmentedColormap.from_list("div", [RED, "#f4f3ef", BLUE])
fig, axs = plt.subplots(2, 4, figsize=(FIG_W, 7.4))
for i_, g_ in enumerate(GROUPS):
    a_ = axs.flat[i_]
    k = MAP[MAP.grp == g_]
    M = np.full((4, 4), np.nan)
    for r_ in k.itertuples():
        M[DT_.index(r_.drill), GT_.index(r_.game)] = r_.rho
    a_.imshow(M, cmap=CMAP, vmin=-0.6, vmax=0.6, aspect="auto")
    for r_ in k.itertuples():
        yi, xi = DT_.index(r_.drill), GT_.index(r_.game)
        sig = r_.q < 0.10
        is_art = sig and r_.Index in ART.index
        a_.text(xi, yi, f"{r_.rho:+.2f}".replace("-", "−"), ha="center", va="center",
                fontsize=9 if sig else 8, weight="bold" if sig else "normal",
                color="#ffffff" if abs(r_.rho) > 0.40 else (INK if sig else "#666666"))
        if sig:
            a_.plot(xi + 0.36, yi - 0.34, marker="o", ms=3.5, color=INK)
        if is_art:
            a_.plot([xi - 0.38, xi + 0.38], [yi, yi], color=INK, lw=1.2)
        if r_.primary:
            a_.add_patch(Rectangle((xi - 0.47, yi - 0.47), 0.94, 0.94, fill=False, ec=INK, lw=2))
    for yi in range(4):
        for xi in range(4):
            if np.isnan(M[yi, xi]):
                a_.text(xi, yi, "n<15", ha="center", va="center", fontsize=7, color=GREY)
    n_g = int(k.n.max())
    a_.set_title(f"{GRP_WORDS[g_]}  (n ≤ {n_g})", fontsize=10, loc="left", weight="bold", pad=4)
    a_.xaxis.tick_top()
    a_.set_xticks(range(4), G_WORDS, fontsize=8)
    a_.set_yticks(range(4), D_WORDS if i_ % 4 == 0 else [""] * 4, fontsize=8)
    a_.tick_params(length=0, pad=2)
    for sp_ in a_.spines.values():
        sp_.set_visible(False)
lg = axs[1, 3]
lg.axis("off")
cb_ax = lg.inset_axes([0.05, 0.84, 0.85, 0.07])
sm_ = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-0.6, 0.6))
cbar = fig.colorbar(sm_, cax=cb_ax, orientation="horizontal")
cbar.set_ticks([-0.6, -0.3, 0, 0.3, 0.6])
cbar.ax.tick_params(labelsize=8)
cbar.outline.set_visible(False)
lg.text(0.05, 0.95, "Spearman ρ, drill vs game", fontsize=8.5, transform=lg.transAxes, color=INK)
lg.add_patch(Rectangle((0.05, 0.56), 0.16, 0.14, fill=False, ec=INK, lw=2, transform=lg.transAxes))
lg.text(0.27, 0.63, "pair fixed in advance\n(one per position)", fontsize=8.5, va="center", transform=lg.transAxes)
lg.text(0.12, 0.43, "+0.44", fontsize=9, weight="bold", ha="center", va="center", transform=lg.transAxes)
lg.plot(0.237, 0.47, marker="o", ms=3.5, color=INK, transform=lg.transAxes)
lg.text(0.27, 0.43, f"BH q < 0.10 over\nall {len(MAP)} pairs", fontsize=8.5, va="center",
        transform=lg.transAxes)
lg.text(0.13, 0.25, f"{art.rho:+.2f}".replace("-", "−"), fontsize=9, weight="bold", ha="center", va="center",
        transform=lg.transAxes)
lg.plot([0.05, 0.21], [0.25, 0.25], color=INK, lw=1.2, transform=lg.transAxes)
lg.text(0.27, 0.25, "gone with ranks\ninside draft class", fontsize=8.5, va="center", transform=lg.transAxes)
lg.text(0.05, 0.0, "rows: Combine drill (tracked)\ncolumns: same rookie in games", fontsize=8, color="#555555",
        va="bottom", transform=lg.transAxes)
n_true = len(SIG) - len(ART)
TRUE = SIG.drop(ART.index)
assert TRUE.drill.isin(["D_vmax40", "D_v10_40"]).all() and (TRUE.rho > 0).all()
headline(fig, 7, f"What carries into games is 40-yard speed: all {len(TRUE)} surviving pairs start in the 40",
         f"In-sample map, 2023–25 rookies: every tracked drill trait against every game trait in seven position groups "
         f"({len(MAP)} pairs with 15+ players). {len(SIG)} survive Benjamini–Hochberg at q < 0.10; {len(ART)} of them "
         f"(WR acceleration, {art.rho:+.2f}) falls to {art.rho_wc:+.2f} with ranks inside each draft class, leaving "
         f"{n_true}, all positive, in {', '.join(sorted(TRUE.grp.unique(), key=GROUPS.index))}; none uses the "
         "all-drill composites. Fixed pairs near zero for safeties, edge rushers' first second and the offensive "
         "line.".replace("-0", "−0"))
fig.subplots_adjust(left=0.135, right=0.985, top=1 - 2.0 / 7.4, bottom=0.03, wspace=0.07, hspace=0.42)
save(fig, "fig7_translation_map.png")

RNG = np.random.default_rng(11)


def fit_predict(tr, te, xs, y):
    X = tr[xs].values.astype(float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    b, *_ = np.linalg.lstsq(np.c_[np.ones(len(tr)), (X - mu) / sd], tr[y].values.astype(float), rcond=None)
    return np.c_[np.ones(len(te)), (te[xs].values.astype(float) - mu) / sd] @ b


def boot90(fn, n, B=2000):
    return np.nanpercentile([fn(RNG.integers(0, n, n)) for _ in range(B)], [5, 95])


fwd, pool = [], []
pairs = [(g_, *PRIMARY[g_], True) for g_ in GROUPS]
pairs += [(r_.grp, r_.drill, r_.game, False) for r_ in MAP[(MAP.q < 0.10) & ~MAP.primary].itertuples()]
for g_, d_, t_, prim in pairs:
    sw = STOPWATCH[d_]
    k = J[J.grp == g_][[d_, t_, sw, "combine_weight", "draft_year"]].dropna()
    tr, te = k[k.draft_year < 2025], k[k.draft_year == 2025]
    if len(tr) < 15 or len(te) < 8:
        continue
    pS = fit_predict(tr, te, [sw, "combine_weight"], t_)
    pF = fit_predict(tr, te, [d_, sw, "combine_weight"], t_)
    y = te[t_].values
    ciF = boot90(lambda i: rho(pF[i], y[i]), len(y))
    ciFS = boot90(lambda i: rho(pF[i], y[i]) - rho(pS[i], y[i]), len(y))
    nul = []
    for _ in range(200):
        trs = tr.copy()
        trs[t_] = RNG.permutation(trs[t_].values)
        nul.append(rho(fit_predict(trs, te, [d_, sw, "combine_weight"], t_), y))
    fwd.append(dict(grp=g_, pair=f"{d_[2:]} -> {t_[2:]}", primary=prim, n=len(te), rS=rho(pS, y), rF=rho(pF, y),
                    loF=ciF[0], hiF=ciF[1], dFS=rho(pF, y) - rho(pS, y), loFS=ciFS[0], hiFS=ciFS[1],
                    null=np.mean(nul)))
    if prim:
        pool.append(pd.DataFrame({"pF": pd.Series(pF).rank(pct=True).values, "pS": pd.Series(pS).rank(pct=True).values,
                                  "y": pd.Series(y).rank(pct=True).values}))
FW = pd.DataFrame(fwd)
print(FW.round(2).to_string(index=False))
PP = pd.concat(pool, ignore_index=True)
rF, rS = rho(PP.pF.values, PP.y.values), rho(PP.pS.values, PP.y.values)
ci = boot90(lambda i: rho(PP.pF.values[i], PP.y.values[i]), len(PP))
ciD = boot90(lambda i: rho(PP.pF.values[i], PP.y.values[i]) - rho(PP.pS.values[i], PP.y.values[i]), len(PP))
print("Result 4")
rep("R4", "2025 rookies pooled", "103", f"{len(PP)}")
rep("R4", "pooled rho, drill + stopwatch + weight", "+0.44", f"{rF:+.2f}")
rep("R4", "its 90% interval", "[+0.28, +0.58]", f"[{ci[0]:+.2f}, {ci[1]:+.2f}]")
rep("R4", "pass rule met (rho >= 0.2, interval > 0)", "yes", "yes" if rF >= 0.2 and ci[0] > 0 else "no")
nulls = FW[FW.primary].null
rep("R4", "shuffled-target fits (per pair, mean of 200)", "+0.00",
    "+0.00" if nulls.abs().max() < 0.03 else f"{nulls.min():+.2f} to {nulls.max():+.2f}")
print(f"  per-pair null means: {nulls.min():+.3f} to {nulls.max():+.3f}")
rep("R4", "pooled rho, stopwatch + weight only", "+0.43", f"{rS:+.2f}")
dd = rF - rS
rep("R4", "gain over the stopwatch", "+0.00", f"{dd:+.2f}" if abs(dd) >= 0.005 else "+0.00")
rep("R4", "its 90% interval", "[−0.09, +0.09]", f"[{ciD[0]:+.2f}, {ciD[1]:+.2f}]".replace("-", "−"))
cb = FW[(FW.grp == "CB") & FW.primary].iloc[0]
rep("R4", "CB v10, F − S", "+0.24 [−0.38, +0.88]",
    f"{cb.dFS:+.2f} [{cb.loFS:+.2f}, {cb.hiFS:+.2f}]".replace("-", "−"))
rep("R4", "CB 2025 players", "13", f"{cb.n}")
ed = FW[(FW.grp == "EDGE") & (FW.pair == "v10_40 -> vmax")].iloc[0]
rep("R4", "EDGE v10 -> top speed, F − S", "+0.29 [−0.02, +0.67]",
    f"{ed.dFS:+.2f} [{ed.loFS:+.2f}, {ed.hiFS:+.2f}]".replace("-", "−"))
rep("R4", "EDGE 2025 players", "14", f"{ed.n}")
edp = FW[(FW.grp == "EDGE") & FW.primary].iloc[0]
rep("R4", "EDGE fixed pair (v10 -> v10), F − S", "+0.06", f"{edp.dFS:+.2f}")

prim_rows = FW[FW.primary]
PAIR_WORDS = {"vmax40 -> vmax": "40-yd top speed → game top speed",
              "v10_40 -> v10": "40-yd speed at 1.0 s → same in games",
              "acc -> amax": "drill acceleration → game peak acceleration"}
POS_WORDS = {"WR": "WR", "TE": "TE", "CB": "CB", "S": "Safety", "EDGE": "Edge", "DT": "DT", "OL": "OL"}
labels = [f"{POS_WORDS[r_.grp]}: {PAIR_WORDS.get(r_.pair, r_.pair)}  (n={r_.n})" for r_ in prim_rows.itertuples()]
labels += [f"All seven pooled  (n={len(PP)})"]
vals = [(r_.rS, r_.rF, r_.loF, r_.hiF) for r_ in prim_rows.itertuples()] + [(rS, rF, ci[0], ci[1])]
fig, ax = plt.subplots(figsize=(FIG_W, 6.2))
ys = np.arange(len(vals))[::-1].astype(float)
ys[-1] -= 0.4
for yy, (s_, f_, lo, hi) in zip(ys, vals):
    ax.plot([lo, hi], [yy, yy], color=BLUE, lw=2)
    ax.plot(f_, yy, "o", ms=9, color=BLUE, mec="white", mew=2, zorder=3)
    ax.plot(s_, yy + 0.24, "D", ms=7, mfc="white", mec=ORANGE, mew=2, zorder=3)
ax.axvline(0, color=GREY, lw=1)
ax.axhline(ys[-1] + 0.7, color=LIGHT, lw=1)
ax.set_yticks(ys)
ax.set_yticklabels(labels)
ax.get_yticklabels()[-1].set_weight("bold")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlim(-1, 1)
ax.set_xlabel("Spearman ρ, predicted vs actual game value (2025 rookies)")
ax.plot([], [], "o", color=BLUE, ms=9, label="tracked drill + stopwatch + weight (90% interval)")
ax.plot([], [], "D", mfc="white", mec=ORANGE, mew=2, ms=7, label="stopwatch + weight only")
ax.set_ylim(ys[-1] - 0.6, ys[0] + 1.7)
ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=1, fontsize=9)
GAIN_TXT = (f"{abs(dd):+.2f}" if abs(dd) < 0.005 else f"{dd:+.2f}") + f" [{ciD[0]:+.2f}, {ciD[1]:+.2f}]".replace("-", "−")
headline(fig, 8, f"Next class: the tracked 40 (ρ {rF:+.2f}) does not yet beat the stopwatch alone ({rS:+.2f})",
         "Fitted on the 2023–24 draft classes only, then scored on the 2025 class the fit never saw. One drill-to-game "
         "pair per position, fixed before the run. Blue: the model with the tracked drill; orange: the same model "
         f"without it. Bars: 90% player bootstrap intervals. Pooled over {len(PP)} rookies: ρ {rF:+.2f} "
         f"[{ci[0]:+.2f}, {ci[1]:+.2f}]; gain over the stopwatch {GAIN_TXT}. Widest single gaps, both crossing zero: "
         f"cornerbacks {cb.dFS:+.2f} [{cb.loFS:+.2f}, {cb.hiFS:+.2f}] on {cb.n} players, and edge rushers on the "
         f"secondary pair 40-yd first second → game top speed {ed.dFS:+.2f} [{ed.loFS:+.2f}, {ed.hiFS:+.2f}] on {ed.n}."
         .replace("-0", "−0"))
save(fig, "fig8_forward_check.png")
lap("Result 4")

# %% [markdown]
# ## 8b. How a team would use it: the player card (Figure 9)
#
# Added 2026-12-07 (drafted in `analysis/fig_player_card_draft.py`). The same fit as the forward check of Result 1
# (section 3): hoop time alone, ridge, fitted on the 2023-24 classes with the 2023-24 shrunken target, gives each 2025
# rookie a get-off expectation ("what a club could have written on draft day"); it is set beside his shrunken game
# get-off. For comparison, the stopwatch drills + draft slot fitted the same way. Only derived per-player values
# (hoop time, expectation, shrunken get-off) are drawn.

# %%
card = pd.DataFrame({"name": pl.display_name.reindex(te_fw).values, "pos": pl.nfl_position.reindex(te_fw).values,
                     "hoop": x_hoop[te_fw].values, "exp": p_h, "exp_base": p_b, "actual": y25}, index=te_fw)
r_card = spearmanr(card.exp, card.actual)[0]
assert len(card) == len(te_fw) and abs(r_card - r_fw) < 1e-12        # the same 41 players and rho as section 3
r_card_b = spearmanr(card.exp_base, card.actual)[0]
span_e, span_a = card.exp.max() - card.exp.min(), card.actual.max() - card.actual.min()
shift = card.actual.mean() - card.exp.mean()
print("Figure 9: player card")
rep("Card", "2025 rookies on the card", "41", f"{len(card)}")
rep("Card", "rho, stopwatch drills + draft slot expectation, 2025", "+0.25", f"{r_card_b:+.2f}")
rep("Card", "span of expectations vs span of players (s)", "0.10 vs 0.29", f"{span_e:.2f} vs {span_a:.2f}")
rep("Card", "class-level shift, actual minus expected (s)", "+0.02", f"{shift:+.2f}")

c = card.sort_values(["exp", "actual"]).reset_index(drop=True)      # quickest expectation at the top
n_c = len(c)
fig, ax = plt.subplots(figsize=(FIG_W, 10.0))
ys = np.arange(n_c)
ax.axvline(0, color=GREY, lw=0.8, zorder=0)
for yy, r_ in zip(ys, c.itertuples()):
    ax.plot([r_.exp, r_.actual], [yy, yy], color="#c3c2bd", lw=1.6, zorder=2, solid_capstyle="round")
ax.scatter(c.exp, ys, s=46, facecolor="white", edgecolor=BLUE, lw=1.8, zorder=3,
           label=f"expected from hoop time (fit on {len(tr_fw)} rookies of 2023–24)")
ax.scatter(c.actual, ys, s=46, color=INK, edgecolor="white", lw=0.6, zorder=4,
           label="actual game get-off (shrunken)")
ax.set_yticks(ys, [f"{r_.name} ({r_.pos})  {r_.hoop:.1f} s" for r_ in c.itertuples()], fontsize=9.3)
ax.tick_params(axis="y", length=0)
ax.set_ylim(n_c - 0.5, -1.0)
lo_, hi_ = min(c.exp.min(), c.actual.min()), max(c.exp.max(), c.actual.max())
ax.set_xlim(lo_ - 0.015, hi_ + 0.015)
ticks = np.arange(np.ceil(lo_ / 0.05) * 0.05, hi_ + 0.015 + 1e-9, 0.05)
ax.set_xticks(ticks, [("0" if abs(v) < 1e-9 else f"{v:+.2f}".replace("-", "−")) for v in ticks])
ax.set_xlabel("game get-off vs position peers (s)   ← quicker off the ball  ·  slower →")
ax.spines["left"].set_visible(False)
ax.legend(frameon=False, fontsize=9.5, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2,
          handletextpad=0.3, columnspacing=1.5)
ax.text(-0.01, 1.0, "2025 rookie (position), hoop time", transform=ax.transAxes, fontsize=9.3, color="#555555",
        ha="right", va="bottom")
headline(fig, 9, "Each rookie's hoop sets a get-off expectation before his first snap",
         f"The {n_c} DL / edge rookies of the 2025 draft, a class the model never saw. Open blue: get-off expected "
         f"from hoop time alone, fitted on the {len(tr_fw)} rookies of 2023–24; black: his game get-off (shrunken, "
         f"vs position peers). The expectation ranks the class at ρ {r_card:+.2f} "
         f"(stopwatch drills + draft slot fitted the same way: {r_card_b:+.2f}). Expectations span {span_e:.2f} s, "
         f"players {span_a:.2f} s: the drill is a prior, not a verdict. The class as a whole sits {shift:+.2f} s "
         "slower than expected (ranks unaffected). After about 50 snaps, his own get-off "
         "says more than the drill. Position averages come from 2023–24, so values sit slightly off Figure 1.".replace("-0", "−0"))
save(fig, "fig9_player_card.png")
lap("Figure 9")

# %% [markdown]
# ## 8c. Does the gap persist?
#
# Added 2026-12-09 (question and pass rule fixed before the run in `analysis/gap_persist.py`). The card is useful only if
# the gap between a player's get-off and his hoop expectation is a stable trait, not noise. For the 2023 and 2024
# classes (20+ plays in each of their first two NFL seasons), the gap in season 1 is compared with the gap in season 2.
# Gap = mean residual of play-level OLS on position + situation (pass play, shotgun, down, yards to go, edge), minus a
# linear fit on hoop time across the period's players. Pass rule: Spearman >= 0.30 with a 90% player-bootstrap
# interval above zero. Beside it: pass plays only, and weeks 1-9 against 10+ of the rookie season (all three classes).

# %%
_gm = pd.read_csv(os.path.join(DATA, "games.csv"), usecols=["game_id", "season", "week"])
gp = pp[pp.nfl_id.isin(hoop.index)].merge(_gm, on="game_id")
gp["nfl_season"] = gp.season - pl.draft_year.reindex(gp.nfl_id).values + 1
gp["dy"] = pl.draft_year.reindex(gp.nfl_id).values


def gp_adjusted(d, min_plays=20):
    X = pd.get_dummies(d[["pos"]].assign(down=d.down.astype(str)), drop_first=True).astype(float)
    X = X.assign(pass_play=d.pass_play, shotgun=d.shotgun, ytg=d.ytg, edge=d.edge, const=1.0)
    res = d.player_get_off.values - X.values @ np.linalg.lstsq(X.values, d.player_get_off.values, rcond=None)[0]
    a = pd.DataFrame({"nfl_id": d.nfl_id.values, "r": res}).groupby("nfl_id").r.agg(["mean", "size"])
    return a[a["size"] >= min_plays]["mean"]


def gp_gap(adj):
    h = hoop.reindex(adj.index).values
    return adj - np.polyval(np.polyfit(h, adj.values, 1), h)


def gp_compare(d1, d2, seed=1209):
    a1, a2 = gp_adjusted(d1), gp_adjusted(d2)
    i = a1.index.intersection(a2.index)
    g1, g2 = gp_gap(a1[i]).values, gp_gap(a2[i]).values
    rng_ = np.random.default_rng(seed)
    bs_ = [rho(g1[j], g2[j]) for j in (rng_.integers(0, len(i), len(i)) for _ in range(4000))]
    return len(i), rho(g1, g2), np.nanpercentile(bs_, [5, 95])


_y = gp[gp.dy.isin([2023, 2024])]
nA, rA, ciA = gp_compare(_y[_y.nfl_season == 1], _y[_y.nfl_season == 2])
_p = _y[_y.pass_play == 1]
nP, rP, ciP = gp_compare(_p[_p.nfl_season == 1], _p[_p.nfl_season == 2])
_r = gp[gp.nfl_season == 1]
nB, rB, ciB = gp_compare(_r[_r.week <= 9], _r[_r.week >= 10])
print("Gap persistence")
rep("Gap", "season 1 vs season 2 gap: players", "55", f"{nA}")
rep("Gap", "season 1 vs season 2 gap: rho", "+0.55", f"{rA:+.2f}")
rep("Gap", "its 90% interval", "[+0.36, +0.71]", f"[{ciA[0]:+.2f}, {ciA[1]:+.2f}]")
rep("Gap", "pass rule met (rho >= 0.30, interval > 0)", "yes", "yes" if rA >= 0.30 and ciA[0] > 0 else "no")
rep("Gap", "pass plays only: rho (players)", "+0.58 (52)", f"{rP:+.2f} ({nP})")
rep("Gap", "rookie season, weeks 1-9 vs 10+: rho (players)", "+0.43 (63)", f"{rB:+.2f} ({nB})")
lap("gap persistence")

# %% [markdown]
# ## 8d. When can a coach read the gap, and does it move pressure?
#
# Added 2026-12-18 (questions and pass rules fixed before the run in `analysis/gap_use.py`). A coach meets the gap week
# by week, so it is tested the way he meets it: a rookie's first 50 get-off plays of his rookie season (game order)
# against the rest of that season. Players qualify with 50+ further get-off plays and 30+ further pass-rush snaps.
# Get-off is the residual of a play-level OLS on position + situation; the expectation is a hoop line fitted leaving the
# player out. Gap = early adjusted mean − expectation.
#
# * T1 (when to read it): Spearman of the early gap with the rest-of-season gap. Pass: >= 0.30, 90% interval above 0.
# * T2 (does it move an outcome): Spearman of the early gap with the rest-of-season pressure surprise (mean residual of
#   a linear probability model of pressure on position + situation + hoop). Pass: <= −0.20, 90% interval below 0.
# * T3 (what the hoop is worth once snaps exist): the empirical-Bayes prior in snaps, σ²_e / τ², toward the position
#   mean against toward the hoop expectation.

# %%
gu = pp_all.dropna(subset=["player_get_off"]).copy()
gu["pos"] = pl.nfl_position.reindex(gu.nfl_id).values
gu = gu[gu.pos.isin(DL_POS) & gu.nfl_id.isin(hoop.index)].merge(_gm, on="game_id")
gu = gu[gu.season == pl.draft_year.reindex(gu.nfl_id).values].copy()          # rookie season
gu["pass_play"] = gu.pass_result.notna().astype(float)
gu["shotgun"] = (gu.offense_formation == "SHOTGUN").astype(float)
gu["ytg"] = gu.yards_to_go.clip(upper=20).astype(float)
gu["edge"] = (gu.lined_up_position == "EDGE").astype(float)
gu["down"] = gu.down.fillna(1).astype(int)
gu["rush"] = gu.blitzing.astype(str).str.upper().isin(["TRUE", "1", "1.0"])
gu["pr"] = (gu.time_to_pressure.notna() | gu.time_to_qb_hurry.notna() | (gu.sack.fillna(0) > 0)).astype(float)
gu = gu.sort_values(["nfl_id", "week", "game_id", "play_id"]).reset_index(drop=True)
gu["k"] = gu.groupby("nfl_id").cumcount()


def gu_design(d, extra):
    X = pd.get_dummies(d[["pos"]].assign(down=d.down.astype(str)), drop_first=True).astype(float)
    X = X.assign(shotgun=d.shotgun, ytg=d.ytg, edge=d.edge, const=1.0)
    for c in extra:
        X[c] = d[c].values
    return X.values


_X = gu_design(gu, ["pass_play"])
gu["res"] = gu.player_get_off.values - _X @ np.linalg.lstsq(_X, gu.player_get_off.values, rcond=None)[0]
gu_full = gu.groupby("nfl_id").res.mean()
_hf = hoop.reindex(gu_full.index)


def gu_expect(ids):
    return pd.Series({i: np.polyval(np.polyfit(_hf.values[gu_full.index != i], gu_full.values[gu_full.index != i], 1),
                                    hoop[i]) for i in ids})


_e = gu[gu.k < 50].groupby("nfl_id").res.agg(["mean", "size"])
_r = gu[gu.k >= 50]
_rm = _r.groupby("nfl_id").res.agg(["mean", "size"])
_rn = _r[_r.rush].groupby("nfl_id").size()
gu_ids = _e.index[_e["size"] == 50].intersection(_rm.index[_rm["size"] >= 50]).intersection(_rn.index[_rn >= 30])
gu_ex = gu_expect(gu_ids)
gu_g1 = (_e.loc[gu_ids, "mean"] - gu_ex).values
gu_g2 = (_rm.loc[gu_ids, "mean"] - gu_ex).values
_rng = np.random.default_rng(1268)
_bs = [rho(gu_g1[j], gu_g2[j]) for j in (_rng.integers(0, len(gu_ids), len(gu_ids)) for _ in range(4000))]
gu_r1, gu_c1 = rho(gu_g1, gu_g2), np.nanpercentile(_bs, [5, 95])

_rr = _r[_r.rush & _r.nfl_id.isin(gu_ids)].copy()
_rr["zh"] = ((hoop - hoop[gu_ids].mean()) / hoop[gu_ids].std()).reindex(_rr.nfl_id).values
_Xp = gu_design(_rr, ["zh"])
_rr["pres"] = _rr.pr.values - _Xp @ np.linalg.lstsq(_Xp, _rr.pr.values, rcond=None)[0]
gu_s = _rr.groupby("nfl_id").pres.mean().reindex(gu_ids).values
_rng = np.random.default_rng(1219)
_bs = [rho(gu_g1[j], gu_s[j]) for j in (_rng.integers(0, len(gu_ids), len(gu_ids)) for _ in range(4000))]
gu_r2, gu_c2 = rho(gu_g1, gu_s), np.nanpercentile(_bs, [5, 95])

_n = gu.groupby("nfl_id").size()
gu_sig2 = gu.groupby("nfl_id").res.var().mean()
gu_tau2 = gu_full.var() - (gu_sig2 / _n).mean()
_ef = gu_expect(gu_full.index)
gu_tau2r = ((gu_full - _ef) ** 2).mean() - (gu_sig2 / _n).mean()
gu_snaps = gu_sig2 / gu_tau2r - gu_sig2 / gu_tau2

print("Gap use")
rep("GapUse", "first 50 snaps vs rest of season: players", "63", f"{len(gu_ids)}")
rep("GapUse", "early gap vs rest-of-season gap: rho", "+0.48", f"{gu_r1:+.2f}")
rep("GapUse", "its 90% interval", "[+0.28, +0.64]", f"[{gu_c1[0]:+.2f}, {gu_c1[1]:+.2f}]")
rep("GapUse", "T1 pass rule met", "yes", "yes" if gu_r1 >= 0.30 and gu_c1[0] > 0 else "no")
rep("GapUse", "early gap vs later pressure surprise: rho", "+0.01", f"{gu_r2:+.2f}")
rep("GapUse", "its 90% interval", "[−0.22, +0.24]", f"[{gu_c2[0]:+.2f}, {gu_c2[1]:+.2f}]".replace("-", "−"))
rep("GapUse", "T2 pass rule met", "no", "yes" if gu_r2 <= -0.20 and gu_c2[1] < 0 else "no")
rep("GapUse", "prior worth in snaps: position mean / hoop", "19 / 20", f"{gu_sig2 / gu_tau2:.0f} / {gu_sig2 / gu_tau2r:.0f}")
rep("GapUse", "snaps the hoop adds once the season starts", "about one", "about one" if 0.5 <= gu_snaps < 1.5 else f"{gu_snaps:.1f}")
lap("gap use")

# %% [markdown]
# ## 9. Every number in one table
#
# `writeup` is the value as printed in the write-up; `notebook` is the value computed above, rounded the same way.

# %%
RT = pd.DataFrame(RESULTS)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)
print(RT.to_string(index=False))
RT.to_csv(os.path.join(OUT, "numbers.csv"), index=False)
with open(os.path.join(OUT, "captions.txt"), "w") as f_:
    f_.write("\n".join(sorted(CAPTIONS, key=lambda c: int(c.split(".")[0].split()[1]))))
print(f"\n{int(RT.match.sum())} of {len(RT)} numbers match the write-up.  Total run time {time.time() - T0:.0f} s.")
