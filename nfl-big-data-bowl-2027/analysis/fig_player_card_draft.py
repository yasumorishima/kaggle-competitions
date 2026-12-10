"""DRAFT figure (2026-12-07): the player card, expected vs actual get-off for the 2025 class.

Superseded the same day: the figure now lives in the public notebook (`notebook/bdb27_public.py`, section 8b,
`fig9_player_card.png`, Figure 9 of the write-up), which is the single source of figures. Kept as the exploratory
script (it also prints the "thirds" diagnostics that were left out of the figure). Same computation as the notebook's forward check of Result 1
(`notebook/bdb27_public.py`, section 3, "Forward check"): the hoop-only ridge model and the shrunken get-off target are
fitted on the 2023-24 classes only, then each 2025 rookie gets an expectation from his hoop time alone ("what a club
could have written on draft day") and is compared with his shrunken game get-off.

Run where the competition files are:  python analysis/fig_player_card_draft.py [DATA_DIR]
(DATA_DIR defaults to BDB_DATA or /home/user/bdbdata/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027; on Kaggle,
/kaggle/input/nfl-big-data-bowl-2027). Writes figs/draft_fig7_player_card.png and prints the numbers the caption uses.
Only derived values (a hoop time, a prediction and a shrunken mean per player) reach the figure; no competition file
is copied into the repository.
"""
import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "..", "figs")
cands = [sys.argv[1] if len(sys.argv) > 1 else None, os.environ.get("BDB_DATA"),
         "/home/user/bdbdata/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027", "/kaggle/input/nfl-big-data-bowl-2027"]
DATA = next(c for c in cands if c and os.path.exists(os.path.join(c, "players.csv")))
HZ = 10
DL_POS = ["DE", "DT", "NT", "OLB"]
STOPWATCH8 = ["forty", "ten_yd_split", "three_cone", "short_shuttle", "vertical", "broad_jump", "combine_height",
              "combine_weight"]
BASE9 = STOPWATCH8 + ["draft_overall_pick"]

# house style of the notebook (blue = tracked drill, orange = stopwatch; 10 in wide at 150 dpi)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "white", "savefig.facecolor": "white"})
BLUE, ORANGE, GREY, INK, LIGHT = "#2a78d6", "#eb6834", "#8a8984", "#222222", "#e6e5e1"
FIG_W, DPI = 10.0, 150

# ---- the same inputs as the notebook, sections 0-1 --------------------------------------------------------------
pl = pd.read_csv(os.path.join(DATA, "players.csv")).set_index("nfl_id")
cr = pd.read_csv(os.path.join(DATA, "combine_results.csv")).drop_duplicates("nfl_id").set_index("nfl_id")
base = cr[STOPWATCH8].join(pl.draft_overall_pick)
ct = pd.read_csv(os.path.join(DATA, "combine_tracking.csv"),
                 usecols=["event_id", "nfl_id", "entity_type", "time", "drill_name", "attempt", "x", "y"])
ct = ct[(ct.entity_type == "PLAYER") & (ct.drill_name == "RUN_THE_HOOP_DRILL")]
rows = []
for (pid, eid, att), g in ct.groupby(["nfl_id", "event_id", "attempt"]):
    g = g.sort_values("time")
    sp = np.hypot(np.gradient(g.x.values), np.gradient(g.y.values)) * HZ
    mv = np.nonzero(sp > 0.5)[0]
    if len(mv) >= 5:
        rows.append(dict(nfl_id=pid, dur=(mv[-1] - mv[0]) / HZ))
hoop = pd.DataFrame(rows).groupby("nfl_id").dur.min().rename("hoop_dur")

pp = pd.read_csv(os.path.join(DATA, "player_play.csv"), usecols=["nfl_id", "player_get_off"]).dropna()
pp["pos"] = pl.nfl_position.reindex(pp.nfl_id).values
pp = pp[pp.pos.isin(DL_POS)].copy()
n_plays = pp.groupby("nfl_id").size()
ids = n_plays.index[n_plays >= 5].intersection(hoop.index).intersection(base.index)
yr = pl.draft_year.reindex(ids)

# ---- forward check of Result 1 (notebook section 3), unchanged -------------------------------------------------
pp["year"] = pl.draft_year.reindex(pp.nfl_id).values
tr = pp[pp.year < 2025]
m_tr = smf.mixedlm("player_get_off ~ C(pos)", tr, groups=tr["nfl_id"]).fit(reml=True, method=["bfgs", "powell"])
t2, s2 = float(m_tr.cov_re.iloc[0, 0]), float(m_tr.scale)
pe = {p: m_tr.fe_params["Intercept"] + m_tr.fe_params.get(f"C(pos)[T.{p}]", 0.0) for p in DL_POS}
ag = pp.assign(res=pp.player_get_off - pp.pos.map(pe)).groupby("nfl_id").res.agg(["mean", "size"])
y_fw = (t2 / (t2 + s2 / ag["size"]) * ag["mean"]).reindex(ids)
tr_fw, te_fw = ids[(yr < 2025).values], ids[(yr == 2025).values]


def ridge_fit(Xtr, ytr, Xte):
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20)))
    return m.fit(Xtr, ytr).predict(Xte)


Xh = hoop.reindex(ids).to_frame()
Xb = base.reindex(ids)[BASE9]
card = pd.DataFrame(index=te_fw)
card["name"] = pl.display_name.reindex(te_fw)
card["pos"] = pl.nfl_position.reindex(te_fw)
card["hoop"] = Xh.loc[te_fw, "hoop_dur"]
card["exp_hoop"] = ridge_fit(Xh.loc[tr_fw], y_fw[tr_fw], Xh.loc[te_fw])
card["exp_base"] = ridge_fit(Xb.loc[tr_fw], y_fw[tr_fw], Xb.loc[te_fw])
card["actual"] = y_fw[te_fw]
card["plays"] = n_plays.reindex(te_fw)
card["gap"] = card.actual - card.exp_hoop          # > 0: slower in games than the drill said
r_fw = spearmanr(card.exp_hoop, card.actual)[0]
assert len(card) == 41 and abs(r_fw - 0.38) < 0.005, (len(card), r_fw)   # the notebook's 41 players, rho +0.38

# diagnostics only (not drawn): thirds of the class by hoop time, two cut rules, to see how stable a "thirds" summary is
_h = card.hoop.sort_values()
_cum = _h.groupby(_h).size().cumsum()                         # players at or below each distinct hoop time
_cuts = [_cum.index[np.argmin(abs(_cum.values - len(card) * f))] for f in (1 / 3, 2 / 3)]
card["third_ties"] = np.select([card.hoop <= _cuts[0], card.hoop <= _cuts[1]], ["1 quickest", "2 middle"], "3 slowest")
card["third_qcut"] = pd.qcut(card.exp_hoop, 3, labels=["1 quickest", "2 middle", "3 slowest"])
SEC = 0.05
r_base = spearmanr(card.exp_base, card.actual)[0]
print(f"2025 players {len(card)}; rho(hoop expected, actual) {r_fw:+.2f}; rho(stopwatch+slot expected, actual) "
      f"{r_base:+.2f}")
print(f"SD expected {card.exp_hoop.std():.3f} s, SD actual {card.actual.std():.3f} s, SD gap {card.gap.std():.3f} s")
for col in ("third_ties", "third_qcut"):
    print(col, card.groupby(col, observed=True).actual.agg(["size", "mean"]).round(3).to_dict("index"))
print(f"gap beyond ±{SEC} s: slower {int((card.gap > SEC).sum())}, quicker {int((card.gap < -SEC).sum())}")
print(card.sort_values("exp_hoop").round(3).to_string())

# ---- the figure -----------------------------------------------------------------------------------------------
c = card.sort_values(["exp_hoop", "actual"]).reset_index()     # quickest expectation at the top
n = len(c)
fig, ax = plt.subplots(figsize=(FIG_W, 10.0))
ys = np.arange(n)
ax.axvline(0, color=GREY, lw=0.8, zorder=0)
for y, r in zip(ys, c.itertuples()):
    ax.plot([r.exp_hoop, r.actual], [y, y], color="#c3c2bd", lw=1.6, zorder=2, solid_capstyle="round")
ax.scatter(c.exp_hoop, ys, s=46, facecolor="white", edgecolor=BLUE, lw=1.8, zorder=3,
           label="expected from hoop time (fit on 2023–24)")
ax.scatter(c.actual, ys, s=46, color=INK, edgecolor="white", lw=0.6, zorder=4,
           label="actual game get-off (shrunken)")
ax.set_yticks(ys, [f"{r.name} ({r.pos})  {r.hoop:.1f} s" for r in c.itertuples()], fontsize=9.3)
ax.tick_params(axis="y", length=0)
ax.set_ylim(n - 0.5, -1.0)
ax.set_xlim(-0.125, 0.2)
ax.set_xticks([-0.10, -0.05, 0, 0.05, 0.10, 0.15])
ax.set_xticklabels([f"{v:+.2f}".replace("-", "−").replace("+0.00", "0") for v in ax.get_xticks()])
ax.set_xlabel("get-off vs position peers (s)   ← quicker off the ball      slower →")
ax.spines["left"].set_visible(False)
ax.legend(frameon=False, fontsize=9.5, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, borderaxespad=0.2,
          handletextpad=0.3, columnspacing=1.5)
ax.text(-0.13, -0.85, "2025 rookie (position), hoop time", fontsize=9.3, color="#555555", ha="right", va="bottom")

import textwrap  # noqa: E402
claim = "Figure 7. Each rookie's hoop sets a get-off expectation; the gap is the coaching question"
sub = (f"The {n} DL / edge rookies of the 2025 draft, a class the model never saw. Open blue: get-off expected from "
       f"hoop time alone, fitted on the {len(tr_fw)} rookies of 2023–24; black: his game get-off (shrunken, vs "
       f"position peers). Rows sorted by expectation. The expectation ranks the class at ρ {r_fw:+.2f} "
       f"(stopwatch drills + draft slot fitted the same way: {r_base:+.2f}). Expectations span "
       f"{card.exp_hoop.max() - card.exp_hoop.min():.2f} s, players {card.actual.max() - card.actual.min():.2f} s: "
       f"the drill is a prior, not a verdict. The class as a whole sits {card.actual.mean() - card.exp_hoop.mean():+.2f} s "
       "slower than expected (a class-level shift; ranks are unaffected). A long bar that persists inside the same situations points to "
       "technique or assignment.")
lines = textwrap.wrap(sub, width=int(FIG_W * 13.5))
h_in = fig.get_size_inches()[1]
t_in = 0.12 + 0.30 + 0.19 * len(lines) + 0.12
fig.tight_layout(rect=(0, 0, 1, 1 - t_in / h_in))
fig.text(0.012, 1 - 0.10 / h_in, claim, ha="left", va="top", fontsize=13, weight="bold", color=INK)
fig.text(0.012, 1 - 0.44 / h_in, "\n".join(lines), ha="left", va="top", fontsize=9.5, color="#555555",
         linespacing=1.35)
out = os.path.join(FIGS, "draft_fig7_player_card.png")
fig.savefig(out, dpi=DPI)
print("wrote", os.path.abspath(out))
