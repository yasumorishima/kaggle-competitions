# Fresh-text audit of typographic zero cells (kaggle-notes #26, 12-08).
# Question: a "marker -> not model m" mask is safe only if model m never writes the marker. Train has 150 passages per model,
# so a zero there is weak. Pool rows added after 11-25 (Open Pool v22 rows 238,750+, 109k, mostly Claude / GPT / GLM-flash)
# were seen by no public reader and by no mask miner. Here: per marker x model counts on train, on pool v19 (rows < 238,750)
# and on the fresh rows; a cell is kept only if it is zero on train (and out of fold), and its fresh violation rate is < 0.5 %.
#   python3 -I fresh_mask_audit.py TRAIN_CSV POOL_V22_PARQUET OUT_DIR
import sys, re, json, numpy as np, pandas as pd

TRAIN, POOL, OUT = sys.argv[1:4]
MARKERS = {
    "curly_sq": lambda t: ("’" in t) or ("‘" in t),
    "curly_dq": lambda t: ("“" in t) or ("”" in t),
    "straight_sq": lambda t: "'" in t,
    "straight_dq": lambda t: '"' in t,
    "straight_any": lambda t: ("'" in t) or ('"' in t),
    "em": lambda t: "—" in t,
    "em_spaced": lambda t: " — " in t,
    "em_tight": lambda t: re.search(r"\w—\w", t) is not None,
    "en": lambda t: "–" in t,
    "en_spaced": lambda t: " – " in t,
    "en_range": lambda t: re.search(r"\d–\d", t) is not None,
    "hyphen_spaced": lambda t: " - " in t,
    "dbl_hyphen": lambda t: "--" in t,
    "ellipsis_char": lambda t: "…" in t,
    "three_dots": lambda t: "..." in t,
    "nbsp": lambda t: " " in t,
    "nnbsp": lambda t: " " in t,
    "thin_space": lambda t: (" " in t) or (" " in t),
    "zwsp": lambda t: ("​" in t) or ("‍" in t),
    "times": lambda t: "×" in t,
    "arrow": lambda t: any(c in t for c in "→←↔"),
    "minus_sign": lambda t: "−" in t,
    "degree": lambda t: "°" in t,
    "accented": lambda t: re.search(r"[À-ſ]", t) is not None,
    "non_latin": lambda t: re.search(r"[Ͱ-ϿЀ-ӿ一-鿿]", t) is not None,
    "semicolon": lambda t: ";" in t,
    "exclam": lambda t: "!" in t,
    "question": lambda t: "?" in t,
    "paren": lambda t: "(" in t,
    "bracket": lambda t: "[" in t,
    "colon": lambda t: ":" in t,
    "percent": lambda t: "%" in t,
    "asterisk": lambda t: "*" in t,
    "bold_md": lambda t: "**" in t,
    "hash": lambda t: "#" in t,
    "newline": lambda t: "\n" in t,
    "slash": lambda t: "/" in t,
    "ampersand": lambda t: "&" in t,
    "eg_ie": lambda t: re.search(r"\b(e\.g\.|i\.e\.)", t) is not None,
    "eg_ie_comma": lambda t: re.search(r"\b(e\.g\.|i\.e\.),", t) is not None,
    "double_space": lambda t: "  " in t,
    "trailing_space": lambda t: t != t.rstrip(" "),
    "lead_space": lambda t: t != t.lstrip(" "),
    "no_final_period": lambda t: not t.rstrip().endswith((".", "!", "?", "”", '"', ")")),
    "space_before_punct": lambda t: re.search(r"\w [,.;:!?](\s|$)", t) is not None,
    "digit_comma": lambda t: re.search(r"\d,\d{3}", t) is not None,
    "british_ise": lambda t: re.search(r"\b\w+(ise|ised|ising|isation)\b", t) is not None and re.search(r"\b(colour|favour|behaviour|organis|recognis|realis|centre|metre|analys)", t) is not None,
    "american_or": lambda t: re.search(r"\b(color|favor|behavior|organiz|recogniz|realiz|center)\w*", t) is not None,
}
NAMES = list(MARKERS)

def mat(texts):
    texts = ["" if not isinstance(t, str) else t for t in texts]
    return np.array([[MARKERS[k](t) for k in NAMES] for t in texts], dtype=bool)

tr = pd.read_csv(TRAIN)
pool = pd.read_parquet(POOL, columns=["text", "model", "source_dataset", "max_cos_train"])
old, new = pool.iloc[:238750], pool.iloc[238750:]
cls = sorted(tr.model.unique())
Mtr = mat(tr.text.values); Mnew = mat(new.text.values)
rng = np.random.RandomState(0)
oidx = np.concatenate([rng.choice(np.where(old.model.values == c)[0], min(3000, int((old.model.values == c).sum())), replace=False) for c in cls])
Mold = mat(old.text.values[oidx]); yold = old.model.values[oidx]
ytr = tr.model.values; ynew = new.model.values

rows = []
for j, k in enumerate(NAMES):
    for c in cls:
        a = Mtr[ytr == c, j]; b = Mold[yold == c, j]; f = Mnew[ynew == c, j]
        rows.append(dict(marker=k, model=c, tr_n=int(a.sum()), tr_N=len(a), tr_rate=a.mean(),
                         v19_n=int(b.sum()), v19_N=len(b), v19_rate=b.mean() if len(b) else np.nan,
                         fresh_n=int(f.sum()), fresh_N=len(f), fresh_rate=f.mean() if len(f) else np.nan,
                         marker_tr_total=int(Mtr[:, j].sum())))
R = pd.DataFrame(rows)
R.to_csv(f"{OUT}/cells.csv", index=False)

# prompt-grouped out-of-fold zero check on train (mine on 4/5 prompts, count violations on 1/5; 20 x 5 folds)
pids = tr.prompt_id.values; up = np.unique(pids)
oof_viol = {}
for rep in range(20):
    perm = np.random.RandomState(rep).permutation(up); folds = np.array_split(perm, 5)
    for f in folds:
        te_m = np.isin(pids, f)
        for j, k in enumerate(NAMES):
            for c in cls:
                trm = (~te_m) & (ytr == c)
                if Mtr[trm, j].sum() == 0 and Mtr[~te_m, j].sum() >= 40:
                    v = int(Mtr[te_m & (ytr == c), j].sum())
                    oof_viol.setdefault((k, c), []).append(v)
R["oof_folds"] = [len(oof_viol.get((r.marker, r.model), [])) for r in R.itertuples()]
R["oof_viol"] = [int(np.sum(oof_viol.get((r.marker, r.model), [0]))) for r in R.itertuples()]
zero = R[(R.tr_n == 0) & (R.marker_tr_total >= 40)].copy()
zero = zero.sort_values(["marker", "model"])
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
with open(f"{OUT}/zero_cells.txt", "w") as fh:
    fh.write(zero[["marker", "model", "marker_tr_total", "tr_n", "oof_folds", "oof_viol", "v19_n", "v19_N", "v19_rate", "fresh_n", "fresh_N", "fresh_rate"]].to_string(index=False))
print(open(f"{OUT}/zero_cells.txt").read())
