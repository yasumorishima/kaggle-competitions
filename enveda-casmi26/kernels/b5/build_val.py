"""Paired validation kernel for b5 tier parts (own-pc etc.): never a submission.

    python enveda-casmi26/kernels/b5/build.py "exp50_0.2+tp0.7_0.5+pc2.4.6.8.10+el0.5+ef"
    python enveda-casmi26/kernels/b5/build_val.py NAME

Reads the b5 main.py just built (it must have tier slots on, so the tier window is scored) and writes
kernels/b5v/main.py + kernel-metadata.json (yasunorim/casmi26-b5v-NAME, CPU). The fake test is
  * e180: VAL_N molecules of aryanawasthiteykik/casmi26-e180-not-in-train (Enveda-180 timsTOF spectra of
    structures not in train.parquet; CC BY 4.0), seed VAL_SEED, up to 3 spectra each, the hidden test's 10 adducts;
  * c4: the enveda-np-examples molecules of train.parquet (natural products), up to 3 spectra each, with every
    spectrum of their structures taken out of the library and the analog index (structure stays in the pool).
For each molecule the b5 ranking (gate + analog + fp2 + tp) is the base arm; the arms put the top tier candidates
(ordered by fp2 alone "F" or analog + 0.2 exp(fp2) "A") at fixed slots when the best library match is below L.
Writes val_ranks.csv (rank of the held-out structure per arm, 99 = not in the top 25) and val_summary.json
(MRR@25 per class and arm, paired difference vs base with a bootstrap 95% interval, molecules changed).
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1]
src = open(os.path.join(HERE, "main.py"), encoding="utf-8").read()
assert "EN_SLOTS = []" not in src, "build main.py with tier slots on first"

HEAD = r'''

# ==== validation (b5/build_val.py): fake test from held-out molecules, never a submission ====
VAL_N, VAL_SEED = 400, 0
VAL_ROWS = []
VAL_TADD = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
            "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]
VAL_SLOTS = {"s2-10": [2, 4, 6, 8, 10], "s21-25": [21, 22, 23, 24, 25]}


def make_val():
    tp = COMP + "/train.parquet"
    am = pd.read_parquet(tp, columns=["adduct", "ionization_mode"])
    amode = am.groupby("adduct").ionization_mode.agg(lambda x: x.value_counts().index[0]).to_dict()
    del am
    rows, truth = [], {}
    npx = pq.read_table(tp, columns=["inchikey14", "precursor_mz", "adduct", "ionization_mode", "ms2_mzs",
                                     "ms2_normalized_intensities"],
                        filters=[("ingest_lib", "=", "enveda-np-examples")]).to_pandas()
    npx = npx[npx.adduct.isin(VAL_TADD)].sample(frac=1.0, random_state=VAL_SEED).groupby("inchikey14", sort=True).head(3)
    strip = set(npx.inchikey14)
    for i, (k, g) in enumerate(npx.groupby("inchikey14", sort=True)):
        mid = f"v_c4_{i:04d}"
        truth[mid] = (k, "c4")
        for _, r in g.iterrows():
            rows.append((mid, float(r.precursor_mz), r.adduct, r.ionization_mode, list(r.ms2_mzs),
                         list(r.ms2_normalized_intensities)))
    ho = pd.read_parquet(sorted(glob.glob("/kaggle/input/**/e180_not_in_train.parquet", recursive=True), key=len)[0])
    ho = ho[ho.adduct.isin(VAL_TADD) & ho.adduct.isin(set(amode))]
    rs = np.random.RandomState(VAL_SEED)
    mols = sorted(rs.choice(sorted(ho.ik14.unique()), VAL_N, replace=False))
    ho = ho[ho.ik14.isin(set(mols))].sample(frac=1.0, random_state=VAL_SEED).groupby("ik14", sort=True).head(3)
    for i, (k, g) in enumerate(ho.groupby("ik14", sort=True)):
        mid = f"v_e180_{i:04d}"
        truth[mid] = (k, "e180")
        for _, r in g.iterrows():
            rows.append((mid, float(r.precursor_mz), r.adduct, amode[r.adduct], list(map(float, r.mzs)),
                         list(map(float, r.intensities))))
    test = pd.DataFrame(rows, columns=["molecule_id", "precursor_mz", "adduct", "ionization_mode", "ms2_mzs",
                                       "ms2_normalized_intensities"])
    log("VAL fake test", test.molecule_id.nunique(), "molecules", len(test), "spectra; c4 stripped structures", len(strip))
    return test, truth, strip


def val_report():
    v = pd.DataFrame(VAL_ROWS)
    v.to_csv("val_ranks.csv", index=False)
    arms = [c for c in v.columns if c == "base" or c.startswith("pc")]
    rr = lambda x: np.where(x <= 25, 1.0 / x, 0.0)  # noqa: E731
    out = {}
    rs = np.random.RandomState(1)
    for cls, g in list(v.groupby("cls")) + [("all", v)]:
        b = rr(g.base.values)
        o = {"n": len(g), "in_pool": float(g.in_pool.mean()), "in_tier": float(g.get("in_tier", pd.Series([False])).fillna(False).mean()),
             "libmax_lt_0.5": float((g.libmax < 0.5).mean()), "base": round(float(b.mean()), 4)}
        for a in arms[1:]:
            if a not in g:
                continue
            x = rr(g[a].fillna(g.base).values)
            d = x - b
            bs = [d[rs.randint(len(d), size=len(d))].mean() for _ in range(2000)]
            o[a] = {"mrr": round(float(x.mean()), 4), "diff": round(float(d.mean()), 4),
                    "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                    "up": int((d > 0).sum()), "down": int((d < 0).sum()),
                    "top1_up": int(((g[a].fillna(g.base) == 1) & (g.base != 1)).sum()),
                    "top1_down": int(((g[a].fillna(g.base) != 1) & (g.base == 1)).sum())}
        out[cls] = o
    json.dump(out, open("val_summary.json", "w"), indent=1)
    log("VAL summary", json.dumps(out))
'''
anchor = "\n\ndef main():"
assert src.count(anchor) == 1
src = src.replace(anchor, HEAD + anchor, 1)


def rep(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new, 1)


rep('    test = pd.read_parquet(COMP + "/test.parquet")\n', '    test, VAL_TRUTH, VAL_STRIP = make_val()\n')
rep('    lib_rows = meta.row.values[meta.inchikey14.isin(need).values]\n',
    '    lib_rows = meta.row.values[meta.inchikey14.isin(need).values & ~meta.inchikey14.isin(VAL_STRIP).values]\n')
rep('    m2 = meta.copy()\n', '    m2 = meta[~meta.inchikey14.isin(VAL_STRIP)].copy()\n')
rep('        etop = []\n', '        etop = []\n        _vs = None\n')
rep('                    epred[[f is None for f in efp]] = -1e9\n',
    '                    _vs = (list(ek), np.sort(EM, 0)[-TOP_K:].sum(0), ell, np.array([f is None for f in efp]))\n'
    '                    epred[[f is None for f in efp]] = -1e9\n')
rep('        ranked = sorted(cands, key=lambda c: -score[c])[:25]\n', '''        ranked = sorted(cands, key=lambda c: -score[c])[:25]
        _tik, _cls = VAL_TRUTH[mid]
        _lm = max([lib[c] for c in cands], default=0.0)
        _rk = lambda lst: lst.index(_tik) + 1 if _tik in lst else 99  # noqa: E731
        _row = dict(molecule_id=mid, cls=_cls, libmax=_lm, in_pool=_tik in set(cands), base=_rk(list(ranked)))
        if _vs is not None:
            _ek, _ea, _el, _bad = _vs
            _row["in_tier"], _row["n_tier"] = _tik in set(_ek), len(_ek)
            for _on, _ov in (("F", _el + 1e-3 * _ea), ("A", _ea + 0.2 * np.exp((_el - _el.max()) / 50.0))):
                _ord = [_ek[i] for i in np.argsort(-np.where(_bad, -1e9, _ov), kind="stable")]
                _row["tier_rank_" + _on] = _ord.index(_tik) + 1 if _tik in _ord else -1
                for _L in (0.5, 0.8):
                    for _sn, _sl in VAL_SLOTS.items():
                        _lst = list(ranked)
                        if _lm < min(_L, LIB_GATE):
                            for _r, _k in zip(_sl, _ord[:len(_sl)]):
                                _lst.insert(_r - 1, _k)
                        _row[f"pc{_on}_L{_L}_{_sn}"] = _rk(_lst[:25])
        VAL_ROWS.append(_row)
''')
rep('    log("wrote", len(sub), "rows")\n', '    log("wrote", len(sub), "rows")\n    val_report()\n')
rep('"""CASMI26 B5', '"""VALIDATION (b5/build_val.py, never a submission). CASMI26 B5')

D = os.path.join(HERE, "..", "b5v")
os.makedirs(D, exist_ok=True)
open(os.path.join(D, "main.py"), "w", encoding="utf-8").write(src)
meta = json.load(open(os.path.join(HERE, "kernel-metadata.json")))
meta["id"] = "yasunorim/casmi26-b5v-" + name
meta["title"] = "casmi26 b5v " + name
meta["dataset_sources"] = list(meta["dataset_sources"]) + ["aryanawasthiteykik/casmi26-e180-not-in-train"]
json.dump(meta, open(os.path.join(D, "kernel-metadata.json"), "w"), indent=2)
print("wrote", D, meta["id"])
