"""Paired validation of the b5x bundle (never a submission): b5x_val.py next to this file, run locally or as a kernel.

    python enveda-casmi26/kernels/b5x/build.py
    python enveda-casmi26/kernels/b5x/build_val.py            # writes kernels/b5x/b5x_val.py

The fake test is the same as kernels/b5/build_val.py (b5v): 400 e180-not-in-train molecules (aryanawasthiteykik,
CC BY 4.0; Enveda-180 timsTOF spectra of structures not in train.parquet) + the 250 enveda-np-examples molecules with
their spectra taken out of the library, the analog index and the ae analog library. Arms on the same molecules:
base (b5), F, N, AE, F+N, F+N+AE, F+AE (the default bundle). Writes b5x_val_ranks.csv and b5x_val_summary.json (MRR@25 per class, paired
difference vs base with a bootstrap 95% interval, molecules up / down, top-1 up / down).
Local paths: CASMI_COMP (train/test parquet), CASMI_COCO, CASMI_INPUT (root searched for fp2.pt and
e180_not_in_train.parquet; default /kaggle/input), B5X_VAL_N (e180 molecules, default 400).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "main.py"), encoding="utf-8").read()
b5v = open(os.path.join(HERE, "..", "b5", "build_val.py"), encoding="utf-8").read()
# make_val() of b5/build_val.py, verbatim (between its HEAD markers)
mv = b5v[b5v.index("def make_val():"):b5v.index("def val_report():")]
mv = mv.replace('glob.glob("/kaggle/input/**/e180_not_in_train.parquet"', 'glob.glob(B5X_INPUT + "/**/e180_not_in_train.parquet"')


def rep(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new, 1)


rep('FP2_WEIGHTS = sorted(glob.glob("/kaggle/input/**/fp2.pt", recursive=True),',
    'B5X_INPUT = os.environ.get("CASMI_INPUT", "/kaggle/input")\n'
    'FP2_WEIGHTS = sorted(glob.glob(B5X_INPUT + "/**/fp2.pt", recursive=True),')

HEAD = r'''

# ==== validation (b5x/build_val.py): fake test from held-out molecules, never a submission ====
VAL_N, VAL_SEED = int(os.environ.get("B5X_VAL_N", "400")), 0
VAL_TADD = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
            "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]
VAL = {}
B5X_S2K = {}


''' + mv + r'''

def val_bundle():
    import lightgbm as _lgb
    test, truth, strip = VAL["test"], VAL["truth"], VAL["strip"]
    sub = pd.read_csv("submission.csv", dtype=str, keep_default_na=False)
    base = {str(m): [x for x in s.split(";") if x] for m, s in zip(sub.molecule_id, sub.smiles)}
    model_txt = b5x_write_mods()
    frs, nls, aes = b5x_spectra(test)
    arms = {"base": base}
    arms["F"] = b5x_frag(base, frs, B5X_INFO)
    arms["N"] = b5x_nl(base, nls, B5X_INFO)
    arms["FN"] = b5x_nl(arms["F"], nls, B5X_INFO)
    lib = b5x_ae_library(COMP + "/train.parquet", strip)
    arms["AE"], ins = b5x_ae(base, aes, frs, B5X_INFO, lib, _lgb.Booster(model_str=model_txt))
    fnae = {}
    for m, l in arms["FN"].items():
        if m in ins:
            r, s, _ = ins[m]
            l = ([s] + [x for x in l if x != s]) if r == 1 else ([l[0], s] + [x for x in l[1:] if x != s])
        fnae[m] = l[:25]
    arms["FNAE"] = fnae
    arms["FAE"] = {m: (([ins[m][1]] + [x for x in l if x != ins[m][1]]) if ins[m][0] == 1 else
                       ([l[0], ins[m][1]] + [x for x in l[1:] if x != ins[m][1]]))[:25] if m in ins else l
                   for m, l in arms["F"].items()}
    rows = []
    for m in base:
        k, cls = truth[m]
        row = dict(molecule_id=m, cls=cls, libmax=B5X_INFO.get(m, (0.0,))[0], in_pool=k in B5X_INFO.get(m, (0.0, set()))[1],
                   ae=ins.get(m, (0,))[0], ae_hit=bool(m in ins and b5x_key14(ins[m][1]) == k))
        for a, L in arms.items():
            keys = [B5X_S2K.get(s) or b5x_key14(s) for s in L[m]]
            row[a] = keys.index(k) + 1 if k in keys else 99
        rows.append(row)
    v = pd.DataFrame(rows)
    v.to_csv("b5x_val_ranks.csv", index=False)
    rr = lambda x: np.where(x <= 25, 1.0 / x, 0.0)  # noqa: E731
    out, rs = {"stats": B5X_STATS}, np.random.RandomState(1)
    for cls, g in list(v.groupby("cls")) + [("all", v)]:
        b = rr(g.base.values)
        o = {"n": len(g), "in_pool": float(g.in_pool.mean()), "lib_below_gate": int((g.libmax < LIB_GATE).sum()),
             "ae_inserted": int((g.ae > 0).sum()), "ae_hit": int(g.ae_hit.sum()), "base": round(float(b.mean()), 4)}
        for a in [x for x in arms if x != "base"]:
            x = rr(g[a].values)
            d = x - b
            bs = [d[rs.randint(len(d), size=len(d))].mean() for _ in range(2000)]
            o[a] = {"mrr": round(float(x.mean()), 4), "diff": round(float(d.mean()), 4),
                    "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                    "up": int((d > 0).sum()), "down": int((d < 0).sum()),
                    "top1_up": int(((g[a] == 1) & (g.base != 1)).sum()), "top1_down": int(((g[a] != 1) & (g.base == 1)).sum())}
        out[cls] = o
    json.dump(out, open("b5x_val_summary.json", "w"), indent=1)
    log("VAL summary", json.dumps(out))
'''
anchor = "\n\ndef main():"
assert src.count(anchor) == 1
src = src.replace(anchor, HEAD + anchor, 1)
rep('    test = pd.read_parquet(COMP + "/test.parquet")\n    log("train"',
    '    test, VAL_TRUTH, VAL_STRIP = make_val()\n    VAL.update(test=test, truth=VAL_TRUTH, strip=VAL_STRIP)\n    log("train"')
rep('    lib_rows = meta.row.values[meta.inchikey14.isin(need).values]\n',
    '    lib_rows = meta.row.values[meta.inchikey14.isin(need).values & ~meta.inchikey14.isin(VAL_STRIP).values]\n')
rep('    m2 = meta.copy()\n', '    m2 = meta[~meta.inchikey14.isin(VAL_STRIP)].copy()\n')
rep("        smiles = [smi[c] for c in ranked if isinstance(smi.get(c), str)]\n",
    "        smiles = [smi[c] for c in ranked if isinstance(smi.get(c), str)]\n"
    "        B5X_S2K.update({smi[c]: c for c in ranked if isinstance(smi.get(c), str)})\n")
rep("    if B5X_PARTS:\n        b5x_bundle()\n", "    val_bundle()\n")
rep('"""CASMI26 B5X', '"""VALIDATION (b5x/build_val.py, never a submission). CASMI26 B5X')
open(os.path.join(HERE, "b5x_val.py"), "w", encoding="utf-8").write(src)
print("wrote", os.path.join(HERE, "b5x_val.py"), len(src))
