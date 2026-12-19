"""Paired validation for b5g (never a submission): writes kernels/b5g/b5g_val.py.

    python enveda-casmi26/kernels/b5x/build.py
    python enveda-casmi26/kernels/b5g/build_val.py
    B5G_VAL=c4   python b5g_val.py      # np-examples, all their spectra out of the library (class 2: truth in pool)
    B5G_VAL=c1np python b5g_val.py      # same 250 molecules, only the np-examples rows out (class 1: the library
                                        # keeps their Orbitrap / QTOF spectra from riken, gnps, massbank, ...)

Why: b5x-1's failures on c4 split into (a) 66 / 250 molecules where a library spectrum of ANOTHER structure matches
at entropy >= 0.8, the gate puts it at rank 1 and the truth (in the top 25 for 63 of them) can never be first
(top-1 0 / 66), and (b) the ungated molecules ranked by analog + fp2. The c1np condition measures the other side of
the gate (the hit is the truth) on the same molecules, with no fp2 leak (fp2 never saw np-examples).
b5x/build_val.py is executed with its paths pointed here; make_val is replaced (no e180 molecules: their truth is
never in the pool, so they cannot move under a gate or ranker part) and main() dumps, per molecule, the window
candidates with their own library match, ranker score, fp2 log-likelihood and analog score, to b5g_val_<VAL>.pkl.
gate_fit.py then fits and compares the gate verifier offline (molecule-grouped CV over both conditions).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
B5X = os.path.abspath(os.path.join(HERE, "..", "b5x"))
s = open(os.path.join(B5X, "build_val.py"), encoding="utf-8").read()
old_here = "HERE = os.path.dirname(os.path.abspath(__file__))\n"
assert s.count(old_here) == 1
s = s.replace(old_here, "HERE = " + repr(B5X) + "\n", 1)
s = s.replace('open(os.path.join(HERE, "b5x_val.py"), "w", encoding="utf-8").write(src)\nprint("wrote", os.path.join(HERE, "b5x_val.py"), len(src))\n', "")
ns = {"__name__": "b5xval"}
exec(compile(s, os.path.join(B5X, "build_val.py"), "exec"), ns)
src = ns["src"]


def rep(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new, 1)


OVR = r'''

B5G_VAL = os.environ.get("B5G_VAL", "c4")
B5G_DUMP = {}


def make_val():   # noqa: F811 -- b5g: np-examples only, as class 2 (c4) or class 1 (c1np)
    tp = COMP + "/train.parquet"
    rows, truth = [], {}
    npx = pq.read_table(tp, columns=["inchikey14", "precursor_mz", "adduct", "ionization_mode", "ms2_mzs",
                                     "ms2_normalized_intensities"],
                        filters=[("ingest_lib", "=", "enveda-np-examples")]).to_pandas()
    npx = npx[npx.adduct.isin(VAL_TADD)].sample(frac=1.0, random_state=VAL_SEED).groupby("inchikey14", sort=True).head(3)
    for i, (k, g) in enumerate(npx.groupby("inchikey14", sort=True)):
        mid = f"v_{B5G_VAL}_{i:04d}"
        truth[mid] = (k, B5G_VAL)
        for _, r in g.iterrows():
            rows.append((mid, float(r.precursor_mz), r.adduct, r.ionization_mode, list(r.ms2_mzs),
                         list(r.ms2_normalized_intensities)))
    test = pd.DataFrame(rows, columns=["molecule_id", "precursor_mz", "adduct", "ionization_mode", "ms2_mzs",
                                       "ms2_normalized_intensities"])
    strip = set(npx.inchikey14) if B5G_VAL == "c4" else set()
    log("VAL fake test", B5G_VAL, test.molecule_id.nunique(), "molecules", len(test), "spectra; stripped structures",
        len(strip))
    return test, truth, strip


def val_bundle():   # noqa: F811 -- b5g: dump only (the F / AE parts are b5x's and unchanged)
    import pickle
    sub = pd.read_csv("submission.csv", dtype=str, keep_default_na=False)
    base = {str(m): [B5X_S2K.get(x) or b5x_key14(x) for x in s.split(";") if x] for m, s in zip(sub.molecule_id, sub.smiles)}
    pickle.dump(dict(truth=VAL["truth"], base=base, dump=B5G_DUMP), open(f"b5g_val_{B5G_VAL}.pkl", "wb"))
    log("VAL dump", B5G_VAL, len(B5G_DUMP))
'''
anchor = "\n\ndef main():"
assert src.count(anchor) == 1
src = src.replace(anchor, OVR + anchor, 1)
# class 1 condition: only the np-examples rows leave the library and the analog index (strip is empty then)
rep('    meta = pd.read_parquet(COMP + "/train.parquet",\n                           columns=["inchikey14", ',
    '    meta = pd.read_parquet(COMP + "/train.parquet",\n                           columns=["ingest_lib", "inchikey14", ')
rep('    lib_rows = meta.row.values[meta.inchikey14.isin(need).values & ~meta.inchikey14.isin(VAL_STRIP).values]\n',
    '    _drop = meta.inchikey14.isin(VAL_STRIP).values | (meta.ingest_lib == "enveda-np-examples").values\n'
    '    lib_rows = meta.row.values[meta.inchikey14.isin(need).values & ~_drop]\n')
rep('    m2 = meta[~meta.inchikey14.isin(VAL_STRIP)].copy()\n', '    m2 = meta[~_drop].copy()\n')
rep("        B5X_INFO[str(mid)] = (max([lib[c] for c in cands], default=0.0), set(cands))\n",
    "        B5X_INFO[str(mid)] = (max([lib[c] for c in cands], default=0.0), set(cands))\n"
    "        if fp2 is not None and cands:\n"
    "            B5G_DUMP[str(mid)] = dict(cands=list(cands), lib=np.array([lib[c] for c in cands], np.float32),\n"
    "                                      pred=np.asarray(pred, np.float64), ll=np.asarray(ll, np.float64),\n"
    "                                      ana=np.array([ana[c] for c in cands], np.float64),\n"
    "                                      nlib=np.array([len(lib_by_ik.get(c, [])) for c in cands], np.int32),\n"
    "                                      nspec=len(g), adduct=str(g.adduct.iloc[0]), mz=float(g.precursor_mz.iloc[0]))\n")
src = src.replace('"""VALIDATION (b5x/build_val.py', '"""VALIDATION (b5g/build_val.py over b5x/build_val.py', 1)
open(os.path.join(HERE, "b5g_val.py"), "w", encoding="utf-8").write(src)
print("wrote", os.path.join(HERE, "b5g_val.py"), len(src))
