"""Local paired check of part L (ours_extlib) on b5x's validation dumps (never a submission).

    python3 -I eval_extlib.py <scratch>     # <scratch> = data/enveda folder of the scratchpad

Inputs (scratchpad, not in git): b5l/train_k14.pkl (train inchikey14 set), the two external libraries under b5l/,
b5x/comp/{train,test}.parquet, rda_env1205/e180nit/e180_not_in_train.parquet (400 molecules, seed 0),
b5x/g_fit/b5g_val_{c4,c1np}.pkl (b5x-1's ranked lists and per-candidate library matches on np-examples).
Per set: molecules whose best external match (structures without train spectra) reaches the gate, and how many of
those are the truth. On c4 / c1np: the b5x-1 list with and without L, paired MRR@25 difference with a bootstrap 95%
interval over molecules.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ours_extlib as X  # noqa: E402
from ms_entropy import clean_spectrum  # noqa: E402

B = sys.argv[1]
GATE = 0.8
PROTON = 1.007276467
ADD = {"[M+H]+": PROTON, "[M+NH4]+": 18.033823, "[M-H2O+H]+": PROTON - 18.010565, "[M-2H2O+H]+": PROTON - 36.02113,
       "[M+Na]+": 22.989218, "[M+K]+": 38.963158, "[M-H]-": -PROTON, "[M-H2O-H]-": -PROTON - 18.010565,
       "[M+CH2O2-H]-": 44.998201, "[M+Cl]-": 34.969402}
T = pickle.load(open(B + "/b5l/train_k14.pkl", "rb"))
ents, S = X.load_ext(B + "/b5l", exclude_k14=T)
by = X.index_ext(ents)


def hits_of(df):
    out = {}
    for mid, g in df.groupby("molecule_id"):
        Ms = [r.precursor_mz - ADD[r.adduct] for r in g.itertuples() if r.adduct in ADD]
        if not Ms:
            continue
        sp = [(clean_spectrum(np.column_stack([np.asarray(r.ms2_mzs, np.float32),
                                               np.asarray(r.ms2_normalized_intensities, np.float32)]),
                              min_ms2_difference_in_da=0.04),
               "+" if str(r.ionization_mode).lower().startswith("p") else "-") for r in g.itertuples()]
        out[str(mid)] = X.match_molecule(float(np.median(Ms)), sp, S, by)
    return out


def summary(name, H, truth=None):
    sel = {m: max(h.items(), key=lambda kv: kv[1]) for m, h in H.items() if h and max(h.values()) >= GATE}
    ok = sum(truth.get(m) == k for m, (k, s) in sel.items()) if truth else "n/a"
    print(f"{name}: molecules {len(H)}, best external match >= {GATE}: {len(sel)}, truth: {ok}")


cols = ["inchikey14", "precursor_mz", "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities"]
npx = pq.read_table(B + "/b5x/comp/train.parquet", columns=cols,
                    filters=[("ingest_lib", "=", "enveda-np-examples")]).to_pandas()
npx["molecule_id"] = npx.inchikey14
Hn = hits_of(npx)
summary("np-examples", Hn, {k: k for k in Hn})
e = pd.read_parquet(B + "/../../rda_env1205/e180nit/e180_not_in_train.parquet").rename(
    columns={"ik14": "inchikey14", "mode": "ionization_mode", "mzs": "ms2_mzs", "intensities": "ms2_normalized_intensities"})
e = e[e.adduct.isin(ADD)]
ks = set(e.inchikey14.drop_duplicates().sample(400, random_state=0))
e = e[e.inchikey14.isin(ks)].copy()
e["molecule_id"] = e.inchikey14
He = hits_of(e)
summary("e180-not-in-train", He, {k: k for k in He})
summary("visible test", hits_of(pd.read_parquet(B + "/b5x/comp/test.parquet")))

rng = np.random.default_rng(0)
smiles_of = dict(zip(S.k14, S.smiles))
for v in ("c4", "c1np"):
    d = pickle.load(open(f"{B}/b5x/g_fit/b5g_val_{v}.pkl", "rb"))
    diffs = []
    for m, (t, _) in d["truth"].items():
        base = d["base"][m]                     # inchikey14 list (b5x-1 order)
        libmax = float(d["dump"][m]["lib"].max()) if m in d["dump"] else 0.0
        new, act = X.apply_ext(base, lambda x: x, Hn.get(t, {}), {k: k for k in smiles_of}, libmax, GATE)
        rr = lambda lst: 1.0 / (lst.index(t) + 1) if t in lst[:25] else 0.0  # noqa: E731
        diffs.append(rr(new) - rr(base))
    diffs = np.array(diffs)
    bs = [diffs[rng.integers(0, len(diffs), len(diffs))].mean() for _ in range(5000)]
    print(f"{v}: n {len(diffs)} dMRR {diffs.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"
          f" up {(diffs > 0).sum()} down {(diffs < 0).sum()}")
