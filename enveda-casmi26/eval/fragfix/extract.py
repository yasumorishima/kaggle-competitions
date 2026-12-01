"""kaggle-notes #24 (12-01): fragment scorers before / after the monoisotopic fix.
Run: python3 -I extract.py TRAIN_PARQUET mols.pkl ; python3 -I feats.py mols.pkl STRUCT_PARQUET STRUCT_MASS_NPY scores.pkl 4 ;
     python3 -I analyze.py scores.pkl  (result_20261201.txt)
Pick held-out molecules (enveda-180: train-for-refit / eval; np-examples: eval) and their spectra (10 test adducts)."""
import sys, pickle, numpy as np, pandas as pd, pyarrow.parquet as pq
TRAIN, OUT = sys.argv[1], sys.argv[2]
ADD = {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"}
pf = pq.ParquetFile(TRAIN)
meta = pf.read(columns=["ingest_lib", "inchikey14", "normalized_smiles", "adduct", "ionization_mode", "precursor_mz", "num_peaks"]).to_pandas()
meta["row"] = np.arange(len(meta))
meta = meta[meta.adduct.isin(ADD) & (meta.num_peaks >= 3)]
rng = np.random.RandomState(20261201)
e = meta[meta.ingest_lib == "enveda-180"]
iks = np.array(sorted(e.inchikey14.unique())); rng.shuffle(iks)
sel = {"e180_tr": set(iks[:900]), "e180_ev": set(iks[900:1500])}
npx = meta[meta.ingest_lib == "enveda-np-examples"]
sel["np_ev"] = set(npx.inchikey14.unique())
pick = []
for name, s in sel.items():
    src = npx if name == "np_ev" else e
    g = src[src.inchikey14.isin(s)].sample(frac=1, random_state=1).groupby("inchikey14").head(4)   # up to 4 spectra (test median 3)
    pick.append(g.assign(set=name))
pick = pd.concat(pick)
want = set(pick.row)
rows = {}
off = 0
for rg in range(pf.num_row_groups):
    t = pf.read_row_group(rg, columns=["ms2_mzs", "ms2_normalized_intensities"])
    n = t.num_rows
    idx = [r for r in range(off, off + n) if r in want]
    if idx:
        mz = t.column(0).to_pylist(); it = t.column(1).to_pylist()
        for r in idx:
            rows[r] = np.c_[np.asarray(mz[r - off], float), np.asarray(it[r - off], float)]
    off += n
mols = []
for (name, ik), g in pick.groupby(["set", "inchikey14"]):
    sp = [(rows[r.row], float(r.precursor_mz), r.adduct, "positive" if r.adduct.endswith("+") else "negative") for r in g.itertuples()]
    mols.append(dict(set=name, ik=ik, smiles=g.normalized_smiles.iloc[0], spectra=sp))
pickle.dump(mols, open(OUT, "wb"))
print({k: sum(m["set"] == k for m in mols) for k in sel}, "spectra", len(rows))
