"""Build kernels/b5l/main.py = kernels/b5x/main.py (b5x-1, LB 0.315: b5 + own F + own AE) + own external-library part L.

    python enveda-casmi26/kernels/b5l/build.py [gate=0.8] [ppm=10] [train=0]

L (own code, ours_extlib.py, inlined): after b5x's bundle wrote submission.csv, every molecule's spectra are matched
(entropy similarity, same polarity) against public spectral libraries that are NOT in train.parquet, restricted to
structures within +-ppm of the molecule's neutral mass. Library data (public Kaggle datasets, attached as inputs):
taeyangg4/casmi26-extlib-gnps-full (GNPS2 deposits, mostly the MULTIPLEX synthesis library) and
samartalwar/casmi-2026-spectral-library-massbankharmonized (MassBank). Rows naming NIST are dropped (host rule).
train=0 (default): structures that already have train spectra are left out (b5's own gate covers them).
Best external match s >= gate: the structure goes to rank 1 when s >= the molecule's best train-library match,
otherwise to rank 2. Any failure on the scoring rerun leaves b5x's submission as is.
kernels/b5x is not touched (its built main.py is read).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
kv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
GATE = float(kv.get("gate", 0.8))
PPM = float(kv.get("ppm", 10.0))
TRAIN = int(kv.get("train", 0))
src = open(os.path.join(HERE, "..", "b5x", "main.py"), encoding="utf-8").read()


def rep(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new, 1)


mod = open(os.path.join(HERE, "ours_extlib.py"), encoding="utf-8").read()
rep('"""CASMI26 B5X = b5 + own bundle (',
    '"""CASMI26 B5L = b5x + own external-library match L (gate ' + str(GATE) + '). B5X = b5 + own bundle (')
body = r'''

# ==== b5l external-library match L (yasunorim; appended by kernels/b5l/build.py; own code only) ====
B5L_GATE = ''' + repr(GATE) + '''
B5L_PPM = ''' + repr(PPM) + '''
B5L_TRAIN = ''' + repr(TRAIN) + '''
B5L_SRC = ''' + repr(mod) + r'''


def b5l_run():
    t0 = time.time()
    d = "/kaggle/working/b5l_mods" if os.path.isdir("/kaggle/working") else os.path.abspath("b5l_mods")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "ours_extlib.py"), "w", encoding="utf-8").write(B5L_SRC)
    if d not in sys.path:
        sys.path.insert(0, d)
    import ours_extlib as X
    X.EXT_PPM = B5L_PPM
    root = os.environ.get("CASMI_INPUT", "/kaggle/input")
    excl = None if B5L_TRAIN else set(pq.read_table(COMP + "/train.parquet", columns=["inchikey14"]).column(0).to_pylist())
    ents, S = X.load_ext(root, exclude_k14=excl, log=log)
    if not len(S):
        log("B5L no external library found -> kept as is")
        return
    by = X.index_ext(ents)
    smiles_of = dict(zip(S.k14, S.smiles))
    sp = "submission.csv"
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    lists = {str(m): [x for x in s.split(";") if x] for m, s in zip(sub.molecule_id, sub.smiles)}
    test = pd.read_parquet(COMP + "/test.parquet")
    test["M"] = [neutral_mass(m, a) for m, a in zip(test.precursor_mz, test.adduct)]
    st = {"r1": 0, "r2": 0, "matched": 0, "molecules": 0}
    for mid, g in test.groupby("molecule_id"):
        m = str(mid)
        if m not in lists:
            continue
        st["molecules"] += 1
        spectra = [(peaks(r.ms2_mzs, r.ms2_normalized_intensities),
                    "+" if str(r.ionization_mode).lower().startswith("p") else "-") for r in g.itertuples()]
        hits = X.match_molecule(float(np.nanmedian(g.M.values)), spectra, S, by, ppm=B5L_PPM)
        if hits and max(hits.values()) >= B5L_GATE:
            st["matched"] += 1
        libmax = float(B5X_INFO.get(m, (0.0,))[0])
        lists[m], act = X.apply_ext(lists[m], b5x_key14, hits, smiles_of, libmax, B5L_GATE)
        if act:
            st[act] += 1
    new = sub.assign(smiles=[";".join(lists[str(m)][:25]) for m in sub.molecule_id])
    assert new.smiles.str.split(";").map(lambda a: 1 <= len(a) <= 25 and all(a) and len(set(a)) == len(a)).all()
    new.to_csv(sp + ".tmp", index=False)
    os.replace(sp + ".tmp", sp)
    log("B5L done", json.dumps(st), "ext structures", len(S), "spectra", len(ents), f"{time.time() - t0:.0f}s")


def b5l_main():
    try:
        b5l_run()
    except Exception as e:   # noqa: BLE001
        if not B5X_RERUN:
            raise
        log("B5L FAILED -> kept as is", repr(e))
'''
anchor = '\n\nif __name__ == "__main__":\n    main()\n    if B5X_PARTS:\n        b5x_bundle()\n'
rep(anchor, body + anchor + "    b5l_main()\n")
open(os.path.join(HERE, "main.py"), "w", encoding="utf-8").write(src)
print("wrote", os.path.join(HERE, "main.py"), "gate", GATE, "ppm", PPM, "train", TRAIN, len(src), "chars")
