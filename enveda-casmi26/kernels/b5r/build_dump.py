"""Local tool (never a submission): write b5r_dump.py = kernels/b5x/main.py patched to dump the own ranker
features (ours_rankfeat.py) for held-out molecules, with labels.

    python enveda-casmi26/kernels/b5r/build_dump.py OUT_DIR

Run b5r_dump.py with CASMI_COMP / CASMI_COCO / CASMI_INPUT and B5R_SET:
  train  N_E (default 900) Enveda-180 structures (timsTOF spectra) + N_C (900) structures that are also in the own
         COCONUT (any instrument, timsTOF rows first); np-examples structures are excluded. All their spectra are
         stripped from the library and the analog index (= class 2: structure in the pool, no public spectra).
  c4     the 250 enveda-np-examples molecules, stripped the same way (the never-trained check set).
  c1np   the same 250 molecules with nothing stripped (class-1 type: the library still holds their spectra).
  c1o    the same 250 molecules with only their Enveda (timsTOF) spectra stripped: other labs' spectra stay
         (class 1 matched across instruments; partial library matches of the truth, the LB-sensitive case).
Writes b5r_feats_<set>.parquet (molecule_id, key, label, features) and the base ranks (exp50_0.2+tp0.7_0.5).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
src = open(os.path.join(HERE, "..", "b5x", "main.py"), encoding="utf-8").read()
feat = open(os.path.join(HERE, "ours_rankfeat.py"), encoding="utf-8").read()


def rep(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new, 1)


HEAD = r'''

# ==== b5r dump (kernels/b5r/build_dump.py): never a submission ====
B5R_SET = os.environ.get("B5R_SET", "c4")
B5R_NE, B5R_NC = int(os.environ.get("B5R_NE", "900")), int(os.environ.get("B5R_NC", "900"))
VAL_TADD = ["[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
            "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]
B5R_ROWS, B5R_X, B5R_T = [], [], {}
exec(compile(''' + repr(feat) + r''', "ours_rankfeat", "exec"))


def make_set():
    tp = COMP + "/train.parquet"
    cols = ["inchikey14", "precursor_mz", "adduct", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities",
            "instrument_type", "ingest_lib"]
    npk = set(pq.read_table(tp, columns=["inchikey14"], filters=[("ingest_lib", "=", "enveda-np-examples")])
              .column(0).to_pylist())
    if B5R_SET in ("c4", "c1np", "c1o"):
        q = pq.read_table(tp, columns=cols, filters=[("ingest_lib", "=", "enveda-np-examples")]).to_pandas()
        q = q[q.adduct.isin(VAL_TADD)].sample(frac=1.0, random_state=0).groupby("inchikey14", sort=True).head(3)
    else:
        md = pq.read_table(tp, columns=["inchikey14", "adduct", "instrument_type", "ingest_lib"]).to_pandas()
        md = md[md.adduct.isin(VAL_TADD) & ~md.inchikey14.isin(npk)]
        rs = np.random.RandomState(int(os.environ.get("B5R_SEED", "7")))
        e = sorted(md.inchikey14[md.ingest_lib == "enveda-180"].unique())
        e = set(rs.choice(e, min(B5R_NE, len(e)), replace=False))
        ck = set(pickle.load(open(COCO + "/coco_meta.pkl", "rb"))["keys"]) if COCO else set()
        c = sorted(set(md.inchikey14.unique()) & ck - e)
        c = set(rs.choice(c, min(B5R_NC, len(c)), replace=False))
        del md
        want = sorted(e | c)
        q = pq.read_table(tp, columns=cols, filters=[("inchikey14", "in", want)]).to_pandas()
        q = q[q.adduct.isin(VAL_TADD)]
        q["pri"] = (q.instrument_type == "timsTOF").astype(int)
        q = q.sample(frac=1.0, random_state=0).sort_values("pri", ascending=False, kind="stable")
        q = q.groupby("inchikey14", sort=True).head(3)
    rows, truth = [], {}
    for i, (k, g) in enumerate(q.groupby("inchikey14", sort=True)):
        mid = f"r_{B5R_SET}{os.environ.get('B5R_SEED', '')}_{i:05d}"
        truth[mid] = k
        for _, r in g.iterrows():
            rows.append((mid, float(r.precursor_mz), r.adduct, r.ionization_mode, list(r.ms2_mzs),
                         list(r.ms2_normalized_intensities)))
    test = pd.DataFrame(rows, columns=["molecule_id", "precursor_mz", "adduct", "ionization_mode", "ms2_mzs",
                                       "ms2_normalized_intensities"])
    log("B5R set", B5R_SET, test.molecule_id.nunique(), "molecules", len(test), "spectra")
    return test, truth, (set() if B5R_SET == "c1np" else set(truth.values()))


def strip_mask(meta, strip):
    """rows to drop from the library / analog index: all rows of the stripped structures, or for c1o only their
    Enveda rows (timsTOF: enveda-np-examples, enveda-180), so other instruments' spectra stay (class 1, other lab)."""
    m = meta.inchikey14.isin(strip).values.copy()
    if B5R_SET == "c1o":
        m &= meta.ingest_lib.isin(["enveda-np-examples", "enveda-180"]).values
    return m

'''
anchor = "\n\ndef main():"
assert src.count(anchor) == 1
src = src.replace(anchor, HEAD + anchor, 1)
rep('    test = pd.read_parquet(COMP + "/test.parquet")\n    log("train"',
    '    test, B5R_TRUTH, B5R_STRIP = make_set()\n    B5R_T.update(B5R_TRUTH)\n    log("train"')
rep('    smi = dict(zip(S.inchikey14, S.smiles))\n',
    '    smi = dict(zip(S.inchikey14, S.smiles))\n    fmass = dict(zip(S.inchikey14, S.fM))\n')
rep('    lib_rows = meta.row.values[meta.inchikey14.isin(need).values]\n',
    '    lib_rows = meta.row.values[meta.inchikey14.isin(need).values & ~strip_mask(meta, B5R_STRIP)]\n')
rep('    m2 = meta.copy()\n', '    m2 = meta[~strip_mask(meta, B5R_STRIP)].copy()\n')
rep('"adduct", "instrument_type", "ionization_mode", "num_peaks"])\n    test, B5R_TRUTH',
    '"adduct", "instrument_type", "ionization_mode", "num_peaks", "ingest_lib"])\n    test, B5R_TRUTH')
rep('            ll[~okb] = -1e9\n',
    '            ll[~okb] = -1e9\n'
    '            _X = b5r_feats(cands, np.array([ana[c] for c in cands]), ll, np.array([lib[c] for c in cands]), M, items,\n'
    '                           np.array([bool(lib_by_ik.get(c)) for c in cands]), np.array([fmass[c] for c in cands]),\n'
    '                           float(tm.M[mid]), [smi.get(c) for c in cands], len(g),\n'
    '                           str(g.ionization_mode.iloc[0]).lower().startswith("p"), LIB_GATE, POW)\n'
    '            B5R_X.append(_X)\n'
    '            B5R_ROWS.extend((str(mid), c, int(c == B5R_TRUTH[str(mid)])) for c in cands)\n')
rep("    if B5X_PARTS:\n        b5x_bundle()\n",
    "    _d = pd.DataFrame(B5R_ROWS, columns=['molecule_id', 'key', 'label'])\n"
    "    _d = pd.concat([_d, pd.DataFrame(np.concatenate(B5R_X), columns=FEATS)], axis=1)\n"
    "    _d.to_parquet(f'b5r_feats_{B5R_SET}{os.environ.get(\"B5R_SEED\", \"\")}.parquet', index=False)\n"
    "    _s = pd.read_csv('submission.csv', dtype=str, keep_default_na=False)\n"
    "    _rk = []\n"
    "    for m, s in zip(_s.molecule_id, _s.smiles):\n"
    "        ks = [B5X_S2K.get(x) for x in s.split(';') if x]\n"
    "        _rk.append((m, B5R_T[m], ks.index(B5R_T[m]) + 1 if B5R_T[m] in ks else 99))\n"
    "    pd.DataFrame(_rk, columns=['molecule_id', 'key', 'base_rank']).to_csv(f'b5r_base_{B5R_SET}.csv', index=False)\n"
    "    log('B5R dump', len(_d), 'rows', _d.molecule_id.nunique(), 'molecules', 'positives', int(_d.label.sum()))\n")
rep("        smiles = [smi[c] for c in ranked if isinstance(smi.get(c), str)]\n",
    "        smiles = [smi[c] for c in ranked if isinstance(smi.get(c), str)]\n"
    "        B5X_S2K.update({smi[c]: c for c in ranked if isinstance(smi.get(c), str)})\n")
rep('FP2_WEIGHTS = sorted(glob.glob("/kaggle/input/**/fp2.pt", recursive=True),',
    'FP2_WEIGHTS = sorted(glob.glob(os.environ.get("CASMI_INPUT", "/kaggle/input") + "/**/fp2.pt", recursive=True),')
src = src.replace("\nB5X_PARTS = ", "\nB5X_S2K = {}\nB5X_PARTS = ", 1)
os.makedirs(OUT, exist_ok=True)
open(os.path.join(OUT, "b5r_dump.py"), "w", encoding="utf-8").write(src)
print("wrote", os.path.join(OUT, "b5r_dump.py"), len(src))
