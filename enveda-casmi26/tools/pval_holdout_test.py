# ours (12-07): unit test of the hold-out rule of the z527 P measurement (kernels/e3v/pval_core.py, the same text the
# kernel runs). Reads the competition's train.parquet locally (python3 -I; nothing of it goes into the repo).
#   1. selection on the full train metadata: set sizes, query spectra, other-instrument coverage (what the kernel will pick)
#   2. hold-out on a small sample file (row group 0 + every row of 12 NP + 12 O selected structures): the written file has
#      no timsTOF row of a held-out structure, keeps every other row (same order, same schema), and the query rows are
#      timsTOF rows of the right library and a positive test adduct.
# usage: python3 -I pval_holdout_test.py TRAIN.parquet WORKDIR [n_np=175] [n_o=175] [seed=0]
import os, sys, importlib.util, json
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('pval_core', os.path.join(HERE, '..', 'kernels', 'e3v', 'pval_core.py'))
pc = importlib.util.module_from_spec(spec); spec.loader.exec_module(pc)
TRAIN, WORK = sys.argv[1], sys.argv[2]
NNP, NO, SEED = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((3, 175), (4, 175), (5, 0)))
os.makedirs(WORK, exist_ok=True)

# ---- 1. selection on the full metadata
meta = pq.read_table(TRAIN, columns=pc.PVAL_META_COLS).to_pandas()
st, qrows = pc.pval_select(meta, NNP, NO, SEED)
st2, qrows2 = pc.pval_select(meta, NNP, NO, SEED)
assert st.equals(st2) and qrows == qrows2, 'selection not deterministic'
q = meta.loc[qrows]
assert (q.instrument_type == pc.PVAL_TIMS).all() and q.adduct.isin(pc.PVAL_SH).all()
for tag, lib in pc.PVAL_LIB.items():
    ks = set(st.ik14[st.set == tag])
    assert (q[q.inchikey14.isin(ks)].ingest_lib == lib).all()
qadd = q.groupby('inchikey14').adduct.agg(set)
same = [bool(qadd[k] & set(a.split('|'))) for k, a in zip(st.ik14, st.other_adducts)]
held = set(st.ik14)
drop_full = pc.pval_drop_mask(meta.inchikey14.values, meta.instrument_type.values, held)
print(json.dumps(dict(
    structures=st.set.value_counts().to_dict(), query_spectra=len(qrows),
    spectra_per_molecule=q.groupby('inchikey14').size().value_counts().sort_index().to_dict(),
    query_adducts=q.adduct.value_counts().to_dict(),
    other_pos_rows_median=float(st.other_pos_rows.median()), other_same_adduct_share=round(float(np.mean(same)), 3),
    other_instruments_top=pd.Series('|'.join(st.other_instruments).split('|')).value_counts().head(6).to_dict(),
    full_train_rows=len(meta), rows_dropped=int(drop_full.sum()),
    rows_dropped_by_lib=meta[drop_full].ingest_lib.value_counts().to_dict())), flush=True)

# ---- 2. hold-out on a small sample file
pf = pq.ParquetFile(TRAIN)
n0 = pf.metadata.row_group(0).num_rows
sub_np = sorted(st.ik14[st.set == 'NP'])[:12]
sub_o = sorted(st.ik14[st.set == 'O'])[:12]
pick = np.union1d(np.arange(n0), np.where(meta.inchikey14.isin(set(sub_np) | set(sub_o)).values)[0])
ends = np.cumsum([pf.metadata.row_group(g).num_rows for g in range(pf.num_row_groups)])
parts = []
grp = np.searchsorted(ends, pick, side='right')
for g in np.unique(grp):
    loc = pick[grp == g] - (ends[g - 1] if g else 0)
    parts.append(pf.read_row_group(int(g)).take(pa.array(loc)))
small = pa.concat_tables(parts)
src = os.path.join(WORK, 'train_small.parquet'); dst = os.path.join(WORK, 'train_small_heldout.parquet')
pq.write_table(small, src, compression='zstd')
smeta = small.select(pc.PVAL_META_COLS).to_pandas()
sst, sq = pc.pval_select(smeta, 12, 12, SEED)
sheld = set(sst.ik14)
qt, cnt = pc.pval_write_filtered(src, dst, sheld, sq, batch_rows=20000)   # small batches: crosses many batch edges
aud = pc.pval_audit(dst, sheld, sst)
out = pq.read_table(dst)
assert out.schema.equals(small.schema, check_metadata=False)
exp_keep = ~((smeta.inchikey14.isin(sheld)) & (smeta.instrument_type == pc.PVAL_TIMS)).values
exp = small.filter(pa.array(exp_keep))
assert out.num_rows == exp.num_rows == cnt['rows_out'] and out.equals(exp), 'written rows differ from the expectation'
o = out.select(['inchikey14', 'instrument_type', 'adduct']).to_pandas()
assert not ((o.inchikey14.isin(sheld)) & (o.instrument_type == pc.PVAL_TIMS)).any()
other_before = smeta[smeta.inchikey14.isin(sheld) & (smeta.instrument_type != pc.PVAL_TIMS)]
other_after = o[o.inchikey14.isin(sheld) & (o.instrument_type != pc.PVAL_TIMS)]
assert len(other_before) == len(other_after) > 0
assert (other_before.inchikey14.values == other_after.inchikey14.values).all()
qd = qt.select(pc.PVAL_META_COLS).to_pandas()
assert (qd.instrument_type == pc.PVAL_TIMS).all() and qd.inchikey14.isin(sheld).all() and qd.adduct.isin(pc.PVAL_SH).all()
assert len(qd) == len(sq) and qd.groupby('inchikey14').size().max() <= 3
# negative control: a broken rule (drop nothing) must fail the audit
try:
    pc.pval_audit(src, sheld, sst); raise SystemExit('audit did not catch remaining timsTOF rows')
except AssertionError:
    pass
print(json.dumps(dict(sample_rows=small.num_rows, sample_structures=sst.set.value_counts().to_dict(), query_rows=len(sq),
                      counts=cnt, audit=aud, other_rows_kept=len(other_after), negative_control='caught', result='PASS')))
for f in (src, dst):
    os.remove(f)
