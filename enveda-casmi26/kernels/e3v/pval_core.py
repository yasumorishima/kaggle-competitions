# ==== ours (yasunorim, e3v/pval_core.py): query selection and hold-out rule of the z527 P measurement ====
# Embedded verbatim in the first harness cell of the casmi26-z527-pval kernel (build_z527pval.py) and imported by the
# local unit test (tools/pval_holdout_test.py), so the tested code and the kernel code are the same text.
#
# Query set ("present" molecules, positive mode): structures that have timsTOF spectra in train AND >= 1 spectrum on
# another instrument in one of the six positive test adducts.
#   NP : enveda-np-examples structures (queries = up to 3 of their np-examples timsTOF spectra)
#   O  : enveda-180 structures that are not np-examples structures (queries = up to 3 of their enveda-180 timsTOF spectra)
# Hold-out rule (structure x instrument, = the 'pre' condition of tools/mlib_gate_sim.py): every train row whose
# inchikey14 is a query structure AND whose instrument_type is 'timsTOF' leaves train.parquet; every other row stays
# (other-instrument spectra of the query structures included). Row order and schema are kept.
import numpy as np
import pandas as pd

PVAL_SH = ('[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+')   # positive test adducts
PVAL_TIMS = 'timsTOF'
PVAL_LIB = {'NP': 'enveda-np-examples', 'O': 'enveda-180'}
PVAL_META_COLS = ['ingest_lib', 'inchikey14', 'instrument_type', 'adduct']


def pval_select(meta, n_np, n_o, seed, per_mol=3):
    """meta: DataFrame with PVAL_META_COLS and a 0..N-1 RangeIndex = train row positions.
    Returns (structures DataFrame [ik14, set, other_pos_rows, other_adducts, other_instruments], query row positions)."""
    assert meta.index.equals(pd.RangeIndex(len(meta))), 'meta index must be the train row position'
    tims = (meta.instrument_type == PVAL_TIMS).values
    pos = meta.adduct.isin(PVAL_SH).values
    ik = meta.inchikey14.values
    other = set(ik[~tims & pos])
    np_all = set(ik[(meta.ingest_lib == PVAL_LIB['NP']).values])
    np_c = sorted(set(ik[(meta.ingest_lib == PVAL_LIB['NP']).values & pos & tims]) & other)
    o_c = sorted((set(ik[(meta.ingest_lib == PVAL_LIB['O']).values & pos & tims]) & other) - np_all)
    r = np.random.RandomState(seed)
    sel = {'NP': sorted(r.choice(np_c, min(n_np, len(np_c)), replace=False)),
           'O': sorted(r.choice(o_c, min(n_o, len(o_c)), replace=False))}
    rows, recs = [], []
    for tag, keys in sel.items():
        ks = set(keys)
        m = meta[(meta.ingest_lib == PVAL_LIB[tag]).values & pos & tims & meta.inchikey14.isin(ks).values]
        m = m.sample(frac=1.0, random_state=seed).groupby('inchikey14', sort=True).head(per_mol)
        rows.extend(int(x) for x in m.index)
        oth = meta[~tims & pos & meta.inchikey14.isin(ks).values]
        g = oth.groupby('inchikey14')
        n_oth = g.size().to_dict()
        oadd = g.adduct.agg(lambda s: sorted(set(s))).to_dict()
        oins = g.instrument_type.agg(lambda s: sorted(set(map(str, s)))).to_dict()
        for k in keys:
            recs.append(dict(ik14=k, set=tag, other_pos_rows=int(n_oth.get(k, 0)), other_adducts='|'.join(oadd.get(k, [])),
                             other_instruments='|'.join(oins.get(k, []))))
    st = pd.DataFrame(recs)
    assert (st.other_pos_rows > 0).all() and not (set(sel['NP']) & set(sel['O']))
    return st, sorted(rows)


def pval_drop_mask(ik14, instrument_type, held):
    """Boolean numpy mask of the rows that leave train: query structure AND timsTOF (arrays of equal length)."""
    ik14 = pd.Series(np.asarray(ik14, dtype=object))
    inst = pd.Series(np.asarray(instrument_type, dtype=object))
    return (ik14.isin(held) & (inst == PVAL_TIMS)).values


def pval_write_filtered(src, dst, held, query_rows, batch_rows=131072):
    """Stream src (train.parquet) to dst without the held-out rows; returns (query row table, counts).
    query_rows: global row positions to return (they must be held-out rows)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(src)
    want = np.asarray(sorted(query_rows), dtype=np.int64)
    w, start, q, n_in, n_out, n_drop = None, 0, [], 0, 0, 0
    try:
        for b in pf.iter_batches(batch_size=batch_rows):
            t = pa.Table.from_batches([b])
            n = t.num_rows
            drop = pval_drop_mask(t.column('inchikey14').to_pylist(), t.column('instrument_type').to_pylist(), held)
            loc = want[(want >= start) & (want < start + n)] - start
            if loc.size:
                assert drop[loc].all(), 'a query row is not a held-out row'
                q.append(t.take(pa.array(loc)))
            kept = t.filter(pa.array(~drop))
            if w is None:
                w = pq.ParquetWriter(dst, pf.schema_arrow, compression='zstd')
            w.write_table(kept, row_group_size=batch_rows)
            n_in += n; n_out += kept.num_rows; n_drop += int(drop.sum()); start += n
    finally:
        if w is not None:
            w.close()
    qt = pa.concat_tables(q) if q else None
    assert qt is not None and qt.num_rows == len(want), 'query rows not all found'
    return qt, dict(rows_in=n_in, rows_out=n_out, rows_dropped=n_drop)


def pval_audit(dst, held, structures):
    """Re-read the written file: no timsTOF row of a held-out structure; every held-out structure keeps its other rows."""
    import pyarrow.parquet as pq
    m = pq.read_table(dst, columns=['inchikey14', 'instrument_type', 'adduct']).to_pandas()
    hk = m.inchikey14.isin(held)
    left_tims = int((hk & (m.instrument_type == PVAL_TIMS)).sum())
    kept = m[hk & m.adduct.isin(PVAL_SH)].groupby('inchikey14').size().to_dict()
    want = dict(zip(structures.ik14, structures.other_pos_rows))
    mismatch = {k: (v, kept.get(k, 0)) for k, v in want.items() if kept.get(k, 0) != v}
    assert left_tims == 0, f'{left_tims} timsTOF rows of held-out structures remain'
    assert not mismatch, f'other-instrument rows changed for {len(mismatch)} structures: {list(mismatch.items())[:3]}'
    return dict(held_tims_rows_left=left_tims, held_structures=len(held), held_other_pos_rows_kept=int(sum(kept.values())),
                rows_written=len(m))
