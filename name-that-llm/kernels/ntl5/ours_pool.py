# ==== ours (yasunorim): pin the Open Pool to the version the 0.730 runs used (ntl4) ====
# Why (12-08): crtproduction/name-that-llm-open-pool is attached without a version, so every push mounts the newest one.
# The 0.730 runs drew with dataset version 19 (238,750 rows). Version 20 (11-30, mounted by our ntl1/ntl2/ntl3) re-weighted
# 27,100 Gemini rows and appended 6,836; version 22 (12-08) re-weights 238,171 of the 238,750 rows and appends 109,273.
# The stack's matched draw (match_weight) and its pool file change with it, so our three LB numbers were measured on a
# moved base. Every later version keeps the first 238,750 rows' text/model/flag/prompt_group in the same order (checked
# for v20 and v22), so v19 is rebuilt from the mounted file: that prefix, fingerprinted, plus the v19 match weights
# (stored here; the same array dennis6886's notebook restores, whose restoration idea this follows - credited).
import base64
import gzip
import hashlib
import json
import os

import numpy as np

N_V19 = 238750
PREFIX_SHA = '65d649066e098194d88ceb950b983f53e4efa408a68386efa1e0d7f2f3aafafa'   # text/model/flag/prompt_group, row order
WEIGHTS_SHA = 'c45d2109164c7dc626118ff85afc7d22e8e7d573f1efc9470dfcc125d5d2458c'  # float64 bytes of the v19 match_weight
COLUMNS = ['text', 'model', 'flag_train_prompt_regen', 'match_weight', 'prompt_group']


def ordered_sha(table):
    sel = table.select(('text', 'model', 'flag_train_prompt_regen', 'prompt_group'))
    d = hashlib.sha256()
    for b in sel.to_batches(max_chunksize=1024):
        for r in zip(*(c.to_pylist() for c in b.columns)):
            d.update(json.dumps(r, ensure_ascii=False, separators=(',', ':')).encode('utf-8')); d.update(b'\n')
    return d.hexdigest()


def decode_weights(b64):
    raw = gzip.decompress(base64.b64decode(b64))
    assert hashlib.sha256(raw).hexdigest() == WEIGHTS_SHA, 'v19 weight blob damaged'
    w = np.frombuffer(raw, dtype='<f8').astype(np.float64)
    assert w.shape == (N_V19,) and np.isfinite(w).all()
    return w


def restore_v19(src, dst, weights_b64):
    """Write the v19 projection of the mounted pool to dst (atomic). Raises if the mounted file does not hold it."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pq.read_table(src, columns=COLUMNS)
    n_mounted = t.num_rows
    assert n_mounted >= N_V19, f'mounted pool has {n_mounted} rows < {N_V19}'
    proj = t.slice(0, N_V19)
    sha = ordered_sha(proj)
    assert sha == PREFIX_SHA, f'mounted pool prefix differs from version 19 ({sha[:12]})'
    w = decode_weights(weights_b64)
    changed = int((np.abs(np.nan_to_num(proj.column('match_weight').to_numpy().astype(np.float64)) - w) > 1e-12).sum())
    proj = proj.set_column(proj.schema.get_field_index('match_weight'), 'match_weight', pa.array(w, type=pa.float64()))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + '.partial'
    pq.write_table(proj, tmp); os.replace(tmp, dst)
    chk = pq.read_table(dst, columns=['match_weight'])
    assert chk.num_rows == N_V19 and np.array_equal(chk.column('match_weight').to_numpy(), w)
    info = dict(mounted_rows=int(n_mounted), restored_rows=N_V19, dropped_appended=int(n_mounted - N_V19), weights_reset=changed)
    print(f"[POOL] Open Pool pinned to version 19: mounted {n_mounted} rows -> {N_V19} (dropped {n_mounted - N_V19} appended "
          f"rows, reset {changed} re-weighted match weights) -> {dst}", flush=True)
    return info
