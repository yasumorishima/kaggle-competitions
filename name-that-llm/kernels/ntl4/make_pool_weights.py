# Writes pool_v19_weights.b64 = base64(gzip(float64 match_weight of the 238,750 rows of crtproduction/name-that-llm-open-pool
# dataset version 19)), the weights the 0.730 runs drew with (later versions re-weighted 238,171 of these rows and appended
# rows). Same array as dennis6886's embedded v19 restoration (checked equal 12-08). usage: python3 -I make_pool_weights.py <v19 parquet>
import sys, os, gzip, base64, hashlib, numpy as np, pyarrow.parquet as pq
w = pq.read_table(sys.argv[1], columns=['match_weight']).column('match_weight').to_numpy().astype('<f8')
assert len(w) == 238750 and np.isfinite(w).all()
raw = w.tobytes(); print('rows', len(w), 'sha256(float64 bytes)', hashlib.sha256(raw).hexdigest())
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pool_v19_weights.b64'), 'w').write(base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode())
