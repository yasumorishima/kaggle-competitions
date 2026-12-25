# OOF (5-fold x seeds 100-102) of the submitted non-TabPFN versions via autocv recipes; own code only
import sys, json, numpy as np, time
sys.path.insert(0, '/home/user/kaggle-competitions/novartis-breastcancer/src')
import autocv as A
D = A.Data('/tmp/claude-0/s/189823155264/scratchpad/data/novartis/raw/x')
C = json.load(open('/home/user/kaggle-competitions/novartis-breastcancer/autocv/candidates.json'))
rows = C['candidates'] if 'candidates' in C else C
rec = {r['name']: r.get('recipe', {}) for r in rows} if isinstance(rows, list) else {k: v.get('recipe', {}) for k, v in rows.items()}
out = {}
for nm in sys.argv[1].split(','):
    t0 = time.time(); oof, al = A.run_cv(D, rec[nm], [100, 101, 102], threads=2)
    for s in (100, 101, 102):
        out[f'{nm}_real_{s}'] = oof[s][0]; out[f'{nm}_sim_{s}'] = oof[s][1]
    print(nm, al['exceptions'], al['count_mismatch'], round(time.time() - t0), 's', flush=True)
    np.savez('oof_versions.npz', **out)
