# ours (12-07): local dry run of the casmi26-z527-pval harness cells (no GPU, no pipeline).
# Runs, from the built notebook kernels/e3v/z527pval/main.ipynb and with the paths moved under SIM: the setup cell (query
# selection, hold-out copy, fake test, redirect), the COMP cell, then a MOCK pipeline end state (submission.csv with the
# truth at known ranks, frozen_candidate_evidence.parquet with random library_max, a mock _weak_group = library_max <
# 0.825; the public weak-group helper is NOT executed), then our PRE cell, the ours_mlibs cell (live), our REPLAY and
# SCORE cells. Checks the outputs against the mock's known answer. Competition data are read with python3 -I.
# usage: python3 -I pval_kernel_sim.py NOTEBOOK SIM_ROOT   (SIM_ROOT/input/competitions/<comp>/{train,test}.parquet, ...)
import os, sys, json, re, time, types, shutil
import numpy as np, pandas as pd

NB, SIM = sys.argv[1], os.path.abspath(sys.argv[2])
nb = json.load(open(NB, encoding='utf-8'))
S = lambda c: ''.join(c['source']) if isinstance(c['source'], list) else c['source']  # noqa: E731
code = [S(c) for c in nb['cells'] if c['cell_type'] == 'code']
pick = lambda p: [s for s in code if p(s)]  # noqa: E731
SETUP, = pick(lambda s: s.startswith('# ==== ours (yasunorim, e3v/build_z527pval.py): VALIDATION RUN'))
COMPC, = pick(lambda s: s.startswith('# ==== ours (pval): the fake test dir'))
PRE, = pick(lambda s: s.startswith('# ==== ours (pval): the list right before ours_mlibs'))
MLIBS, = pick(lambda s: s.startswith('# ==== ours (yasunorim, build.py mlibs=1)'))
REPLAY, = pick(lambda s: s.startswith('# ==== ours (pval): live result of ours_mlibs'))
SCORE, = pick(lambda s: s.startswith('# ==== ours (pval): rank of the truth'))
W = os.path.join(SIM, 'working')
shutil.rmtree(W, ignore_errors=True); os.makedirs(W)
for d in ('tmp_pval', 'site', 'replay'):
    shutil.rmtree(os.path.join(SIM, d), ignore_errors=True)


def move(s):
    return (s.replace('/kaggle/input', SIM + '/input').replace('/kaggle/working', W).replace('/tmp/pval_mlibs_replay', SIM + '/replay')
             .replace('/tmp/pval', SIM + '/tmp_pval').replace('/tmp/e180v_site', SIM + '/site'))


class _Ev:
    def __init__(self): self.cb = []
    def register(self, name, f): self.cb.append(f)


IP = types.SimpleNamespace(events=_Ev())
G = dict(__name__='__main__', get_ipython=lambda: IP)
n_exec = [0]


def run(src, tag):
    n_exec[0] += 1
    t = time.time()
    exec(compile(move(src), tag, 'exec'), G)
    for f in IP.events.cb:
        f(types.SimpleNamespace(execution_count=n_exec[0], info=types.SimpleNamespace(raw_cell=src)))
    print(f'-- {tag} {time.time() - t:.1f}s', flush=True)


run(SETUP, 'SETUP')
# names the session cell would have defined
from pathlib import Path
import pandas as _pd_
_fd = SIM + '/tmp_pval'
G.update(Path=Path, IS_RERUN=True, TEST_SIGNATURE='sim', NB_T0=time.time(), TIME_GUARD_HOURS=7.5, time=time, json=json,
         SAMPLE_IDS=_pd_.read_csv(SIM + '/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/sample_submission.csv').molecule_id.tolist())
run(COMPC, 'COMP')
# ---- mock pipeline end state
tru = pd.read_csv(os.path.join(W, 'val_truth.csv'), dtype=str)
import pyarrow.parquet as pq
tr = pq.read_table(os.path.join(_fd, 'train.parquet'), columns=['inchikey14', 'normalized_smiles']).to_pandas().drop_duplicates('inchikey14')
decoys = tr.normalized_smiles.sample(2000, random_state=1).tolist()
rng = np.random.RandomState(5)
lists, lm, kind = [], [], {}
for i, (m, s) in enumerate(zip(tru.molecule_id, tru.smiles)):
    d = decoys[(3 * i) % 1990:(3 * i) % 1990 + 3]
    k = i % 3
    kind[m] = k
    lists.append(';'.join([s] + d if k == 0 else ([d[0], s] + d[1:] if k == 1 else d)))   # truth at 1 / 2 / absent
    lm.append(float(rng.uniform(0, 1)))
pd.DataFrame(dict(molecule_id=tru.molecule_id, smiles=lists)).to_csv(os.path.join(W, 'submission.csv'), index=False)
pd.DataFrame(dict(molecule_id=tru.molecule_id, library_max=lm)).to_parquet(os.path.join(W, 'frozen_candidate_evidence.parquet'))
for f in IP.events.cb:   # the pipeline "changed" submission.csv
    f(types.SimpleNamespace(execution_count=99, info=types.SimpleNamespace(raw_cell='mock pipeline')))
mock_weak = set(tru.molecule_id[np.array(lm) < 0.825])
G['_weak_group'] = lambda work=W, lib_tau=0.825: set(mock_weak)   # MOCK (the public helper is not executed here)
run(PRE, 'PRE')
run(MLIBS, 'MLIBS (live)')
run(REPLAY, 'REPLAY')
run(SCORE, 'SCORE')
# ---- checks against the mock
V = pd.read_csv(os.path.join(W, 'val_pval.csv'), dtype={'molecule_id': str})
summ = json.load(open(os.path.join(W, 'val_pval_summary.json')))
exp_rank = {m: (1 if k == 0 else (2 if k == 1 else 0)) for m, k in kind.items()}
bad = [(m, r, exp_rank[m]) for m, r in zip(V.molecule_id, V.rank_pre) if r != exp_rank[m]]
assert summ['status'] == 'ok', summ['status']
assert set(V.molecule_id[V.weak]) == mock_weak
wk = V[V.weak]
exp_P = float(np.mean([exp_rank[m] == 1 for m in wk.molecule_id]))
assert abs(summ['weak_present']['P_rank1_correct'][0] - exp_P) < 1e-3, (summ['weak_present']['P_rank1_correct'], exp_P)
assert summ['replay']['status'] == 'ok' and summ['replay']['order_ok'] and summ['gate_live_equals_replay'], summ['replay']
tab = summ['weak_present']['gate_table']
assert sum(sum(v.values()) for v in tab.values()) == len(wk)
hits = summ['redirect_hits']
print(json.dumps(dict(rank_mismatches=len(bad), bad_sample=bad[:5], weak=len(wk), P=summ['weak_present']['P_rank1_correct'],
                      exp_P=round(exp_P, 4), gate_table=tab, top1_net=summ['weak_present']['top1_net'],
                      mrr=[summ['weak_present']['mrr_pre'], summ['weak_present']['mrr_gate']],
                      mrr_diff_boot=summ['weak_present']['mrr_diff_boot'], reasons=summ['mlibs_reasons_weak'],
                      replay=summ['replay'], redirect_hits=hits, stages=summ['stages'],
                      possible_duplicates=summ['possible_duplicates'],
                      holdout=json.load(open(os.path.join(W, 'val_holdout.json'))))), flush=True)
assert not bad, bad[:5]
print('SIM PASS')
