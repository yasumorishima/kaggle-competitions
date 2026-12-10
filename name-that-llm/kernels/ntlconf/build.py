# Build main.ipynb (yasunorim/ntl-conf-1): which class pairs does the stack confuse? (kaggle-notes #26, never submitted)
# Base: lightningv08 "0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote" v34 (../ntl1/base_l730.ipynb, the same unchanged
# copy that ntl1 / ntl2 build on, credited in the notebook). The stack's own cells run unchanged except three one-line patches:
#   - cell 1 and the run-config cell: OUT -> /kaggle/working/holdout_pred.parquet (no submission.parquet is ever written)
#   - the setup cell: DATA / FAST_COMMIT come from our hold-out cell instead of the competition folder
#     (the stack's own "V1 rehearsal" idea, done before the setup cell so that it actually takes the full path)
# Our cells:
#   H0 (after cell 1): split train BY PROMPT into K folds (class-balanced greedy, seeded); fold F is the hold-out.
#      Write a fake competition folder: train.csv = train minus every held-out prompt, test.csv = hold-out (id, text);
#      DATA, V1_TEST_CSV point there, FAST_COMMIT = False. Every train read of the stack goes through DATA
#      (infer.py --data: gauss heads, sinkhorn prior; V1 --train-csv: PB115 LR+LGB; APEX V2: sibling Residual).
#   timers after the setup, infer, V1 and APEX V2 cells; a tee of infer.py's output to a log (same printing);
#   prediction snapshots after infer and after V1; the final evaluation cell at the end.
# usage: python3 build.py [K] [FOLD] [KEEP_FRAC] [SEED]  (defaults 3 0 1.0 0: ~900 rows, 50 prompts)
import json, os, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
K = int(sys.argv[1]) if len(sys.argv) > 1 else 3
FOLD = int(sys.argv[2]) if len(sys.argv) > 2 else 0
KEEP = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0
assert 2 <= K <= 10 and 0 <= FOLD < K and 0 < KEEP <= 1
raw = open(os.path.join(HERE, "..", "ntl1", "base_l730.ipynb"), encoding="utf-8").read()
assert hashlib.sha256(raw.encode()).hexdigest() == "79bd0c330450898b6b3d131ef4435946ca4566ecd282069fd3595196593e4999"
nb = json.loads(raw)
C = nb["cells"]
src = lambda i: "".join(C[i]["source"])
one = lambda pred: [i for i in range(len(C)) if pred(src(i))]


def find(pred, what):
    hits = one(pred)
    assert len(hits) == 1, (what, hits)
    return hits[0]


i_c1 = find(lambda s: s.startswith("from pathlib import Path") and "FAST_COMMIT = os.getenv" in s and "OUT = '/kaggle/working/submission.parquet'" in s, "cell 1")
i_setup = find(lambda s: "NB_T0 = time.time()" in s and "V1_REHEARSAL_N" in s, "setup")
i_run = find(lambda s: "def run(cmd, env=None)" in s, "run")
i_inf = find(lambda s: "'infer.py', '--data', DATA" in s, "infer")
i_chk = find(lambda s: "submission = pd.read_parquet(OUT)" in s and "open_pool.parquet" in s, "infer check")
i_v1 = find(lambda s: "V1 stage: likelihood of the test" in s, "V1 stage")
i_v2 = find(lambda s: "APEX GRANDMASTER V2" in s, "APEX V2")
i_audit = find(lambda s: "variant-proof.json" in s, "audit")
assert i_c1 < i_setup < i_run < i_inf < i_chk < i_v1 < i_v2 < i_audit == len(C) - 2 and C[-1]["cell_type"] == "markdown"


def patch(i, old, new):
    s = src(i)
    assert s.count(old) == 1, (i, old)
    C[i]["source"] = s.replace(old, new)


OUT_OLD = "OUT = '/kaggle/working/submission.parquet'"
OUT_NEW = "OUT = '/kaggle/working/holdout_pred.parquet'   # ours (ntl-conf): never a submission"
patch(i_c1, OUT_OLD, OUT_NEW)
patch(i_inf, OUT_OLD, OUT_NEW)
patch(i_setup,
      "    DATA = next(p for p in ['/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'] if os.path.exists(p + '/train.csv'))\n"
      "    FAST_COMMIT = os.getenv('KAGGLE_IS_COMPETITION_RERUN') is None and len(pd.read_csv(DATA + '/test.csv')) < 50   # ours: the scoring rerun never takes the fast path\n",
      "    DATA = HOLD_DATA   # ours (ntl-conf): the hold-out folder (train.csv without the held-out prompts, test.csv = hold-out)\n"
      "    FAST_COMMIT = False\n")
for i in range(len(C)):
    assert "/kaggle/working/submission.parquet" not in src(i), i   # infer.py's argparse default is overridden by --out OUT

conf_src = open(os.path.join(HERE, "ours_conf.py"), encoding="utf-8").read()
compile(conf_src, "ours_conf.py", "exec")

cell_h0 = """# ==== ours (yasunorim): ntl-conf hold-out, part 1 - the hold-out stands in for the test ====
import os as _hos, sys as _hsys, time as _htime, json as _hjson, shutil as _hsh
import numpy as _hnp
import pandas as pd
from pathlib import Path as _HPath
assert _hos.getenv('KAGGLE_IS_COMPETITION_RERUN') is None, 'ntl-conf is a diagnostic kernel: it must never be scored'
HOLD_T0 = _htime.time(); HOLD_STAGES = []
HOLD_K, HOLD_FOLD, HOLD_KEEP, HOLD_SEED = __K__, __FOLD__, __KEEP__, __SEED__
_HOLD_DIR = _HPath('/kaggle/temp/ntlconf'); _HOLD_DIR.mkdir(parents=True, exist_ok=True)
(_HOLD_DIR / 'ours_conf.py').write_text(__CONF__)
_hsys.path.insert(0, str(_HOLD_DIR))
import ours_conf as _oc
HOLD_REAL_DATA = DATA
_htr = pd.read_csv(_hos.path.join(HOLD_REAL_DATA, 'train.csv'), dtype={'id': str, 'prompt_id': str})
HOLD_FIT, HOLD = _oc.hold_frames(_htr, HOLD_K, HOLD_FOLD, HOLD_SEED, HOLD_KEEP)
HOLD_LABELS = sorted(_htr.model.unique())
assert len(HOLD_LABELS) == 18 and set(HOLD.model) <= set(HOLD_LABELS) and set(HOLD_FIT.model) == set(HOLD_LABELS)
HOLD_DATA = '/kaggle/temp/ntlconf-data'
_hsh.rmtree(HOLD_DATA, ignore_errors=True); _hos.makedirs(HOLD_DATA)
for _f in _hos.listdir(HOLD_REAL_DATA):
    if _f not in ('train.csv', 'test.csv'):
        _hos.symlink(_hos.path.join(HOLD_REAL_DATA, _f), _hos.path.join(HOLD_DATA, _f))
HOLD_FIT.to_csv(_hos.path.join(HOLD_DATA, 'train.csv'), index=False)
HOLD[['id', 'text']].to_csv(_hos.path.join(HOLD_DATA, 'test.csv'), index=False)
# read back exactly as the stack reads them
_rt = pd.read_csv(_hos.path.join(HOLD_DATA, 'train.csv')); _rq = pd.read_csv(_hos.path.join(HOLD_DATA, 'test.csv'), dtype={'id': str})
assert len(_rt) == len(HOLD_FIT) and _rt.id.astype(str).tolist() == HOLD_FIT.id.tolist() and _rt.text.fillna('').tolist() == HOLD_FIT.text.fillna('').tolist()
assert _rq.id.tolist() == HOLD.id.tolist() and _rq.text.fillna('').tolist() == HOLD.text.fillna('').tolist()
assert not set(_rt.prompt_id.astype(str)) & set(HOLD.prompt_id) and not set(_rt.id.astype(str)) & set(HOLD.id)
DATA = HOLD_DATA
V1_TEST_CSV = _hos.path.join(HOLD_DATA, 'test.csv')
FAST_COMMIT = False
if _hos.path.exists(OUT):
    _hos.remove(OUT)   # cell 1's visible-sample placeholder
_hn = len(HOLD)
print(f'HOLD-OUT: fold {HOLD_FOLD}/{HOLD_K} seed {HOLD_SEED} keep {HOLD_KEEP}: {_hn} rows from {HOLD.prompt_id.nunique()} prompts '
      f'as the test; fitted parts see {len(HOLD_FIT)} train rows from {HOLD_FIT.prompt_id.nunique()} prompts', flush=True)
print('hold-out rows per class:', HOLD.model.value_counts().reindex(HOLD_LABELS).to_dict(), flush=True)
print(f'rough runtime guess (T4 x2): {1.2 + 6.8 * _hn / 3600:.1f} h (fixed loads ~1.2 h + ~6.8 s per row, from the 9 h / ~4,000-row scoring run)', flush=True)


def _hold_stage(name):
    _now = _htime.time() - HOLD_T0
    _prev = HOLD_STAGES[-1][1] if HOLD_STAGES else 0.0
    HOLD_STAGES.append((name, _now))
    print(f'[HOLD] stage {name} done: took {_now - _prev:7.0f} s, elapsed {_now:7.0f} s ({_now / 3600:.2f} h)', flush=True)
"""
cell_h0 = (cell_h0.replace("__K__", repr(K)).replace("__FOLD__", repr(FOLD)).replace("__KEEP__", repr(KEEP))
           .replace("__SEED__", repr(SEED)).replace("__CONF__", repr(conf_src)))

cell_t_setup = """# ==== ours (ntl-conf): timer ====
_hold_stage('setup (assets, prefit unpack)')
"""

cell_tee = """# ==== ours (ntl-conf): same run() as above, plus a copy of every line in /kaggle/working/hold_infer.log ====
if not FAST_COMMIT:
    HOLD_LOG = '/kaggle/working/hold_infer.log'
    open(HOLD_LOG, 'w').close()

    def run(cmd, env=None):
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
        with open(HOLD_LOG, 'a') as _lf:
            for line in proc.stdout:
                _lf.write(line); _lf.flush()
                if not re.search(r'Warning|warn', line):
                    print(line, end='')
        return proc.wait()
"""

cell_snap_infer = """# ==== ours (ntl-conf): timer + snapshot of the infer.py decision (blend, GSQ, native, sinkhorn) ====
_hold_stage('infer.py (readers, gauss heads, GSQ 27B, native q8)')
HOLD_PRED = {}
_hs = pd.read_parquet(OUT); _hs['id'] = _hs.id.astype(str)
assert _hs.id.tolist() == HOLD.id.tolist() and _hs.model.isin(HOLD_LABELS).all()
HOLD_PRED['infer'] = _hs.model.to_numpy()
# written now as well, so a later failure (V1 asserts its exit code) still leaves a result
_cm0 = _oc.confusion(HOLD.model.to_numpy(), HOLD_PRED['infer'], HOLD_LABELS)
_cm0.to_csv('/kaggle/working/conf_matrix_infer.csv'); _oc.per_class(_cm0).to_csv('/kaggle/working/per_class_infer.csv')
_oc.top_pairs(_cm0, 20).to_csv('/kaggle/working/top_pairs_infer.csv', index=False)
pd.DataFrame({'id': HOLD.id.values, 'prompt_id': HOLD.prompt_id.values, 'true': HOLD.model.values,
              'pred_infer': HOLD_PRED['infer']}).to_csv('/kaggle/working/oof_pred_infer.csv', index=False)
print(f"[HOLD] balanced accuracy after infer.py: {_oc.balanced_accuracy(HOLD.model.to_numpy(), HOLD_PRED['infer'], HOLD_LABELS):.4f}", flush=True)
"""

cell_snap_v1 = """# ==== ours (ntl-conf): timer + snapshot after the V1 GLM likelihood stage ====
_hold_stage('V1 GLM likelihood (PB115)')
_hs = pd.read_parquet(OUT); _hs['id'] = _hs.id.astype(str)
assert _hs.id.tolist() == HOLD.id.tolist() and _hs.model.isin(HOLD_LABELS).all()
HOLD_PRED['v1'] = _hs.model.to_numpy()
try:
    HOLD_V1_STATUS = _hjson.loads((V1_OUT / 'report.json').read_text()).get('status')
except Exception as _e:
    HOLD_V1_STATUS = 'no report: ' + repr(_e)
print(f"[HOLD] V1 status {HOLD_V1_STATUS}; balanced accuracy after V1: {_oc.balanced_accuracy(HOLD.model.to_numpy(), HOLD_PRED['v1'], HOLD_LABELS):.4f}", flush=True)
"""

cell_t_v2 = """# ==== ours (ntl-conf): timer ====
_hold_stage('APEX V2 (sibling residual, typography, GPT family update)')
"""

cell_eval = """# ==== ours (yasunorim): ntl-conf hold-out, part 2 - confusion of the stack on the held-out prompts ====
import glob as _hglob, re as _hre
_W = '/kaggle/working'
_y = HOLD.model.to_numpy(); _n = len(HOLD)
_fin = pd.read_parquet(OUT); _fin['id'] = _fin.id.astype(str)
assert len(_fin) == _n, f'row count {len(_fin)} != hold-out {_n}'
assert _fin.id.tolist() == HOLD.id.tolist(), 'id order differs from the hold-out'
_empty = int(_fin.model.isna().sum() + (_fin.model.astype(str).str.strip() == '').sum())
assert _empty == 0, f'{_empty} empty predictions'
assert _fin.model.isin(HOLD_LABELS).all(), 'unknown labels predicted'
HOLD_PRED['final'] = _fin.model.to_numpy()

# exceptions / fallbacks the stack swallowed (it prints them and goes on)
_pat = _hre.compile(r'FAILED|SKIPPED|Traceback|Error|fallback|refusing|left out')
_bad = [l.rstrip() for l in open(HOLD_LOG)] if _hos.path.exists(HOLD_LOG) else ['(no infer log)']
_bad = [l for l in _bad if _pat.search(l) and 'members failed: none' not in l]
print(f'[HOLD] exceptions / fallbacks in the infer.py log: {len(_bad)}', flush=True)
for _l in _bad[:40]:
    print('   ', _l[:300], flush=True)
print(f'[HOLD] V1 status: {globals().get("HOLD_V1_STATUS")}', flush=True)

# per-row table: true, stage predictions, the stack's scores
_oof = pd.DataFrame({'id': HOLD.id.values, 'prompt_id': HOLD.prompt_id.values, 'true': _y,
                     'pred': HOLD_PRED['final'], 'pred_infer': HOLD_PRED.get('infer'), 'pred_v1': HOLD_PRED.get('v1'),
                     'n_chars': HOLD.text.fillna('').str.len().values})
try:
    with _hnp.load(FINAL_LOGITS) as _z:
        assert _z['ids'].astype(str).tolist() == HOLD.id.tolist()
        _zl = list(_z['labels'].astype(str)); _L = _hnp.asarray(_z['logits'], _hnp.float64)[:, [_zl.index(l) for l in HOLD_LABELS]]
    _L = _L - _hnp.logaddexp.reduce(_L, axis=1, keepdims=True)
    for _j, _l in enumerate(HOLD_LABELS):
        _oof['s_' + _l] = _hnp.exp(_L[:, _j]).astype(_hnp.float32)   # infer.py's final probabilities (before V1 / V2)
except Exception as _e:
    print('[HOLD] no infer scores:', repr(_e), flush=True)
try:
    with _hnp.load('/kaggle/temp/prefix-votes.npz', allow_pickle=False) as _v:
        assert _v['ids'].astype(str).tolist() == HOLD.id.tolist()
        _oof['v1_selected'] = _v['sel_mask'] if 'sel_mask' in _v else False
except Exception as _e:
    print('[HOLD] no V1 votes:', repr(_e), flush=True)
_PF = globals().get('P_final')
if _PF is not None and _hnp.shape(_PF) == (_n, 18) and list(globals().get('labels', [])) == HOLD_LABELS:
    for _j, _l in enumerate(HOLD_LABELS):
        _oof['p_' + _l] = _hnp.asarray(_PF)[:, _j].astype(_hnp.float32)   # APEX V2 probabilities (before the GPT family update)
_oof.to_parquet(_W + '/oof_pred.parquet', index=False)

# confusion, per class, top pairs - final decision; the same for the two earlier snapshots with a suffix
for _tag in [t for t in ('final', 'infer', 'v1') if HOLD_PRED.get(t) is not None]:
    _sfx = '' if _tag == 'final' else '_' + _tag
    _cm = _oc.confusion(_y, HOLD_PRED[_tag], HOLD_LABELS)
    assert int(_cm.to_numpy().sum()) == _n
    _cm.to_csv(_W + f'/conf_matrix{_sfx}.csv')
    _oc.per_class(_cm).to_csv(_W + f'/per_class{_sfx}.csv')
    _oc.top_pairs(_cm, 20).to_csv(_W + f'/top_pairs{_sfx}.csv', index=False)

_cm = _oc.confusion(_y, HOLD_PRED['final'], HOLD_LABELS)
_pc = _oc.per_class(_cm); _tp = _oc.top_pairs(_cm, 20)
_ba = _oc.balanced_accuracy(_y, HOLD_PRED['final'], HOLD_LABELS)
from sklearn.metrics import balanced_accuracy_score as _bas
assert abs(_ba - _bas(_y, HOLD_PRED['final'])) < 1e-9, 'scorer disagrees with sklearn'
_maj, _rnd = _oc.baselines(_y, HOLD_LABELS)
_stages = {k: HOLD_PRED[k] for k in ('infer', 'v1', 'final') if HOLD_PRED.get(k) is not None}
_ci = _oc.group_boot(_y, _stages, HOLD.prompt_id.to_numpy(), HOLD_LABELS)
print('=' * 100, flush=True)
print(f'[HOLD] rows {_n}, prompts {HOLD.prompt_id.nunique()}, classes {len(set(_y))}, empty predictions {_empty}, '
      f'log exceptions {len(_bad)}, V1 {globals().get("HOLD_V1_STATUS")}', flush=True)
print(f'[HOLD] BALANCED ACCURACY final {_ba:.4f}  (95% prompt bootstrap {_ci["final"][0]:.4f}..{_ci["final"][1]:.4f})', flush=True)
print(f'[HOLD] baselines: majority class {_maj:.4f}, uniform random {_rnd:.4f} (1/18 = {1 / 18:.4f})', flush=True)
for _k, _v in _stages.items():
    print(f'[HOLD]   stage {_k:6s} {_oc.balanced_accuracy(_y, _v, HOLD_LABELS):.4f}  CI {_ci[_k][0]:.4f}..{_ci[_k][1]:.4f}', flush=True)
for _k, _v in _ci.items():
    if ' - ' in _k:
        print(f'[HOLD]   {_k}: 95% {_v[0]:+.4f}..{_v[1]:+.4f}', flush=True)
print(_pc.to_string(), flush=True)
print(_tp.to_string(), flush=True)
print('[HOLD] note: readers trained on the full train (LoRA heads, DeBERTa, prefit SVC/TF-IDF, GSQ, native folds, 54-feature '
      'll_model) have seen these rows; their errors here are in-sample (an optimistic floor of the confusion).', flush=True)

# what the frozen readers say about their own training data (to judge that leak)
_prov = {}
_cands = [(_n_, _d_) for _n_, _d_ in [('prefit', globals().get('PREFIT')), ('native', globals().get('NATIVE')), ('deb', globals().get('DEB')),
                                       ('n14b', globals().get('N14B')), ('q25_14', globals().get('Q25_14')), ('oq1', globals().get('OQ1')),
                                       ('oq4', globals().get('OQ4')), ('gsq', globals().get('GSQ_ASSETS')), ('pb115', globals().get('PB115_DIR'))] if _d_]
_cands += [(f'adapter:{_hos.path.basename(_d_)}', _d_) for _d_ in (globals().get('AQ14V5', []) + globals().get('AQ8V5', []) + globals().get('ALL8V5', []))]
for _nm, _d in _cands:
    for _p in sorted(_hglob.glob(_hos.path.join(_d, '*.json')))[:6] + sorted(_hglob.glob(_hos.path.join(_d, '*', '*.json')))[:6]:
        try:
            if _hos.path.getsize(_p) > 2_000_000:
                continue
            _j = _hjson.load(open(_p))
            _flat = _hjson.dumps(_j)
            _keys = list(_j)[:40] if isinstance(_j, dict) else type(_j).__name__
            _hits = sorted(set(_hre.findall(r'"([^"]*(?:fold|prompt|split|train|valid|oof|holdout|group)[^"]*)"', _flat, flags=_hre.I)))[:40]
            _prov[f'{_nm}:{_p}'] = {'keys': _keys, 'leak_words': _hits}
        except Exception as _e:
            _prov[f'{_nm}:{_p}'] = repr(_e)[:200]
_HPath(_W + '/reader_provenance.json').write_text(_hjson.dumps(_prov, indent=1, default=str))
_hold_stage('evaluation')
_HPath(_W + '/stage_times.json').write_text(_hjson.dumps(HOLD_STAGES))
_HPath(_W + '/hold_meta.json').write_text(_hjson.dumps(dict(k=HOLD_K, fold=HOLD_FOLD, seed=HOLD_SEED, keep_frac=HOLD_KEEP, rows=_n,
    prompts=sorted(HOLD.prompt_id.unique().tolist()), fit_rows=len(HOLD_FIT), balanced_accuracy=_ba, ci=_ci,
    baseline_majority=_maj, baseline_random=_rnd, log_exceptions=len(_bad), v1_status=globals().get('HOLD_V1_STATUS')), indent=1, default=str))
# this kernel is never submitted: no submission file may be left behind
for _p in (_W + '/submission.parquet',):
    if _hos.path.exists(_p):
        _hos.remove(_p)
assert not _hos.path.exists(_W + '/submission.parquet')
print('[HOLD] wrote', sorted(_hos.path.basename(p) for p in _hglob.glob(_W + '/*') if _hre.search(r'conf_matrix|per_class|top_pairs|oof_pred|provenance|stage_times|hold_', p)), flush=True)
"""

cells = dict(h0=cell_h0, t_setup=cell_t_setup, tee=cell_tee, snap_infer=cell_snap_infer, snap_v1=cell_snap_v1,
             t_v2=cell_t_v2, eval=cell_eval)
for k, c in cells.items():
    compile(c, k, "exec")
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
# insert from the back so the earlier indices stay valid
C.insert(i_audit + 1, code(cell_eval))
C.insert(i_v2 + 1, code(cell_t_v2))
C.insert(i_v1 + 1, code(cell_snap_v1))
C.insert(i_chk + 1, code(cell_snap_infer))
C.insert(i_run + 1, code(cell_tee))
C.insert(i_setup + 1, code(cell_t_setup))
C.insert(i_c1 + 1, code(cell_h0))
C.insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "# ntl-conf-1 — ours (yasunorim): where does the public 0.730 stack confuse classes? (diagnostic, never submitted)\n\n"
    "**Base (unchanged pipeline):** [0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote](https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote) "
    "by **lightningv08**, version 34, and everything it builds on and credits (see its *Credits and sources* cell at the end; "
    "the same data, model and notebook sources are attached).\n\n"
    f"**What we changed:** train prompts are split into {K} class-balanced groups of prompts; group {FOLD} (seed {SEED}, "
    f"keep fraction {KEEP}) is written as the test, and train.csv without those prompts as the train, so every part the stack "
    "fits at run time (gaussian heads, the PB115 GLM classifier, the sibling residual, the class prior) never sees them. "
    "The stack then runs unchanged on that folder (three one-line path patches: the output file and the data folder), and "
    "our last cell writes the confusion matrix, per-class recall/precision, the 20 most confused pairs and per-row "
    "predictions with the stack's scores to /kaggle/working. No submission file is written."})
for c in C:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
json.dump(nb, open(os.path.join(HERE, "main.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(HERE, "..", "ntl2", "kernel-metadata.json"), encoding="utf-8"))
meta.update(id="yasunorim/ntl-conf-1", title="ntl-conf-1", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
            machine_shape="NvidiaTeslaT4", code_file="main.ipynb", kernel_type="notebook")
assert meta["competition_sources"] == ["name-that-llm"]
json.dump(meta, open(os.path.join(HERE, "kernel-metadata.json"), "w", encoding="utf-8"), indent=1)
print("built main.ipynb (ntl-conf-1) K", K, "fold", FOLD, "keep", KEEP, "seed", SEED, "cells", len(C))
