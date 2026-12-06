# Build main.ipynb (yasunorim/ntl2-cover) = lightningv08 "0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote" v34
# (../ntl1/base_l730.ipynb, unchanged copy of the Kaggle API pull, credited in the notebook; the same base as ntl1-rel)
# + ours (#33, three parts from the 12-05 raw-data review, scratchpad rda_ntl1205 and rda_ntl1205/pool):
#   (1) svc4 refit on train + a much larger share of the open pool (POOL_CAP rows of 245k; the stack's prefit svc4 saw a
#       24k matched draw). Hypothesis: the pool is filtered against train prompts but not against the hidden test prompts,
#       so more pool rows cover more test topics (same-topic rows: +0.024 [+0.013, +0.034] on our grouped CV).
#   (2) label clean-up of that SVC for kimi-k3 / gemini-3.7-flash / glm-5.3 / glm-5.3-flash (external labels near chance;
#       half train-only SVC): +0.0059 [-0.001, +0.013] on our base.
#   (3) topic-matched retrieval head (on-topic pool passages, per-model max style cosine): w 0.25 on z-scored decisions,
#       +0.0056 [-0.001, +0.010] on our base.
# Two added cells, as in ntl1:
#   A. before the stack's infer.py run: start ours_cover.py as a niced background CPU process (POOL_CAP rows, RLIMIT_AS
#      MEM_GB so it fails itself instead of the OOM killer picking a stack process). In the saved (fast) version it runs
#      synchronously on the visible sample with a 3,000-row pool and checks the file.
#   B. after the stack's last post-processing cell ("APEX GRANDMASTER V2"):
#        S' = log P_final + SVC_W * (LS_new - LS_old) + W_RET * gap(S)/gap(DZ) * K
#      SVC_W = 12 / 9: the stack sums its votes (svc4 x 12) and divides by the number of active members (9) before the
#      softmax, so swapping svc4 moves log P by about 12/9 x the change of its log-softmax. The retrieval weight 0.25 was
#      measured on z-scored SVC decisions (median top-1/top-2 gap of DZ), so it is rescaled by the stack's own gap.
#      Same guards as ntl1: only rows whose label is the argmax of P_final (rule-set labels stay), never GLM /
#      likelihood-protected rows, never into a class the stack's typographic invariants forbid; any error, a late
#      background process (8.7 h after the stack's clock starts) or > 25 % rows changed keeps the stack's own submission.parquet.
# usage: python3 build.py [POOL_CAP] [MEM_GB]  -> writes main.ipynb and kernel-metadata.json next to this file
import json, os, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
POOL_CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 80000
MEM_GB = float(sys.argv[2]) if len(sys.argv) > 2 else 14.0
SVC_W, W_RET = 12.0 / 9.0, 0.25
raw = open(os.path.join(HERE, "..", "ntl1", "base_l730.ipynb"), encoding="utf-8").read()
assert hashlib.sha256(raw.encode()).hexdigest() == "79bd0c330450898b6b3d131ef4435946ca4566ecd282069fd3595196593e4999"
nb = json.loads(raw)
C = nb["cells"]
src = lambda i: "".join(C[i]["source"])
i_run = [i for i, c in enumerate(C) if "def run(cmd, env=None)" in src(i)]
i_inf = [i for i, c in enumerate(C) if "'infer.py', '--data', DATA" in src(i)]
i_v2 = [i for i, c in enumerate(C) if "APEX GRANDMASTER V2" in src(i)]
i_rd = [i for i, c in enumerate(C) if src(i).startswith("%%writefile ntl660_readout.py")]
assert len(i_run) == len(i_inf) == len(i_v2) == len(i_rd) == 1 and i_rd[0] < i_run[0] < i_inf[0] < i_v2[0]
cover_src = open(os.path.join(HERE, "ours_cover.py"), encoding="utf-8").read()
compile(cover_src, "ours_cover.py", "exec")

cell_a = f"""# ==== ours (yasunorim): cover head, part 1 of 2 - start the background process (see ours_cover.py text below) ====
import glob as _oglob, os as _oos, subprocess as _osp, sys as _osys
from pathlib import Path as _OPath
_OURS_DIR = _OPath('/kaggle/temp/ours_cover')
_OURS_NPZ = str(_OURS_DIR / 'cover.npz'); _OURS_LOG = '/kaggle/working/ours_cover.log'
_OURS_PROC = None
try:
    _OURS_DIR.mkdir(parents=True, exist_ok=True)
    (_OURS_DIR / 'ours_cover.py').write_text({cover_src!r})
    if _oos.path.exists(_OURS_NPZ):
        _oos.remove(_OURS_NPZ)
    _ours_pool = sorted(_oglob.glob('/kaggle/input/**/ntl_open_pool.parquet', recursive=True))[0]
    _ours_cmd = [_osys.executable, '-u', str(_OURS_DIR / 'ours_cover.py'), '--train', _oos.path.join(DATA, 'train.csv'),
                 '--test', _oos.path.join(DATA, 'test.csv'), '--pool', _ours_pool, '--out', _OURS_NPZ,
                 '--pool_cap', str(3000 if FAST_COMMIT else {POOL_CAP}), '--mem_gb', '{MEM_GB}',
                 '--prefit', '' if FAST_COMMIT else PREFIT, '--readout_dir', _oos.getcwd()]
    _ours_env = dict(_oos.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if FAST_COMMIT:   # the saved version: run it now on the visible sample with a small pool and check the file
        _r = _osp.run(_ours_cmd, env=_ours_env, capture_output=True, text=True, timeout=1800)
        print(_r.stdout[-2000:], _r.stderr[-2000:], flush=True)
        import numpy as _onp
        with _onp.load(_OURS_NPZ) as _z:
            _nt = len(pd.read_csv(_oos.path.join(DATA, 'test.csv')))
            assert _r.returncode == 0 and all(_z[k].shape == (_nt, 18) and _onp.isfinite(_z[k]).all() for k in ('LS_new', 'LS_old', 'DZ', 'K'))
        print('ours cover: background part smoke ok', flush=True)
    else:
        _OURS_PROC = _osp.Popen(_ours_cmd, env=_ours_env, stdout=open(_OURS_LOG, 'w'), stderr=_osp.STDOUT,
                                preexec_fn=lambda: _oos.nice(19))
        print('ours cover: background process started, pid', _OURS_PROC.pid, flush=True)
except Exception as _e:
    if FAST_COMMIT:
        raise
    _OURS_PROC = None
    print('OURS COVER NOT STARTED -> the stack submission will be kept:', repr(_e), flush=True)
"""

cell_b = f"""# ==== ours (yasunorim): cover head, part 2 of 2 - add the refit/cleaned svc4 change and the retrieval head ====
import time as _otime
import numpy as _onp
OURS_SVC_W = {SVC_W!r}; OURS_W_RET = {W_RET!r}
_OURS_SPACED_OK = {{'claude-opus-4-6', 'claude-opus-5', 'glm-5.3', 'glm-5.3-flash'}}


def ours_allowed(texts, labs):
    # (n, K) bool: classes the stack's typographic invariants (APEX V2 cell) allow for each passage
    labs = list(labs)
    spaced_bad = _onp.array([l not in _OURS_SPACED_OK for l in labs])
    curly_bad = _onp.array([l.startswith('claude-') or l.startswith('glm-') for l in labs])
    em_bad = _onp.array([l.startswith('gemini-') for l in labs])
    A = _onp.ones((len(texts), len(labs)), bool)
    for i, t in enumerate(texts):
        if ' — ' in t: A[i] &= ~spaced_bad
        if any(c in t for c in ('’', '‘', '“', '”')): A[i] &= ~curly_bad
        if '—' in t: A[i] &= ~em_bad
    return A


def _ogap(M):
    s = _onp.sort(_onp.asarray(M, _onp.float64), 1)
    return float(_onp.median(s[:, -1] - s[:, -2]))


def ours_cover_apply(S, LS_new, LS_old, DZ, K, cur, elig, allowed, svc_w, w_ret):
    # S: stack log-probs -> new labels (only eligible rows with an allowed class move); returns (labels, retrieval weight)
    S = _onp.asarray(S, _onp.float64)
    assert S.shape == LS_new.shape == LS_old.shape == DZ.shape == K.shape == allowed.shape and S.shape[0] == len(cur) == len(elig)
    for M in (S, LS_new, LS_old, DZ, K):
        assert _onp.isfinite(M).all()
    wr = w_ret * _ogap(S) / max(_ogap(DZ), 1e-6)
    T = _onp.where(allowed, S + svc_w * (LS_new - LS_old) + wr * K, -_onp.inf)
    ok = elig & allowed.any(1)
    new = cur.copy()
    new[ok] = T[ok].argmax(1)
    return new, wr


if FAST_COMMIT:   # the saved version: check the combination on toy arrays
    _labs = sorted(pd.read_csv(os.path.join(DATA, 'train.csv')).model.unique())
    _rng = _onp.random.default_rng(0); _n = 200
    _S = _onp.log(_onp.clip(_onp.random.default_rng(1).dirichlet(_onp.ones(18) * .3, _n), 1e-15, 1))
    _a, _b, _d, _k = (_rng.normal(size=(_n, 18)) for _ in range(4))
    _tx = ['a — b' if i % 3 == 0 else 'x’y' if i % 3 == 1 else 'plain' for i in range(_n)]
    _al = ours_allowed(_tx, _labs); _cur = _onp.where(_al, _S, -_onp.inf).argmax(1); _el = _rng.random(_n) < .7
    _new, _wr = ours_cover_apply(_S, _a, _b, _d, _k, _cur, _el, _al, OURS_SVC_W, OURS_W_RET)
    assert (_new[~_el] == _cur[~_el]).all() and _al[_onp.arange(_n), _new].all()
    assert (ours_cover_apply(_S, _a, _a, _d, _k * 0, _cur, _el, _al, OURS_SVC_W, OURS_W_RET)[0] == _cur).all()
    print('ours cover: combination toy check ok, changed', int((_new != _cur).sum()), 'of', _n, 'w_ret', round(_wr, 3), flush=True)
else:
    try:
        _proc = globals().get('_OURS_PROC')
        assert _proc is not None, 'background process was not started'
        _deadline = globals().get('NB_T0', _otime.time()) + 8.7 * 3600
        while _proc.poll() is None and _otime.time() < _deadline:
            _otime.sleep(5)
        if _proc.poll() is None:
            _proc.kill()
            raise RuntimeError('background cover process not finished by 8.7 h')
        assert _proc.returncode == 0, f'background cover process exit code {{_proc.returncode}}'
        print(open(_OURS_LOG).read()[-2000:], flush=True)
        _sub = pd.read_parquet(OUT)
        _te = pd.read_csv(V1_TEST_CSV, dtype={{'id': str}})
        _labs = sorted(pd.read_csv(os.path.join(DATA, 'train.csv')).model.unique())
        _ids = _sub.id.astype(str).tolist(); _n = len(_ids)
        with _onp.load(_OURS_NPZ) as _z:
            assert _z['ids'].tolist() == _ids == _te.id.tolist(), 'id order'
            assert _z['labels'].tolist() == _labs, 'labels'
            _LN, _LO, _DZ, _K = (_onp.asarray(_z[k], _onp.float64) for k in ('LS_new', 'LS_old', 'DZ', 'K'))
            _info = str(_z['info'])
        assert 'old prefit-svc4' in _info, 'prefit svc4 not read: ' + _info
        assert list(_sub.columns) == ['id', 'model'] and _LN.shape == (_n, 18)
        _P = globals().get('P_final')
        if _P is not None and _onp.shape(_P) == (_n, 18) and list(globals().get('labels', [])) == _labs and _onp.isfinite(_P).all():
            _S = _onp.log(_onp.clip(_onp.asarray(_P, _onp.float64), 1e-15, 1.0)); _ssrc = 'P_final'
        else:   # the stack's saved final log-scores (before V1 and the rules)
            with _onp.load(FINAL_LOGITS) as _zf:
                assert _zf['ids'].astype(str).tolist() == _ids
                _zl = list(_zf['labels']); _L = _onp.asarray(_zf['logits'], _onp.float64)[:, [_zl.index(l) for l in _labs]]
            _S = _L - _onp.logaddexp.reduce(_L, axis=1, keepdims=True); _ssrc = 'FINAL_LOGITS'
        _cur = pd.Index(_labs).get_indexer(_sub.model.astype(str)); assert _cur.min() >= 0
        _prot = _onp.isin(_sub.model.astype(str).values, ['glm-5.3', 'glm-5.3-flash'])
        _gm = globals().get('_v1_glm_mask')
        if _gm is not None and _onp.shape(_gm) == (_n,):
            _prot |= _onp.asarray(_gm, bool)
        _elig = (_cur == _S.argmax(1)) & ~_prot
        _al = ours_allowed(_te.text.fillna('').astype(str).tolist(), _labs)
        _new, _wr = ours_cover_apply(_S, _LN, _LO, _DZ, _K, _cur, _elig, _al, OURS_SVC_W, OURS_W_RET)
        _chg = int((_new != _cur).sum())
        print(f'OURS COVER: {{_info}}, scores {{_ssrc}}, gap S {{_ogap(_S):.2f}} DZ {{_ogap(_DZ):.2f}} -> w_ret {{_wr:.3f}}, svc_w {{OURS_SVC_W:.3f}}, '
              f'eligible {{int(_elig.sum())}} of {{_n}} (protected {{int(_prot.sum())}}), rows with retrieval {{int((_onp.abs(_K).sum(1) > 0).sum())}}, '
              f'rows changed {{_chg}}', flush=True)
        assert _chg <= 0.25 * _n, f'too many changes ({{_chg}}), something is off'
        _out = _sub.copy(); _out['model'] = _onp.asarray(_labs)[_new]
        assert _out.model.isin(_labs).all() and _out.id.is_unique and len(_out) == _n and _out.model.notna().all()
        _out.to_parquet(OUT + '.ours.parquet', index=False)
        _chk = pd.read_parquet(OUT + '.ours.parquet')
        assert _chk.id.astype(str).tolist() == _ids and _chk.model.tolist() == _out.model.tolist()
        os.replace(OUT + '.ours.parquet', OUT)
        print(_out.model.value_counts().to_string(), flush=True)
    except Exception as _e:
        print('OURS COVER FAILED -> submission as the stack wrote it:', repr(_e), flush=True)
        try:
            os.remove(OUT + '.ours.parquet')
        except OSError:
            pass
"""
for c in (cell_a, cell_b):
    compile(c, "cell", "exec")
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
C.insert(i_v2[0] + 1, code(cell_b))
C.insert(i_run[0], code(cell_a))
C.insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "# ntl2-cover — ours (yasunorim): the public 0.730 stack + a pool-cover head\n\n"
    "**Base (unchanged):** [0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote](https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote) "
    "by **lightningv08**, version 34, and everything it builds on and credits (its cells below are unchanged; see its "
    "*Credits and sources* cell at the end, and the same data, model and notebook sources are attached). "
    "External passages used by our cells: [name-that-llm-open-pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) "
    "by **crtproduction** (a merge of the community passage datasets it lists, all attached by the base).\n\n"
    "**What we changed:** two added cells, nothing else.\n"
    f"1. Before the stack's inference, a background CPU process (niced, one thread) refits the stack's 4-view SVC on train "
    f"plus {POOL_CAP:,} open-pool passages (the stack's prefit SVC saw a 24k draw), mixes in a train-only SVC for "
    "kimi-k3, gemini-3.7-flash and the two GLM labels (their external labels look unreliable), and scores a retrieval "
    "head: per model, the closest style among pool passages written on the same topic.\n"
    "2. After the stack's last post-processing cell, the change of the SVC vote (12/9 x the log-softmax difference, as the "
    "stack divides its vote sum by the 9 members) and 0.25 x the retrieval head (rescaled to the stack's score gap) are "
    "added to the log of the stack's final probabilities, and the argmax is taken - only on rows whose label is the argmax "
    "of those probabilities (labels set by the stack's rules stay), never on GLM / likelihood-protected rows, and never into "
    "a class the stack's typographic rules forbid. Any error, a late background process or an implausible number of "
    "changes keeps the stack's own submission."})
for c in C:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
json.dump(nb, open(os.path.join(HERE, "main.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(HERE, "..", "ntl1", "kernel-metadata.json"), encoding="utf-8"))
meta.update(id="yasunorim/ntl2-cover", title="ntl2-cover", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
            machine_shape="NvidiaTeslaT4", code_file="main.ipynb", kernel_type="notebook")
assert "crtproduction/name-that-llm-open-pool" in meta["dataset_sources"]
json.dump(meta, open(os.path.join(HERE, "kernel-metadata.json"), "w", encoding="utf-8"), indent=1)
print("built main.ipynb (ntl2-cover) POOL_CAP", POOL_CAP, "MEM_GB", MEM_GB, "cells", len(C),
      "| cover cells before", i_run[0], "and after", i_v2[0], "of the base")
