# Build main.ipynb (yasunorim/ntl1-rel) = lightningv08 "0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote" v34
# (base_l730.ipynb, unchanged copy of the Kaggle API pull, credited in the notebook) + ours: the prompt-relative
# stylometric head "rel" (#29; ntl0-rel LB 0.451 vs ntl0-argmax 0.424 on our own base), in two added cells:
#   A. right after the stack's infer.py has finished (its "submission check" cell): start ours_rel.py as a niced,
#      single-threaded background process (it overlaps the GLM likelihood stage, so it takes no time from the stack):
#      the stack's own Qwen prompt groups (capped_agglo of /kaggle/temp/qgroups/group_emb.npy at 0.70, as infer.py) or
#      ntl0's TF-IDF groups, and H = rel log-proba of each test passage.
#   B. right after the stack's last post-processing cell ("APEX GRANDMASTER V2", which writes the final labels): add
#      REL_W * H to log(P_final) (the stack's final probabilities, typographic masks included) and take the argmax,
#      only on rows whose final label is the argmax of P_final (labels set by a rule are kept), never on GLM/V1-protected
#      rows, never into a class the stack's typographic invariants forbid. Fail-closed: any error, a late background
#      process (8.9 h) or > 25 % rows changed keeps the stack's own submission.parquet untouched.
# REL_W 0.25: our rel_sim.py (#26) with a base strengthened to 0.73 by Gumbel noise (median top-1/top-2 log gap 1.62, 3.4x
# our 0.48, i.e. as sharp as a 0.73 stack) gave w 0.25 +0.028 (true groups) / +0.018 (3 prompts merged), the best of
# 0.1-0.5 in the merged case; scaling w up with sharpness (0.5) did not gain (+0.032 / +0.008). So 0.25 on log-probs.
# (Removed 12-04: the pair pull, LB ntl0-pair 0.423 vs ntl0-argmax 0.424; the per-prompt Hungarian, LB 0.366.)
# usage: python3 build.py [REL_W]   -> writes main.ipynb and kernel-metadata.json next to this file
import json, os, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
REL_W = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
raw = open(os.path.join(HERE, "base_l730.ipynb"), encoding="utf-8").read()
assert hashlib.sha256(raw.encode()).hexdigest() == "79bd0c330450898b6b3d131ef4435946ca4566ecd282069fd3595196593e4999"
nb = json.loads(raw)
C = nb["cells"]
src = lambda i: "".join(C[i]["source"])
i_chk = [i for i, c in enumerate(C) if "print('total', round(time.time() - NB_T0), 's')" in src(i)]
i_v2 = [i for i, c in enumerate(C) if "APEX GRANDMASTER V2" in src(i)]
assert len(i_chk) == 1 and len(i_v2) == 1 and i_chk[0] < i_v2[0]
rel_src = (open(os.path.join(HERE, "..", "..", "tools", "rel_feats.py"), encoding="utf-8").read() + "\n\n"
           + open(os.path.join(HERE, "ours_rel.py"), encoding="utf-8").read())
compile(rel_src, "ours_rel.py", "exec")

cell_a = f"""# ==== ours (yasunorim): rel head, part 1 of 2 - start the background process (see ours_rel.py text below) ====
import os as _oos, subprocess as _osp, sys as _osys
from pathlib import Path as _OPath
_OURS_DIR = _OPath('/kaggle/temp/ours_rel')
_OURS_NPZ = str(_OURS_DIR / 'rel.npz'); _OURS_LOG = '/kaggle/working/ours_rel.log'
_OURS_REL_PROC = None
try:
    _OURS_DIR.mkdir(parents=True, exist_ok=True)
    (_OURS_DIR / 'ours_rel.py').write_text({rel_src!r})
    if _oos.path.exists(_OURS_NPZ):
        _oos.remove(_OURS_NPZ)
    _ours_cmd = [_osys.executable, '-u', str(_OURS_DIR / 'ours_rel.py'), '--train', _oos.path.join(DATA, 'train.csv'),
                 '--test', V1_TEST_CSV, '--emb', '' if FAST_COMMIT else '/kaggle/temp/qgroups/group_emb.npy', '--out', _OURS_NPZ]
    _ours_env = dict(_oos.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if FAST_COMMIT:   # the saved version: run it now on the visible sample and check the file
        _r = _osp.run(_ours_cmd, env=_ours_env, capture_output=True, text=True, timeout=900)
        print(_r.stdout[-2000:], _r.stderr[-2000:], flush=True)
        import numpy as _onp
        with _onp.load(_OURS_NPZ) as _z:
            assert _r.returncode == 0 and _z['H'].shape == (len(pd.read_csv(V1_TEST_CSV)), 18) and _onp.isfinite(_z['H']).all()
        print('ours rel: background part smoke ok', flush=True)
    else:
        _OURS_REL_PROC = _osp.Popen(_ours_cmd, env=_ours_env, stdout=open(_OURS_LOG, 'w'), stderr=_osp.STDOUT,
                                    preexec_fn=lambda: _oos.nice(19))
        print('ours rel: background process started, pid', _OURS_REL_PROC.pid, flush=True)
except Exception as _e:
    if FAST_COMMIT:
        raise
    _OURS_REL_PROC = None
    print('OURS REL NOT STARTED -> the stack submission will be kept:', repr(_e), flush=True)
"""

cell_b = f"""# ==== ours (yasunorim): rel head, part 2 of 2 - add REL_W x rel log-proba to the stack's final probabilities ====
import time as _otime
import numpy as _onp
OURS_REL_W = {REL_W!r}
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


def ours_rel_apply(S, H, cur, elig, allowed, w):
    # S: stack log-probs, H: rel log-probs, cur: stack labels -> new labels (only eligible rows with an allowed class move)
    S = _onp.asarray(S, _onp.float64); H = _onp.asarray(H, _onp.float64)
    assert S.shape == H.shape == allowed.shape and S.shape[0] == len(cur) == len(elig)
    assert _onp.isfinite(S).all() and _onp.isfinite(H).all()
    T = _onp.where(allowed, S + w * H, -_onp.inf)
    ok = elig & allowed.any(1)
    new = cur.copy()
    new[ok] = T[ok].argmax(1)
    return new


if FAST_COMMIT:   # the saved version: check the combination on toy arrays
    _labs = sorted(pd.read_csv(os.path.join(DATA, 'train.csv')).model.unique())
    _rng = _onp.random.default_rng(0); _n = 200
    _S = _onp.log(_onp.clip(_onp.random.default_rng(1).dirichlet(_onp.ones(18) * .3, _n), 1e-15, 1)); _H = _rng.normal(size=(_n, 18)) * 3
    _tx = ['a — b' if i % 3 == 0 else 'x’y' if i % 3 == 1 else 'plain' for i in range(_n)]
    _al = ours_allowed(_tx, _labs); _cur = _onp.where(_al, _S, -_onp.inf).argmax(1); _el = _rng.random(_n) < .7
    _new = ours_rel_apply(_S, _H, _cur, _el, _al, OURS_REL_W)
    assert (_new[~_el] == _cur[~_el]).all() and _al[_onp.arange(_n), _new].all()
    assert (ours_rel_apply(_S, _H, _cur, _el, _al, 0.0) == _cur).all()
    print('ours rel: combination toy check ok, changed', int((_new != _cur).sum()), 'of', _n, flush=True)
else:
    try:
        _proc = globals().get('_OURS_REL_PROC')
        assert _proc is not None, 'background process was not started'
        _deadline = globals().get('NB_T0', _otime.time()) + 8.9 * 3600
        while _proc.poll() is None and _otime.time() < _deadline:
            _otime.sleep(5)
        if _proc.poll() is None:
            _proc.kill()
            raise RuntimeError('background rel process not finished by 8.9 h')
        assert _proc.returncode == 0, f'background rel process exit code {{_proc.returncode}}'
        print(open(_OURS_LOG).read()[-1500:], flush=True)
        _sub = pd.read_parquet(OUT)
        _te = pd.read_csv(V1_TEST_CSV, dtype={{'id': str}})
        _labs = sorted(pd.read_csv(os.path.join(DATA, 'train.csv')).model.unique())
        _ids = _sub.id.astype(str).tolist(); _n = len(_ids)
        with _onp.load(_OURS_NPZ) as _z:
            assert _z['ids'].tolist() == _ids == _te.id.tolist(), 'id order'
            assert _z['labels'].tolist() == _labs, 'labels'
            _H = _onp.asarray(_z['H'], _onp.float64); _gsrc = str(_z['src'])
        assert list(_sub.columns) == ['id', 'model'] and _H.shape == (_n, 18)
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
        _new = ours_rel_apply(_S, _H, _cur, _elig, _al, OURS_REL_W)
        _chg = int((_new != _cur).sum())
        _srt = _onp.sort(_S, 1)
        print(f'OURS REL: groups {{_gsrc}}, scores {{_ssrc}}, median top-1/top-2 log gap {{_onp.median(_srt[:, -1] - _srt[:, -2]):.2f}}, '
              f'eligible {{int(_elig.sum())}} of {{_n}} (protected {{int(_prot.sum())}}), w {{OURS_REL_W}}, rows changed {{_chg}}', flush=True)
        assert _chg <= 0.25 * _n, f'too many changes ({{_chg}}), something is off'
        _out = _sub.copy(); _out['model'] = _onp.asarray(_labs)[_new]
        assert _out.model.isin(_labs).all() and _out.id.is_unique and len(_out) == _n and _out.model.notna().all()
        _out.to_parquet(OUT + '.ours.parquet', index=False)
        _chk = pd.read_parquet(OUT + '.ours.parquet')
        assert _chk.id.astype(str).tolist() == _ids and _chk.model.tolist() == _out.model.tolist()
        os.replace(OUT + '.ours.parquet', OUT)
        print(_out.model.value_counts().to_string(), flush=True)
    except Exception as _e:
        print('OURS REL FAILED -> submission as the stack wrote it:', repr(_e), flush=True)
        try:
            os.remove(OUT + '.ours.parquet')
        except OSError:
            pass
"""
for c in (cell_a, cell_b):
    compile(c, "cell", "exec")
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
C.insert(i_v2[0] + 1, code(cell_b))
C.insert(i_chk[0] + 1, code(cell_a))
C.insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "# ntl1-rel — ours (yasunorim): the public 0.730 stack + a prompt-relative stylometric head\n\n"
    "**Base (unchanged):** [0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote](https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote) "
    "by **lightningv08**, version 34, and everything it builds on and credits (its cells below are unchanged; see its "
    "*Credits and sources* cell at the end, and the same data, model and notebook sources are attached).\n\n"
    "**What we changed:** two added cells, nothing else.\n"
    "1. After the stack's inference (`infer.py`) finishes, a background CPU process (niced, one thread, overlapping the "
    "GLM likelihood stage) computes 64 dense style features of each passage (sentence and word lengths, punctuation and "
    "function-word rates), subtracts the mean of the passage's prompt group (the stack's own Qwen-embedding groups, recomputed "
    "from the embedding file it saves), and scores them with a logistic regression fit on train with features centred by the "
    "true prompt.\n"
    f"2. After the stack's last post-processing cell, {REL_W} x that log-probability is added to the log of the stack's final "
    "probabilities, and the argmax is taken - only on rows whose label is the argmax of those probabilities (labels set by "
    "the stack's rules stay), never on GLM / likelihood-protected rows, and never into a class the stack's typographic rules "
    "forbid. Any error, a late background process or an implausible number of changes keeps the stack's own submission.\n\n"
    "On our own TF-IDF base this head moved the LB from 0.424 to 0.451."})
for c in C:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
json.dump(nb, open(os.path.join(HERE, "main.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(HERE, "kernel-metadata.json"), encoding="utf-8"))
meta.update(id="yasunorim/ntl1-rel", title="ntl1-rel", enable_gpu=True, enable_tpu=False, enable_internet=False,
            machine_shape="NvidiaTeslaT4", code_file="main.ipynb", kernel_type="notebook")
json.dump(meta, open(os.path.join(HERE, "kernel-metadata.json"), "w", encoding="utf-8"), indent=1)
print("built main.ipynb (ntl1-rel) REL_W", REL_W, "cells", len(C), "| rel cells after", i_chk[0], "and", i_v2[0], "of the base")
