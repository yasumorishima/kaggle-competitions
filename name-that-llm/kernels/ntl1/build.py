# Build main.ipynb = lightningv08 "0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote" v34 (base_l730.ipynb, unchanged copy of
# the Kaggle API pull, credited in the notebook) + ours: a last cell, the "pair pull" (ours_pair.py): two test passages that
# are mutual char n-gram nearest neighbours with a cosine above the train 99.9 % same-prompt quantile pool their final
# scores, so a model that wrote two passages for one prompt is read twice. Fail-closed. usage: python3 build.py [A] [beta]
# (12-04: the per-prompt Hungarian of the earlier ntl1 was dropped: LB pair ntl0-argmax 0.424 vs ntl0-assign 0.366.)
import json, os, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
A = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6
BETA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
raw = open(os.path.join(HERE, "base_l730.ipynb"), encoding="utf-8").read()
assert hashlib.sha256(raw.encode()).hexdigest() == "79bd0c330450898b6b3d131ef4435946ca4566ecd282069fd3595196593e4999"
nb = json.loads(raw)
C = nb["cells"]
src = lambda i: "".join(C[i]["source"])
# the last cell, right after the post-processing stage (before the visible-sample check and the ID audit)
i33 = [i for i, c in enumerate(C) if "APEX GRANDMASTER V2" in src(i)]
assert len(i33) == 1
fn = open(os.path.join(HERE, "ours_pair.py"), encoding="utf-8").read()
cell = fn + f"""

OURS_A, OURS_BETA = {A!r}, {BETA!r}
if FAST_COMMIT:   # the saved version skips the pipeline: check the functions on a toy case instead
    _tr = pd.read_csv(os.path.join(DATA, 'train.csv'))
    _tt = list(pd.read_csv(V1_TEST_CSV).text.fillna('').astype(str))
    _tt = _tt + [_tt[0] + ' Indeed.']
    _p, _t, _n = ours_pairs(_tr.text.fillna('').astype(str).values, _tr.prompt_id.values, _tt)
    assert _n >= 1 and _p[0] == len(_tt) - 1, (_p, _t, _n)
    _L = _np.log(_np.full((len(_tt), 18), 1 / 18)); _L[0, 3] = 0.0; _L[-1, 3] = 0.0
    _new, _ch = ours_pull(_L, _np.zeros(len(_tt), int), _p, a=OURS_A, beta=OURS_BETA)
    print('ours_pair toy check ok, threshold', round(_t, 4), _p.tolist(), _new.tolist(), flush=True)
elif time.time() - NB_T0 > 8.9 * 3600:
    print('OURS PAIR SKIPPED: no time left', flush=True)
else:
    try:
        _sub = pd.read_parquet(OUT)
        _z = _np.load(FINAL_LOGITS)
        _labels = [str(x) for x in _z['labels']]
        _pos = {{k: j for j, k in enumerate(_z['ids'].astype(str))}}
        _te = pd.read_csv(V1_TEST_CSV, dtype={{'id': str}})
        _tr = pd.read_csv(os.path.join(DATA, 'train.csv'))
        assert len(_pos) == len(_sub) == len(_te) and set(_sub.id.astype(str)) == set(_pos) == set(_te.id)
        _txt = dict(zip(_te.id, _te.text.fillna('').astype(str)))
        _ids = _sub.id.astype(str).tolist()
        _idx = _np.array([_pos[k] for k in _ids])
        _L = _np.asarray(_z['logits'], dtype=_np.float64)[_idx]
        _cur = _np.array([_labels.index(m) for m in _sub.model])
        _p, _t, _n = ours_pairs(_tr.text.fillna('').astype(str).values, _tr.prompt_id.values, [_txt[k] for k in _ids])
        _new, _changed = ours_pull(_L, _cur, _p, a=OURS_A, beta=OURS_BETA)
        _sub['model'] = [_labels[j] for j in _new]
        assert _sub.model.isin(_labels).all() and _sub.id.is_unique
        _sub.to_parquet(OUT, index=False)
        print(f'OURS PAIR: threshold {{_t:.4f}}, pairs {{_n}}, A {{OURS_A}}, beta {{OURS_BETA}}, rows changed {{_changed}} of {{len(_sub)}}', flush=True)
    except Exception as _e:
        print('OURS PAIR FAILED -> submission as is', repr(_e), flush=True)
"""
C.insert(i33[0] + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell})
C.insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "# ntl1 (yasunorim)\n\nBase: [0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote](https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote) "
    "by lightningv08, version 34, and everything it credits (its cells below, unchanged; see its Credits and sources cell). "
    "Ours: one last cell, the pair pull. Two test passages that are each other's nearest neighbour in char n-gram space, with a cosine "
    "above the 99.9 % quantile of two different models answering the same train prompt, pool their final scores "
    f"(own score + {A} x partner's score, with a bonus of {BETA} for the label the later stages chose). Our own LB pair showed that a "
    "recovered prompt group of the test repeats models; if one model wrote two passages for one prompt, it is read twice. "
    "Fail-closed: any error leaves the submission as the base wrote it."})
for c in C:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
json.dump(nb, open(os.path.join(HERE, "main.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("built main.ipynb A", A, "beta", BETA, "cells", len(C))
