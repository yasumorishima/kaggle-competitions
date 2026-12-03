# Build main.ipynb = lightningv08 "0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote" v34 (base_l730.ipynb, unchanged copy of
# the Kaggle API pull, credited in the notebook) + ours: (1) infer.py saves its test prompt groups (one line), (2) a last
# cell re-deals the labels one model per group (ours_assign.py), fail-closed. usage: python3 build.py [beta]
import json, os, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
BETA = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
raw = open(os.path.join(HERE, "base_l730.ipynb"), encoding="utf-8").read()
assert hashlib.sha256(raw.encode()).hexdigest() == "79bd0c330450898b6b3d131ef4435946ca4566ecd282069fd3595196593e4999"
nb = json.loads(raw)
C = nb["cells"]
src = lambda i: "".join(C[i]["source"])
# (1) infer.py: keep the groups
i22 = [i for i, c in enumerate(C) if src(i).startswith("%%writefile infer.py")]
assert len(i22) == 1
s = src(i22[0])
a = "        log('QWEN GROUPS SKIPPED, keeping the TF-IDF groups:', repr(_e))\nLP = {}\n"
assert s.count(a) == 1
s = s.replace(a, "        log('QWEN GROUPS SKIPPED, keeping the TF-IDF groups:', repr(_e))\n"
                 "try:\n    np.save('/kaggle/working/ours_gte.npy', np.asarray(Gte, dtype=np.int64))   # ours (yasunorim): the test prompt groups for the last cell\n"
                 "except Exception as _e:\n    log('OURS GTE NOT SAVED', repr(_e))\nLP = {}\n")
C[i22[0]]["source"] = s
# (2) the last cell, right after the post-processing stage (before the visible-sample check and the ID audit)
i33 = [i for i, c in enumerate(C) if "APEX GRANDMASTER V2" in src(i)]
assert len(i33) == 1
fn = open(os.path.join(HERE, "ours_assign.py"), encoding="utf-8").read()
cell = fn + f"""

OURS_BETA = {BETA!r}
if FAST_COMMIT:   # the saved version skips the pipeline: check the function on a toy case instead
    _L = _np.log(_np.array([[.6, .3, .1], [.7, .2, .1], [.1, .1, .8]]))
    _n, _u, _ch = ours_assign(_L, _np.array([0, 0, 2]), _np.array([5, 5, 5]), beta=0.1)
    assert _u == 1 and sorted(_n.tolist()) == [0, 1, 2] and _n[2] == 2, (_n, _u)
    print('ours_assign toy check ok', _n.tolist(), flush=True)
else:
    try:
        import pandas as _pd
        _sub = _pd.read_parquet(OUT)
        _z = _np.load(FINAL_LOGITS)
        _labels = [str(x) for x in _z['labels']]
        _pos = {{k: j for j, k in enumerate(_z['ids'].astype(str))}}
        _G = _np.load('/kaggle/working/ours_gte.npy')
        assert len(_G) == len(_pos) == len(_sub) and set(_sub.id.astype(str)) == set(_pos)
        _idx = _np.array([_pos[k] for k in _sub.id.astype(str)])
        _L = _np.asarray(_z['logits'], dtype=_np.float64)[_idx]
        _cur = _np.array([_labels.index(m) for m in _sub.model])
        _new, _used, _changed = ours_assign(_L, _cur, _G[_idx], beta=OURS_BETA)
        _sub['model'] = [_labels[j] for j in _new]
        assert _sub.model.isin(_labels).all() and _sub.id.is_unique
        _sub.to_parquet(OUT, index=False)
        print(f'OURS ASSIGN: beta {{OURS_BETA}}, groups used {{_used}}, rows changed {{_changed}} of {{len(_sub)}}', flush=True)
        print(_sub.model.value_counts().to_string(), flush=True)
    except Exception as _e:
        print('OURS ASSIGN FAILED -> submission as is', repr(_e), flush=True)
"""
C.insert(i33[0] + 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell})
C.insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "# ntl1 (yasunorim)\n\nBase: [0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote](https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote) "
    "by lightningv08, version 34, and everything it credits (its cells below, unchanged; see its Credits and sources cell). "
    "Ours: infer.py also saves its test prompt groups (one line), and a last cell re-deals the labels one model per recovered prompt "
    f"group by a min-cost one-to-one assignment on the final log-probabilities, with a bonus of {BETA} for the label the later stages chose "
    "(train has exactly one passage per model per prompt). Fail-closed: any error leaves the submission as the base wrote it."})
for c in C:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
json.dump(nb, open(os.path.join(HERE, "main.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("built main.ipynb beta", BETA, "cells", len(C))
