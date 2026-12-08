# Build main.ipynb (yasunorim/ntl4-pin-distinct) = lightningv08 "0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote" v34
# (../ntl1/base_l730.ipynb, unchanged copy of the Kaggle API pull, credited in the notebook; same base as ntl1/ntl2/ntl3)
# + two changes:
#   1. POOL PIN (ours_pool.py; restoration idea and the v19 weights as in dennis6886's notebook, credited): the Open Pool
#      is rebuilt as dataset version 19 (the version the 0.730 runs drew with) from whatever version is mounted, fingerprint
#      checked; the base's one read of the pool (cell 7) reads the rebuilt file. A failure fails the saved version; in the
#      scoring run it falls back to the mounted file with a loud line. This puts the base back where the 0.730 was scored.
#   2. DISTINCT PAIR (ours_distinct.py, our own part): at the very end of the APEX V2 cell, after the stack's own GPT
#      family update, two passages that are mutual nearest neighbours by prompt topic and carry the same label get one of
#      them (the cheaper close call, cost < MAXLOSS in log-prob) moved to its runner-up: the hidden test holds 1-2 passages
#      per prompt and two passages of one prompt are by different models. Fail-safe: any error keeps the answers.
# usage: python3 build.py [SMIN] [MAXLOSS] [pin|nopin]   (defaults 0.15, ln 2, pin) -> main.ipynb, kernel-metadata.json
import json, os, sys, hashlib, math
HERE = os.path.dirname(os.path.abspath(__file__))
SMIN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.15
MAXLOSS = float(sys.argv[2]) if len(sys.argv) > 2 else math.log(2)
PIN = (sys.argv[3] if len(sys.argv) > 3 else 'pin') == 'pin'
raw = open(os.path.join(HERE, "..", "ntl1", "base_l730.ipynb"), encoding="utf-8").read()
assert hashlib.sha256(raw.encode()).hexdigest() == "79bd0c330450898b6b3d131ef4435946ca4566ecd282069fd3595196593e4999"
nb = json.loads(raw)
C = nb["cells"]
src = lambda i: "".join(C[i]["source"])
setsrc = lambda i, s: C[i].__setitem__("source", s)


def find(pred, what):
    hits = [i for i in range(len(C)) if pred(src(i))]
    assert len(hits) == 1, (what, hits)
    return hits[0]


# ---- facts the two changes rely on (checked on the base text, so a different base fails the build) ----
i_first = find(lambda s: s.startswith("from pathlib import Path\nimport os\nimport pandas as pd\n\nDATA = next("), "first code cell")
i_load = find(lambda s: "open_pool = pd.read_parquet(first('/kaggle/input/**/ntl_open_pool.parquet')" in s, "pool read")
i_v2 = find(lambda s: "APEX GRANDMASTER V2" in s, "APEX V2")
assert i_first < i_load < i_v2
POOL_OLD = "open_pool = pd.read_parquet(first('/kaggle/input/**/ntl_open_pool.parquet'), columns=['text', 'model', 'flag_train_prompt_regen', 'match_weight'])"
assert src(i_load).count(POOL_OLD) == 1
# the only other reader of the mounted pool is comp_stack.py, which the base switches off (COMP_SEC = 0.0)
assert sum("ntl_open_pool.parquet'" in src(i) and "%%writefile comp_stack.py" not in src(i) for i in range(len(C))) == 1
assert sum("COMP_SEC = 0.0" in src(i) for i in range(len(C))) == 1
V2_ANCHOR = ("            current_preds=np.asarray(labels)[revised]\n"
             "            current_sub['model'] = current_preds\n")
assert src(i_v2).count(V2_ANCHOR) == 1
assert "P_final[_i] = _masked / _masked.sum()" in src(i_v2) and "query_df = pd.read_csv(V1_TEST_CSV, dtype={'id': str})" in src(i_v2)

pool_src = open(os.path.join(HERE, "ours_pool.py"), encoding="utf-8").read()
dist_src = open(os.path.join(HERE, "ours_distinct.py"), encoding="utf-8").read()
w_b64 = open(os.path.join(HERE, "pool_v19_weights.b64"), encoding="utf-8").read().strip()
compile(pool_src, "ours_pool.py", "exec"); compile(dist_src, "ours_distinct.py", "exec")

# ---- cell P: pool pin (both paths; the saved version checks it on the mounted file) ----
cell_p = f"""# ==== ours (yasunorim): pin the Open Pool to version 19, the version the 0.730 runs used (see ours_pool.py below) ====
# restoration idea and the v19 weights as in dennis6886's "Name That LLM - GLM Review and Sibling Odds" (credited)
import sys as _psys, glob as _pglob
from pathlib import Path as _PPath
OURS_POOL_PIN = {PIN!r}
OURS_POOL_V19 = '/kaggle/temp/ntl-open-pool-v19/ntl_open_pool.parquet'
OURS_POOL_OK = False
_PDIR = _PPath('/kaggle/temp/ours_pool'); _PDIR.mkdir(parents=True, exist_ok=True)
(_PDIR / 'ours_pool.py').write_text({pool_src!r})
if str(_PDIR) not in _psys.path:
    _psys.path.insert(0, str(_PDIR))
_POOL_W = {w_b64!r}
if OURS_POOL_PIN:
    try:
        import ours_pool as _op
        _cands = sorted(_pglob.glob('/kaggle/input/**/ntl_open_pool.parquet', recursive=True))
        _cands = [p for p in _cands if '/name-that-llm-open-pool/' in p] or _cands
        assert _cands, 'no ntl_open_pool.parquet mounted'
        OURS_POOL_INFO = _op.restore_v19(_cands[0], OURS_POOL_V19, _POOL_W)
        OURS_POOL_OK = True
    except Exception as _pe:
        print('[POOL] EXCEPTION -> the mounted pool is used as it is:', repr(_pe), flush=True)
        if FAST_COMMIT:
            raise
else:
    print('[POOL] pin switched off in this build', flush=True)
del _POOL_W
"""
compile(cell_p, "cell_p", "exec")
setsrc(i_load, src(i_load).replace(POOL_OLD, POOL_OLD.replace(
    "first('/kaggle/input/**/ntl_open_pool.parquet')",
    "(OURS_POOL_V19 if OURS_POOL_OK else first('/kaggle/input/**/ntl_open_pool.parquet'))")))
assert "OURS_POOL_V19 if OURS_POOL_OK" in src(i_load)

# ---- cell D: write ours_distinct.py, self-test it in the saved version ----
cell_d = f"""# ==== ours (yasunorim): distinct pair rule (see ours_distinct.py below); used at the end of the APEX V2 cell ====
import sys as _dsys
from pathlib import Path as _DPath
OURS_DISTINCT_SMIN = {SMIN!r}
OURS_DISTINCT_MAXLOSS = {MAXLOSS!r}
_DDIR = _DPath('/kaggle/temp/ours_distinct'); _DDIR.mkdir(parents=True, exist_ok=True)
(_DDIR / 'ours_distinct.py').write_text({dist_src!r})
if str(_DDIR) not in _dsys.path:
    _dsys.path.insert(0, str(_DDIR))
if FAST_COMMIT:   # the saved version: no predictions to change; check the rule on synthetic rows (raises if broken)
    import ours_distinct as _od
    print('[DISTINCT] fast commit: synthetic self-test ok,', _od.audit_line(_od.self_test()), flush=True)
"""
compile(cell_d, "cell_d", "exec")
V2_NEW = ("            current_preds=np.asarray(labels)[revised]\n"
          "            # ==== ours (yasunorim): distinct pair rule (ours_distinct.py); any problem keeps the answers ====\n"
          "            try:\n"
          "                import ours_distinct as _od\n"
          "                _d_pairs = _od.find_pairs(query_df.text.fillna('').astype(str).tolist(), query_df.id.astype(str).tolist(), s_min=OURS_DISTINCT_SMIN)\n"
          "                _d_cur = pd.Index(labels).get_indexer(current_preds)\n"
          "                assert _d_cur.min() >= 0 and P_final.shape == (len(query_df), len(labels))\n"
          "                _d_new, _d_info = _od.distinct_pairs(P_final, _d_cur, _d_pairs, list(labels), max_loss=OURS_DISTINCT_MAXLOSS)\n"
          "                print(_od.audit_line(_d_info), flush=True)\n"
          "                current_preds = np.asarray(labels)[_d_new]\n"
          "            except Exception as _e_d:\n"
          "                print('[DISTINCT] EXCEPTION -> answers kept:', repr(_e_d), flush=True)\n"
          "            current_sub['model'] = current_preds\n")
setsrc(i_v2, src(i_v2).replace(V2_ANCHOR, V2_NEW))
compile(src(i_v2), "v2", "exec")

code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
C.insert(i_v2, code(cell_d))          # right before APEX V2
C.insert(i_first + 1, code(cell_p))   # right after the base's first code cell (DATA, FAST_COMMIT)
C.insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "# ntl4-pin-distinct — ours (yasunorim): the public 0.730 stack on its own Open Pool version + a distinct-pair rule\n\n"
    "**Base (unchanged otherwise):** [0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote](https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote) "
    "by **lightningv08**, version 34, and everything it builds on and credits (see its *Credits and sources* cell at the end; "
    "the same data, model and notebook sources are attached).\n\n"
    "**Change 1, pin the Open Pool (restoration idea and v19 weights as in "
    "[dennis6886's notebook](https://www.kaggle.com/code/dennis6886/name-that-llm-glm-review-and-sibling-odds), credited):** "
    "the pool is attached without a version, and versions 20-22 re-weighted most rows and appended 116k, so a new run no "
    "longer draws what the 0.730 run drew. One added cell rebuilds version 19 from the mounted file (fingerprint checked) and "
    "the stack's pool read uses it.\n\n"
    "**Change 2, ours, distinct pairs:** the hidden test holds one or two passages per prompt, and two passages of one prompt "
    "were written by two different models. At the very end of the APEX V2 cell, two passages that are mutual nearest "
    "neighbours by topic and carry the same label get the cheaper close call moved to its runner-up (cost below "
    f"{MAXLOSS:.2f} in log-probability, never into a class the typography rules masked). It prints one audit line and keeps "
    "the answers on any error."})
for c in C:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
json.dump(nb, open(os.path.join(HERE, "main.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(HERE, "..", "ntl3", "kernel-metadata.json"), encoding="utf-8"))
meta.update(id="yasunorim/ntl4-pin-distinct", title="ntl4-pin-distinct", is_private=True, enable_gpu=True, enable_tpu=False,
            enable_internet=False, machine_shape="NvidiaTeslaT4", code_file="main.ipynb", kernel_type="notebook")
assert meta["competition_sources"] == ["name-that-llm"] and "crtproduction/name-that-llm-open-pool" in meta["dataset_sources"]
json.dump(meta, open(os.path.join(HERE, "kernel-metadata.json"), "w", encoding="utf-8"), indent=1)
print("built main.ipynb (ntl4-pin-distinct) pin", PIN, "s_min", SMIN, "max_loss", round(MAXLOSS, 3), "cells", len(C))
