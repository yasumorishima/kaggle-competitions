# Build main.ipynb (yasunorim/ntl5-v8base) = the 0.730 GLM Queue Ramp line (mathleteutd v8, the one that scored 0.730;
# text taken from haomingyang0629 "ntl-0731-quotemask-20261207" v2, which carries v8 with the GLM segment mounts moved
# from the withdrawn jamesliebel mirrors to jinghengwu's originals; base_v8q.ipynb = unchanged copy of that API pull,
# credited in the notebook) with:
#   0. back to v8 exactly: sibling-odds gap 0.6 -> 0.8 (v8's value) and haomingyang0629's quote-mask pass removed
#      (cells writing / applying quote_masks.py), so the base is the scored 0.730 code on today's mounts.
#   1. POOL PIN (ours_pool.py, same as ntl4; restoration idea and v19 weights as in dennis6886's notebook, credited).
#   2. DISTINCT PAIR (ours_distinct.py, same as ntl4, our own part) at the end of the APEX V2 cell.
# Why (12-08 23:xx, kaggle-notes #26): our ntl1-ntl4 all sat on lightningv08 "0.730 | Qwen3.8-27B + PB115 + 54-Feature
# GLM Vote" version 34, whose own text says its corrected variants scored 0.723 (V25) / 0.725 (V26) and only V22 scored
# 0.730; our 0.724 / 0.722 equal that level, so the parts were measured on a 0.724 base, not on 0.730.  This build puts
# the same two parts (pin + distinct, exactly as in ntl4 = 0.722) on the v8 base: the LB pair ntl5 - ntl4 is the base
# effect.  >= 0.729 -> bronze line reached and the base hypothesis confirmed.
# usage: python3 build.py   -> main.ipynb, kernel-metadata.json
import json, os, hashlib, math
HERE = os.path.dirname(os.path.abspath(__file__))
SMIN, MAXLOSS = 0.15, math.log(2)
raw = open(os.path.join(HERE, "base_v8q.ipynb"), encoding="utf-8").read()
assert hashlib.sha256(raw.encode()).hexdigest() == "da10b0d20f228691b1f43f2f1adafdd05e418f736801c2871eb0427c2e6c6eca"
nb = json.loads(raw)
C = nb["cells"]
src = lambda i: C[i]["source"] if isinstance(C[i]["source"], str) else "".join(C[i]["source"])
setsrc = lambda i, s: C[i].__setitem__("source", s)


def find(pred, what):
    hits = [i for i in range(len(C)) if pred(src(i))]
    assert len(hits) == 1, (what, hits)
    return hits[0]


# ---- 0. back to v8 ----
i_v2 = find(lambda s: "APEX GRANDMASTER V2" in s, "APEX V2")
GAP_OLD = "keep = (family[win]==family[other]) & ((top[:,-1]-top[:,-2])<.6)"
assert src(i_v2).count(GAP_OLD) == 1
setsrc(i_v2, src(i_v2).replace(GAP_OLD, GAP_OLD.replace("<.6)", "<.8)")))
i_qw = find(lambda s: s.startswith("%%writefile quote_masks.py"), "quote mask module")
i_qa = find(lambda s: "from quote_masks import audit" in s, "quote mask pass")
assert sum("quote_mask" in src(i) for i in range(len(C))) == 2
for i in sorted((i_qw, i_qa), reverse=True):
    del C[i]
C.pop(0)   # haomingyang0629's header cell (describes the 0.6 gap / masks we removed); the v8 header cell stays, credits stay
assert C[0]["cell_type"] == "markdown" and "GLM Queue Ramp from Alpha 0.50" in src(0)
assert sum("quote_mask" in src(i) for i in range(len(C))) == 0

# ---- facts the two parts rely on ----
i_first = find(lambda s: s.startswith("from pathlib import Path\nimport os\nimport pandas as pd\n\nDATA = next("), "first code cell")
i_load = find(lambda s: "open_pool = pd.read_parquet(first('/kaggle/input/**/ntl_open_pool.parquet')" in s, "pool read")
i_v2 = find(lambda s: "APEX GRANDMASTER V2" in s, "APEX V2")
assert i_first < i_load < i_v2
POOL_OLD = "open_pool = pd.read_parquet(first('/kaggle/input/**/ntl_open_pool.parquet'), columns=['text', 'model', 'flag_train_prompt_regen', 'match_weight'])"
assert src(i_load).count(POOL_OLD) == 1
# the only other reader of the mounted pool is comp_stack.py, which the base switches off (COMP_SEC = 0.0)
assert sum("COMP_SEC = 0.0" in src(i) for i in range(len(C))) == 1
assert sum("'--comp_w', '0.0'" in src(i) for i in range(len(C))) == 1
V2_ANCHOR = ("    \n"
             "            current_sub['model'] = current_preds\n"
             "            assert current_sub['model'].isin(labels).all() and len(current_sub) == len(query_df)\n")
assert src(i_v2).count(V2_ANCHOR) == 1
assert "P_final[_i] = _masked / _masked.sum()" in src(i_v2) and "query_df = pd.read_csv(V1_TEST_CSV, dtype={'id': str})" in src(i_v2)

pool_src = open(os.path.join(HERE, "ours_pool.py"), encoding="utf-8").read()
dist_src = open(os.path.join(HERE, "ours_distinct.py"), encoding="utf-8").read()
w_b64 = open(os.path.join(HERE, "pool_v19_weights.b64"), encoding="utf-8").read().strip()
compile(pool_src, "ours_pool.py", "exec"); compile(dist_src, "ours_distinct.py", "exec")
for f in ("ours_pool.py", "ours_distinct.py", "pool_v19_weights.b64"):   # the same parts as ntl4, byte for byte
    assert open(os.path.join(HERE, f), "rb").read() == open(os.path.join(HERE, "..", "ntl4", f), "rb").read(), f

cell_p = f"""# ==== ours (yasunorim): pin the Open Pool to version 19, the version the 0.730 runs used (see ours_pool.py below) ====
# restoration idea and the v19 weights as in dennis6886's "Name That LLM - GLM Review and Sibling Odds" (credited)
import sys as _psys, glob as _pglob
from pathlib import Path as _PPath
OURS_POOL_V19 = '/kaggle/temp/ntl-open-pool-v19/ntl_open_pool.parquet'
OURS_POOL_OK = False
_PDIR = _PPath('/kaggle/temp/ours_pool'); _PDIR.mkdir(parents=True, exist_ok=True)
(_PDIR / 'ours_pool.py').write_text({pool_src!r})
if str(_PDIR) not in _psys.path:
    _psys.path.insert(0, str(_PDIR))
_POOL_W = {w_b64!r}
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
del _POOL_W
"""
compile(cell_p, "cell_p", "exec")
setsrc(i_load, src(i_load).replace(POOL_OLD, POOL_OLD.replace(
    "first('/kaggle/input/**/ntl_open_pool.parquet')",
    "(OURS_POOL_V19 if OURS_POOL_OK else first('/kaggle/input/**/ntl_open_pool.parquet'))")))
assert "OURS_POOL_V19 if OURS_POOL_OK" in src(i_load)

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
V2_NEW = ("    \n"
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
          "            current_sub['model'] = current_preds\n"
          "            assert current_sub['model'].isin(labels).all() and len(current_sub) == len(query_df)\n")
setsrc(i_v2, src(i_v2).replace(V2_ANCHOR, V2_NEW))
compile(src(i_v2), "v2", "exec")
# the audit cell names the variant
i_aud = find(lambda s: "variant-proof.json" in s, "audit cell")
assert src(i_aud).count("variant='v64-sibling-margin-06'") == 1
setsrc(i_aud, src(i_aud).replace("variant='v64-sibling-margin-06'", "variant='ntl5-v8base-pin-distinct'"))

code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
C.insert(i_v2, code(cell_d))
C.insert(i_first + 1, code(cell_p))
C.insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "# ntl5-v8base — ours (yasunorim): the 0.730 GLM Queue Ramp code + Open Pool pin + a distinct-pair rule\n\n"
    "**Base:** [Name That LLM | GLM Queue Ramp from Alpha 0.50](https://www.kaggle.com/code/mathleteutd/name-that-llm-glm-queue-ramp-from-alpha-0-50?scriptVersionId=374535086) "
    "by **mathleteutd**, version 8 (0.730), as carried by **haomingyang0629**'s "
    "[NTL 0731 quotemask 20261207](https://www.kaggle.com/code/haomingyang0629/ntl-0731-quotemask-20261207) v2 with the GLM "
    "segments attached from jinghengwu's originals (the jamesliebel mirrors were withdrawn). Two of that notebook's own "
    "changes are undone so the code is v8's: sibling-odds gap back to 0.8, and the second quote-mask pass removed. Everything "
    "else, and every credit (see *Credits and sources* at the end), is unchanged.\n\n"
    "**Change 1, pin the Open Pool (restoration idea and v19 weights as in "
    "[dennis6886's notebook](https://www.kaggle.com/code/dennis6886/name-that-llm-glm-review-and-sibling-odds), credited):** "
    "the pool is attached without a version; one added cell rebuilds version 19 (the version of the 0.730 runs) from the "
    "mounted file, fingerprint checked, and the stack's pool read uses it.\n\n"
    "**Change 2, ours, distinct pairs:** two passages that are mutual nearest neighbours by topic and carry the same label "
    "get the cheaper close call moved to its runner-up (cost below 0.69 in log-probability, never into a class the "
    "typography rules masked); one audit line, answers kept on any error."})
for c in C:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
json.dump(nb, open(os.path.join(HERE, "main.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(HERE, "..", "ntl4", "kernel-metadata.json"), encoding="utf-8"))
meta.update(id="yasunorim/ntl5-v8base", title="ntl5-v8base", is_private=True, enable_gpu=True, enable_tpu=False,
            enable_internet=False, machine_shape="NvidiaTeslaT4", code_file="main.ipynb", kernel_type="notebook",
            docker_image="gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf")
# same attached inputs as the base notebook (haomingyang0629 v2 metadata, checked 12-08)
BASE_DS = ['dhruvtibarewal/nlm-l24-adapters', 'lightningv08/ntl-olmo2-native24-final-inference-assets', 'crtproduction/name-that-llm-open-pool', 'seyitkaangunes/ntl-extra-api-passages', 'abdullah1afify/ntl-generations', 'dophuchung/ntl-proxy-generations', 'zbigniewkirchner/ntl-qwen3-8b-lora-claude-head', 'dhruvtibarewal/nlm-matched-clean', 'dhruvtibarewal/nlm-offline-wheels', 'josephadamski91/ntl-atlas-qwen3-8b-v1', 'lucasboesen/ntl-free-proxy-generations', 'nuridudak/ntl-q14-lora', 'nuridudak/ntl-q14-lora-v4', 'lumibee/ntl-prefixb-full-115', 'kirilltym/ntl-spectral-style-heads-paired-4404', 'nuridudak/ntl-svc-prefit-pool-v4n', 'dhruvtibarewal/nlm-enc-v5', 'nuridudak/ntl-two-stage-encoders', 'nishantdahal/ntl-two-stage-lora', 'nishantdahal/ntl-handwriting-blend', 'dhruvtibarewal/nlm-l24-adapters-v5', 'jinghengwu/ntl-flash-iq3xxs-segs', 'jinghengwu/ntl-glm53-iq3xxs-segs-a', 'jinghengwu/ntl-glm53-iq3xxs-segs-b', 'prvsiyan/prvsiyans-extended-name-that-llm-dataset', 'bbucxi/qwen35-9b-safetensors', 'pjmathematician/ultrabert-380m-ntl']
assert sorted(meta["dataset_sources"]) == sorted(BASE_DS), set(meta["dataset_sources"]) ^ set(BASE_DS)
meta["dataset_sources"] = BASE_DS
assert meta["competition_sources"] == ["name-that-llm"] and len(meta["kernel_sources"]) == 10 and len(meta["model_sources"]) == 9
json.dump(meta, open(os.path.join(HERE, "kernel-metadata.json"), "w", encoding="utf-8"), indent=1)
print("built main.ipynb (ntl5-v8base) cells", len(C))
