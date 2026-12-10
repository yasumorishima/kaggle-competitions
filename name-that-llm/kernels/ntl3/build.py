# Build main.ipynb (yasunorim/ntl3-guard) = lightningv08 "0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote" v34
# (../ntl1/base_l730.ipynb, unchanged copy of the Kaggle API pull, credited in the notebook; the same base as ntl1 / ntl2 /
# ntl-conf, without ntl2's cover cells) + ONE own part, the "V1 guard" (ours_guard.py):
#   right after the stack's "V1 stage" cell (v1_stage.py has written OUT = argmax of its post log-probs and
#   /kaggle/temp/prefix-votes.npz = ids, labels, post log-probs, sel_mask), every row whose label V1 changed and whose
#   pre-V1 label (argmax of FINAL_LOGITS = infer.py's label) and V1 label are not both in {glm-5.3, glm-5.3-flash} gets
#   back its pre-V1 label in OUT and its pre-V1 log-probs in prefix-votes.npz (sel_mask cleared), so the APEX V2 cell
#   sees a row V1 never touched. ntl-conf-1 hold-out (900 rows, biased): V1 stage 0.950 -> 0.980 with the guard.
#   Fail-safe: any exception prints "[GUARD] EXCEPTION" and leaves V1's two files as V1 wrote them (in the saved/fast
#   version the synthetic self-test raises instead, so a broken guard cannot be committed).
# usage: python3 build.py [SCOPE]  (SCOPE changed|all, default changed) -> writes main.ipynb and kernel-metadata.json
import json, os, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
SCOPE = sys.argv[1] if len(sys.argv) > 1 else "changed"
assert SCOPE in ("changed", "all")
raw = open(os.path.join(HERE, "..", "ntl1", "base_l730.ipynb"), encoding="utf-8").read()
assert hashlib.sha256(raw.encode()).hexdigest() == "79bd0c330450898b6b3d131ef4435946ca4566ecd282069fd3595196593e4999"
nb = json.loads(raw)
C = nb["cells"]
src = lambda i: "".join(C[i]["source"])


def find(pred, what):
    hits = [i for i in range(len(C)) if pred(src(i))]
    assert len(hits) == 1, (what, hits)
    return hits[0]


i_v1 = find(lambda s: "V1 stage: likelihood of the test" in s, "V1 stage")
i_dec = find(lambda s: s.startswith("%%writefile prefix_decisions.py"), "prefix_decisions")
i_v2 = find(lambda s: "APEX GRANDMASTER V2" in s, "APEX V2")
assert i_v1 < i_dec < i_v2
# the facts the guard relies on (checked on the base text, so a different base fails the build)
assert "'--post-logits', '/kaggle/temp/prefix-votes.npz'" in src(i_v1) and "'--out', OUT" in src(i_v1)
assert "'--final-logits', FINAL_LOGITS" in src(i_v1)
assert "np.load('/kaggle/temp/prefix-votes.npz',allow_pickle=False)" in src(i_v2)
assert "assert np.array_equal(np.asarray(labels)[_post.argmax(1)],current_preds)" in src(i_v2)
v1py = src(find(lambda s: s.startswith("%%writefile /kaggle/working/prefix_variant_stage.py"), "v1 stage py"))
assert "zl_post = zl.copy()" in v1py and "sub = pd.DataFrame({'id': ids, 'model': np.asarray(labels)[after]})" in v1py
assert "logits=zl_post.astype(np.float64)" in v1py and "sel_mask=_sel_mask" in v1py
infer = src(find(lambda s: s.startswith("%%writefile infer.py"), "infer.py"))
assert "save_final_logits(decide_scores(P))\n    write_pred(decide(P), tag)" in infer   # OUT label = argmax of FINAL_LOGITS
assert "write_pred(probs.argmax(1), 'final blend with native q8')\n            save_final_logits(np.log(np.maximum(probs, 1e-15)))" in infer
assert sum("/kaggle/temp/prefix-votes.npz" in src(i) for i in range(len(C))) == 2   # written by V1, read by APEX V2 only

guard_src = open(os.path.join(HERE, "ours_guard.py"), encoding="utf-8").read()
compile(guard_src, "ours_guard.py", "exec")

cell_g = f"""# ==== ours (yasunorim): V1 guard - V1 may only move a label inside the GLM pair (see ours_guard.py text below) ====
import os as _gos, sys as _gsys
from pathlib import Path as _GPath
OURS_GUARD_SCOPE = {SCOPE!r}
OURS_GUARD_INFO = None
try:
    _GDIR = _GPath('/kaggle/temp/ours_guard'); _GDIR.mkdir(parents=True, exist_ok=True)
    (_GDIR / 'ours_guard.py').write_text({guard_src!r})
    if str(_GDIR) not in _gsys.path:
        _gsys.path.insert(0, str(_GDIR))
    import ours_guard as _og
    if FAST_COMMIT:   # the saved version: V1 did not run; check the guard on synthetic arrays
        _ginfo = _og.self_test()
        print('[GUARD] fast commit: synthetic self-test ok,', _og.audit_line(_ginfo, 'synthetic'), flush=True)
    else:
        OURS_GUARD_INFO = _og.run_guard(FINAL_LOGITS, '/kaggle/temp/prefix-votes.npz', OUT, str(V1_OUT / 'report.json'),
                                        V1_TEST_CSV, scope=OURS_GUARD_SCOPE)
except Exception as _ge:
    import traceback as _gtb
    print('[GUARD] EXCEPTION -> V1 output left as V1 wrote it:', repr(_ge), flush=True)
    print(_gtb.format_exc()[-3000:], flush=True)
    if FAST_COMMIT:
        raise
"""
compile(cell_g, "cell_g", "exec")
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
C.insert(i_v1 + 1, code(cell_g))
C.insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "# ntl3-guard — ours (yasunorim): the public 0.730 stack + a guard on its GLM likelihood stage\n\n"
    "**Base (unchanged):** [0.730 | Qwen3.8-27B + PB115 + 54-Feature GLM Vote](https://www.kaggle.com/code/lightningv08/0-730-qwen3-8-27b-pb115-54-feature-glm-vote) "
    "by **lightningv08**, version 34, and everything it builds on and credits (its cells below are unchanged; see its "
    "*Credits and sources* cell at the end, and the same data, model and notebook sources are attached).\n\n"
    "**What we changed:** one added cell, right after the stack's *V1 stage* (the GLM-5.3 / GLM-5.3-Flash likelihood "
    "blend). On a prompt-grouped hold-out of 900 train rows run through the whole test path, that stage moved 37 labels and "
    "broke 30 of them, almost all by moving a non-GLM label into the GLM pair or a GLM label out of it. Our cell lets V1 "
    "change a label only when both the label before V1 (the argmax of the stack's final scores) and V1's label are "
    "glm-5.3 / glm-5.3-flash; every other changed row gets back its label and its scores from before V1 (in both the "
    "submission file and the post-V1 score file the next cell reads), so the stack's APEX V2 cell sees it as a row V1 "
    "never touched. It prints one audit line, and on any error it leaves V1's output exactly as V1 wrote it."})
for c in C:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
json.dump(nb, open(os.path.join(HERE, "main.ipynb"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
meta = json.load(open(os.path.join(HERE, "..", "ntl2", "kernel-metadata.json"), encoding="utf-8"))
meta.update(id="yasunorim/ntl3-guard", title="ntl3-guard", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
            machine_shape="NvidiaTeslaT4", code_file="main.ipynb", kernel_type="notebook")
assert meta["competition_sources"] == ["name-that-llm"]
json.dump(meta, open(os.path.join(HERE, "kernel-metadata.json"), "w", encoding="utf-8"), indent=1)
print("built main.ipynb (ntl3-guard) scope", SCOPE, "cells", len(C), "| guard cell at index", i_v1 + 2,
      "(after the base's V1 stage cell", i_v1, ")")
