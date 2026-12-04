# ntl0 (yasunorim, kaggle-notes #25): CPU submission pair that tests whether the hidden test keeps train's
# "one passage per model per prompt" structure. Reader = our TF-IDF stack (../tpu_oof/oof.py, OOF balanced acc 0.455).
#   python3 build.py argmax  -> yasunorim/ntl0-argmax  (label = argmax of the stack)
#   python3 build.py assign  -> yasunorim/ntl0-assign  (Hungarian inside capped TF-IDF prompt groups, beta 0;
#                               OOF: +0.125 [0.106, 0.145] with full groups, +0.062 with 70% of a group present)
# The LB difference of the pair is the effect of the assignment on the hidden test (public LB noise SD ~0.002-0.005).
import json, sys, pathlib
mode = sys.argv[1]; assert mode in ("argmax", "assign")
here = pathlib.Path(__file__).parent
src = (here.parent / "tpu_oof" / "oof.py").read_text()
for a, b in (('IN = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"', 'IN = "/kaggle/input"'),
             ('OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"', 'OUT = "/kaggle/working/ntl0"'),
             ('NEXTRA = int(sys.argv[3]) if len(sys.argv) > 3 else 0      # >0: subsample extras (smoke test)', 'NEXTRA = 0'),
             ('os.environ.get("NTL_JOBS", "6")', 'os.environ.get("NTL_JOBS", "2")')):
    assert a in src, a; src = src.replace(a, b)
assert "sys.argv" not in src
assign = (here.parent / "ntl1" / "ours_assign.py").read_text()
final = f'''# ==== ours: submission ({mode}) ====
MODE = "{mode}"
from sklearn.feature_extraction.text import TfidfVectorizer as _TV
def capped_agglo(S, cap=18, thr=0.02):
    n = len(S); A = S.astype(np.float32).copy(); np.fill_diagonal(A, -np.inf)
    size = np.ones(n, np.int32); alive = np.ones(n, bool); lab = np.arange(n)
    while True:
        ok = (size[:, None] + size[None, :] <= cap) & alive[:, None] & alive[None, :]
        M = np.where(ok, A, -np.inf); k = int(np.argmax(M)); i, j = divmod(k, n)
        if not np.isfinite(M[i, j]) or M[i, j] < thr: break
        new = (size[i] * A[i] + size[j] * A[j]) / (size[i] + size[j])
        A[i] = new; A[:, i] = new; A[i, i] = -np.inf; A[j] = -np.inf; A[:, j] = -np.inf
        size[i] += size[j]; alive[j] = False; lab[lab == j] = i
    return lab
cur = tst.argmax(1); lab = cur.copy()
if MODE == "assign":
    try:
        Xc = _TV(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05).fit_transform(te.text.values)
        G = capped_agglo((Xc @ Xc.T).toarray(), 18, 0.02)
        sz = np.bincount(np.unique(G, return_inverse=True)[1])
        log("test groups", len(sz), "size hist", np.bincount(sz).tolist())
        lab, used, chg = ours_assign(tst, cur, G, beta=0.0)
        log("assignment: groups used", used, "rows changed", chg)
    except Exception as e:
        log("assignment failed, argmax kept:", repr(e)); lab = cur
sub = pd.DataFrame({{"id": te.id.values, "model": cls[lab]}})
assert len(sub) == len(te) and sub.model.isin(cls).all()
sub.to_parquet("/kaggle/working/submission.parquet", index=False)
log("wrote submission.parquet", len(sub), sub.model.value_counts().to_dict())
'''
md = (f"# ntl0-{mode} — own TF-IDF stack{' + one model per recovered prompt group' if mode == 'assign' else ''}\n\n"
      "Own code (yasunorim). Extra training rows: the public dataset `dhruvtibarewal/nlm-matched-clean` (fit side only, "
      "per-fold leak guard). Source: `name-that-llm/kernels/tpu_oof/oof.py` + `kernels/ntl0/build.py`.")
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md}, cell(src), cell(assign), cell(final)],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}
d = here / mode; d.mkdir(exist_ok=True)
(d / "main.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
meta = {"id": f"yasunorim/ntl0-{mode}", "title": f"ntl0-{mode}", "code_file": "main.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": ["dhruvtibarewal/nlm-matched-clean"], "competition_sources": ["name-that-llm"],
        "kernel_sources": [], "model_sources": []}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print("wrote", d)
