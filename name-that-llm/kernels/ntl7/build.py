# ntl7 (yasunorim, kaggle-notes #26, 12-12): ntl6-p18famev (LB 0.473) + two prompt-centred pool readers
# (kernels/ntl7/ours_prel.py; checked by tools/preln_oof.py and tools/preln_robust.py).
#   python3 build.py prel LAM GAP W NGW PRW  -> yasunorim/ntl7-prel
# --- ntl6 header follows ---
# ntl6 (yasunorim, kaggle-notes #26, 12-10): own system only. ntl0-rel (own TF-IDF stack + prompt-relative style head,
# LB 0.451) + own-famev: within-family evidence from readers we fit on the Open Pool v19 (data only), gated on close calls
# inside claude / gpt / gemini / glm (kernels/ntl6/ours_famev.py; checked by tools/own_famev_oof.py on the prompt-grouped OOF).
#   python3 build.py famev  LAM GAP        -> yasunorim/ntl6-famev      (rel + famev)
#   python3 build.py p18    LAM GAP W      -> yasunorim/ntl6-p18famev   (rel + W * pool 18-class reader + famev)
import json, sys, pathlib
mode = sys.argv[1]; assert mode == "prel"
LAM, GAP, W, NGW, PRW = map(float, sys.argv[2:7])
here = pathlib.Path(__file__).parent; nl = here.parent.parent
src = (here.parent / "tpu_oof" / "oof.py").read_text()
for a, b in (('IN = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"', 'IN = "/kaggle/input"'),
             ('OUT = sys.argv[2] if len(sys.argv) > 2 else "/kaggle/working"', 'OUT = "/kaggle/working/ntl7"'),
             ('NEXTRA = int(sys.argv[3]) if len(sys.argv) > 3 else 0      # >0: subsample extras (smoke test)', 'NEXTRA = 0'),
             ('os.environ.get("NTL_JOBS", "6")', 'os.environ.get("NTL_JOBS", "2")')):
    assert a in src, a; src = src.replace(a, b)
assert "sys.argv" not in src
rel = (nl / "tools" / "rel_feats.py").read_text()
fam = (here.parent / "ntl6" / "ours_famev.py").read_text()
prl = (here / "ours_prel.py").read_text()
final = f'''# ==== ours: submission (ntl7-{mode}) ====
from sklearn.feature_extraction.text import TfidfVectorizer as _TV
REL_W, LAM, GAP, W18, NGW, PRW = 0.25, {LAM}, {GAP}, {W}, {NGW}, {PRW}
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
S = tst.astype(float); cur = S.argmax(1); G = None
try:   # rel head, byte-for-byte the ntl0-rel recipe
    # 12-19: max_df 0.05 of the test rows must reach min_df 2 documents, so the commit's 3-row dry run always failed here
    # ("max_df corresponds to < documents than min_df"); the 4,000-row rerun has max_df = 200 documents. Say so plainly.
    assert len(te) >= 40, f"dry run with {{len(te)}} test rows: rel head needs >= 40 (runs on the hidden ~4,000-row rerun)"
    Dtr = dense(tr.text.values); Dte = dense(te.text.values)
    Xc = _TV(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05).fit_transform(te.text.values)
    G = capped_agglo((Xc @ Xc.T).toarray(), 18, 0.02)
    _sc = StandardScaler().fit(centre(Dtr, tr.prompt_id.values))
    _m = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced").fit(_sc.transform(centre(Dtr, tr.prompt_id.values)), y)
    H = _m.predict_log_proba(_sc.transform(centre(Dte, G)))
    assert H.shape == S.shape and np.isfinite(H).all() and (_m.classes_ == np.arange(18)).all()
    S = S + REL_W * H; log("rel head: rows changed", int((S.argmax(1) != cur).sum()))
except Exception as e:
    log("rel head failed, stack kept:", repr(e))
lab_rel = S.argmax(1); lab = lab_rel
try:   # own-famev on the Open Pool v19 (data only)
    _pf = sorted(glob.glob("/kaggle/input/**/ntl_open_pool.parquet", recursive=True)); assert _pf, "no ntl_open_pool.parquet"
    pool = load_pool_v19(_pf[0], verify=True); log("pool v19 rows", len(pool))
    Ffam, P18 = pool_readers(pool, te.text.values, list(cls), log=log)
    assert P18.shape == S.shape and all(np.isfinite(v).all() and len(v) == len(te) for v in Ffam.values())
    S2 = S + W18 * P18 if W18 else S
    try:   # ntl7: prompt-centred pool readers (style + SVD n-grams), centred inside the recovered groups G
        assert G is not None, "no recovered groups"
        _pg = load_pool_groups(_pf[0])
        _, PREL = style_readers(_pg, te.text.values, G, list(cls), log=log)
        NG = prel_ngram_reader(_pg, te.text.values, G, list(cls), log=log)
        assert PREL.shape == S.shape and NG.shape == S.shape and np.isfinite(PREL).all() and np.isfinite(NG).all()
        _l = S2.argmax(1); S2 = S2 + NGW * NG + PRW * PREL; log("prel readers: labels changed", int((S2.argmax(1) != _l).sum()))
    except Exception as e:
        log("prel readers failed, p18famev kept:", repr(e))
    S2, nclose = apply_famev(S2, Ffam, list(cls), LAM, GAP)
    lab = S2.argmax(1); log("famev: close rows", nclose, "labels changed vs rel", int((lab != lab_rel).sum()))
except Exception as e:
    log("famev failed, rel kept:", repr(e)); lab = lab_rel
sub = pd.DataFrame({{"id": te.id.values, "model": cls[lab]}})
assert len(sub) == len(te) and sub.model.isin(cls).all()
sub.to_parquet("/kaggle/working/submission.parquet", index=False)
log("wrote submission.parquet", len(sub), sub.model.value_counts().to_dict())
'''
name = "ntl7-prel"
md = (f"# {name} — own TF-IDF stack + prompt-relative style head + own pool readers (18-class, within-family, prompt-centred style and n-grams)\n\n"
      "Own code (yasunorim). Data used as data only: the public datasets `dhruvtibarewal/nlm-matched-clean` (extra training "
      "rows of the stack) and `crtproduction/name-that-llm-open-pool` (pinned to its version 19 prefix; text and model labels "
      "train our own within-family readers). Source: `name-that-llm/kernels/tpu_oof/oof.py`, `tools/rel_feats.py`, "
      f"`kernels/ntl6/ours_famev.py`, `kernels/ntl7/ours_prel.py`, `kernels/ntl7/build.py`. Settings: lam {LAM}, gap {GAP}, w18 {W}, ngram {NGW}, prel {PRW}.")
cell = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md}, cell(src), cell(rel), cell(fam), cell(prl), cell(final)],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}
d = here / mode; d.mkdir(exist_ok=True)
(d / "main.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
meta = {"id": f"yasunorim/{name}", "title": name, "code_file": "main.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": ["dhruvtibarewal/nlm-matched-clean", "crtproduction/name-that-llm-open-pool"],
        "competition_sources": ["name-that-llm"], "kernel_sources": [], "model_sources": []}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print("wrote", d)
