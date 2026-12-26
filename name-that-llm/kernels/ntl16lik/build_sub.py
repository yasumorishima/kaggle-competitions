# ntl16 submission kernel (yasunorim, kaggle-notes #26) = ntl13-all18 (LB 0.625; kernels/ntl13sub/sub) + ONE new part: likelihood
# features of small open models of other families (ours_lik.py) -> logistic regression fit on ALL train rows (train features from
# yasunorim/ntl16-lik-probe, lik/<model>.npy) -> centred log-proba added before famev with weight W (MODE add18: all 18 classes;
# inside: gpt / gemini-flash only, LR fit on those rows). Settings from tools/ntl16_oof.py (prompt-grouped OOF, halves confirm).
# Runs AFTER the GLM likelihood passes, only if less than START_H hours have gone (each model ~15 min on the 4,000 test rows);
# any failure keeps ntl13 exactly.
#   python3 build_sub.py MODE C W model[,model...]   -> kernels/ntl16lik/sub (yasunorim/ntl16-sub)
import json, sys, pathlib
MODE, C, W, MODELS = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4].split(","); START_H = 7.9
assert MODE in ("add18", "inside")
PAT = {"gemma3_4b": "gemma-3-4b-pt", "llama32_3b": "/3b/", "gemma4_e4b": "gemma-4-e4b", "qwen3_4b": "4b-base"}
SRC = {"gemma3_4b": "google/gemma-3/Transformers/gemma-3-4b-pt/1", "llama32_3b": "metaresearch/llama-3.2/Transformers/3b/1",
       "gemma4_e4b": "google/gemma-4/Transformers/gemma-4-e4b/1", "qwen3_4b": "qwen-lm/qwen-3/Transformers/4b-base/1"}
here = pathlib.Path(__file__).parent; R = here.parent
nb = json.loads((R / "ntl13sub" / "sub" / "main.ipynb").read_text())
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
lib = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": (here / "ours_lik.py").read_text()}
nb["cells"].insert(len(nb["cells"]) - 1, lib)
fin = nb["cells"][-1]; s = src(fin)
old = "    S2, nclose = apply_famev(S2, Ffam, list(cls), LAM, GAP)\n"; assert s.count(old) == 1
new = f'''    try:   # ntl16: likelihood features of small open models of other families -> LR on train -> added ({MODE}, C {C}, w {W})
        import glob as _g16, os as _o16, time as _t16, json as _j16
        from sklearn.linear_model import LogisticRegression as _LR16
        from sklearn.preprocessing import StandardScaler as _SS16
        assert _t16.time() - _NB_T0 < {START_H} * 3600, "not enough time left for ntl16"
        _rp = sorted(_g16.glob("/kaggle/input/**/lik/report.json", recursive=True)); _rp = [p for p in _rp if "feats" in _j16.load(open(p))]
        assert len(_rp) == 1, _rp; _R16 = _j16.load(open(_rp[0])); assert _R16["ids"] == [str(v) for v in tr.id.values], "train order"
        _MS = {MODELS!r}; _PAT = {PAT!r}; _Ftr, _Fte = {{}}, {{}}
        for _k in _MS:
            _d = sorted({{_o16.path.dirname(p) for p in _g16.glob("/kaggle/input/**/config.json", recursive=True) if _PAT[_k] in p.lower()}}, key=len)[0]
            _Ftr[_k] = np.load(_o16.path.join(_o16.path.dirname(_rp[0]), _k + ".npy")).astype(float)
            _Fte[_k] = lik_features(list(te.text.values), _d, log=log).astype(float); assert np.isfinite(_Fte[_k]).all()
            log("ntl16", _k, "scored", round(_t16.time() - _NB_T0))
        _FE = _R16["feats"]; _il, _ie = _FE.index("lp_mean"), _FE.index("ent_mean")
        def _X16(F):
            c = [F[k] for k in sorted(F)]; ks = sorted(F)
            for a in ks:
                for b in ks:
                    if a < b: c.append(F[a][:, [_il, _ie]] - F[b][:, [_il, _ie]])
            return np.concatenate(c, 1)
        _Xtr, _Xte = _X16(_Ftr), _X16(_Fte); _ytr = np.searchsorted(cls, tr.model.values); _A = np.zeros_like(S2)
        _fams = {{"all": list(cls)}} if "{MODE}" == "add18" else {{"gpt": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"], "gemini": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]}}
        for _v in _fams.values():
            _ii = [list(cls).index(q) for q in _v]; _m = np.isin(_ytr, _ii); _sc = _SS16().fit(_Xtr[_m])
            _mdl = _LR16(C={C}, max_iter=3000, class_weight="balanced").fit(_sc.transform(_Xtr[_m]), _ytr[_m])
            _P = _mdl.predict_log_proba(_sc.transform(_Xte))[:, [list(_mdl.classes_).index(i) for i in _ii]]; _A[:, _ii] = _P - _P.mean(1, keepdims=True)
        assert np.isfinite(_A).all()
        _l = S2.argmax(1); S2 = S2 + {W} * _A; log("ntl16 lik reader: labels changed", int((S2.argmax(1) != _l).sum()))
    except Exception as e:
        log("ntl16 lik reader skipped, ntl13 kept:", repr(e))
'''
s = s.replace(old, new + old); compile(s, "fin", "exec"); fin["source"] = s
md = nb["cells"][0]; ms = src(md); assert ms.startswith("# ntl13-all18")
md["source"] = ms.replace("# ntl13-all18", "# ntl16-lik", 1) + (f"\n\nntl16: adds likelihood features of small open models ({', '.join(MODELS)}; own `kernels/ntl16lik/ours_lik.py`) "
    f"through a logistic regression on train ({MODE}, C {C}, weight {W}); skipped (= ntl13) if short of time or on any failure.")
d = here / "sub"; d.mkdir(exist_ok=True); (d / "main.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
meta = json.loads((R / "ntl13sub" / "sub" / "kernel-metadata.json").read_text())
meta.update(id="yasunorim/ntl16-sub", title="ntl16-sub"); meta["kernel_sources"] = meta["kernel_sources"] + ["yasunorim/ntl16-lik-probe"]
meta["model_sources"] = sorted(set(meta["model_sources"]) | {SRC[k] for k in MODELS})
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1)); print("wrote", d, MODE, C, W, MODELS, meta["model_sources"])
