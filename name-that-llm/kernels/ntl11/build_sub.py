# 12-19: NOT SUBMITTED. The lab-proxy likelihood reader was rejected on the OOF (data/sim/lik_oof_1219.json: +0.006 [-0.000, +0.013],
# halves +0.013 / -0.010). Kept as the frame for an exact-model (GLM-5.3-Flash) likelihood reader.
# ntl11 submission kernel = ntl10-qlr4 (LB 0.555; kernels/ntl10/sub/main.ipynb as built by kernels/ntl10/build_sub.py 8.0)
# + LW x own lab-proxy likelihood reader (kernels/ntl11/ours_lik.py), added after the 4B reader and before the famev gate.
# The classifier is fit inside the kernel on the probe's saved features (yasunorim/ntl11-lik-probe: train.csv + pool sample);
# the test features are computed here with the same models. Any failure keeps ntl10 as it was.
#   python3 build_sub.py SET FIT LW   -> kernels/ntl11/sub (yasunorim/ntl11-lik)
#     SET: all | glm_ref | noqwen4 ; FIT: A (train) | B (pool sample) | C (both) ; LW: weight (chosen by tools/lik_oof.py)
import json, sys, pathlib
SET, FIT, LW = sys.argv[1], sys.argv[2], float(sys.argv[3]); assert FIT in ("A", "B", "C")
here = pathlib.Path(__file__).parent
MODELS = {"all": ["glm4_9b", "llama31_8b", "qwen3_4b_base", "qwen3_8b_inst"], "glm_ref": ["glm4_9b", "llama31_8b"],
          "noqwen4": ["glm4_9b", "llama31_8b", "qwen3_8b_inst"]}[SET]
KEYS = {"glm4_9b": "glm-4-9b-0414", "llama31_8b": "llama-3-1-8b", "qwen3_4b_base": "4b-base", "qwen3_8b_inst": "qwen-3/transformers/8b/"}
SRCM = {"glm4_9b": "shelterw/glm/Transformers/glm-4-9b-0414/1", "llama31_8b": "alexchilton/llama-3-1-8b-base/Transformers/default/1",
        "qwen3_4b_base": "qwen-lm/qwen-3/Transformers/4b-base/1", "qwen3_8b_inst": "qwen-lm/qwen-3/Transformers/8b/1"}
nb = json.loads((here.parent / "ntl10" / "sub" / "main.ipynb").read_text())
fin = nb["cells"][-1]; src = fin["source"] if isinstance(fin["source"], str) else "".join(fin["source"])
anchor = "    S2, nclose = apply_famev("; assert src.count(anchor) == 1 and "ntl10: our Qwen3-4B LoRA reader" in src
blk = f'''    try:   # ntl11: own lab-proxy likelihood reader (kernels/ntl11/ours_lik.py), set {SET}, fit {FIT}, weight {LW}
        import gc, os as _os, json as _json, glob as _glob, torch as _torch
        gc.collect(); _torch.cuda.empty_cache()
        _rp = sorted(_glob.glob("/kaggle/input/**/lik/report.json", recursive=True), key=len); assert _rp, "no probe lik/report.json"
        _rd = _os.path.dirname(_rp[0]); _R = _json.load(open(_rp[0])); assert _R["train_ids"] == [str(v) for v in tr.id.values], "train order"
        _nt = _R["n_train"]; _yp = np.searchsorted(cls, np.array(_R["pool_model"])); _ytr = np.searchsorted(cls, tr.model.values)
        _Ftr, _Fte = {{}}, {{}}
        for _m, _k in {[(m, KEYS[m]) for m in MODELS]!r}:
            _md = find_model("/kaggle/input", _k); assert _md, f"no model for {{_m}}"
            _Ftr[_m] = np.load(f"{{_rd}}/{{_m}}.npz")["F"]; _Fte[_m], _nf = lik_features(list(te.text.values), _md, log=log)
            gc.collect(); _torch.cuda.empty_cache()
        _Xa, _Xb = make_X(_Ftr), make_X(_Fte); _Xt, _Xp = _Xa[:_nt], _Xa[_nt:]
        _fit = {{"A": (_Xt, _ytr), "B": (_Xp, _yp), "C": (np.vstack([_Xp, _Xt]), np.concatenate([_yp, _ytr]))}}["{FIT}"]
        LKZ = fit_predict(_fit[0], _fit[1], _Xb, len(cls), C=0.1)
        assert LKZ.shape == S2.shape and np.isfinite(LKZ).all()
        _l = S2.argmax(1); S2 = S2 + {LW} * LKZ; log("lik reader: labels changed", int((S2.argmax(1) != _l).sum()))
    except Exception as e:
        log("lik reader failed, ntl10 kept:", repr(e))
'''
src = src.replace(anchor, blk + anchor).replace('OUT = "/kaggle/working/ntl10"', 'OUT = "/kaggle/working/ntl11"')
fin["source"] = src
lik = (here / "ours_lik.py").read_text()
nb["cells"].insert(len(nb["cells"]) - 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lik})
md = nb["cells"][0]; ms = md["source"] if isinstance(md["source"], str) else "".join(md["source"])
md["source"] = ms.replace("# ntl10-qlr4", "# ntl11-lik", 1) + (f"\n\nntl11: + own lab-proxy likelihood reader (`kernels/ntl11/ours_lik.py`, `kernels/ntl11/build_sub.py`; "
    f"features of train/pool from our GPU session yasunorim/ntl11-lik-probe), set {SET}, fit {FIT}, weight {LW}. Open LMs used as parts only: "
    + ", ".join(SRCM[m] for m in MODELS) + ".")
d = here / "sub"; d.mkdir(exist_ok=True); (d / "main.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
meta = json.loads((here.parent / "ntl10" / "sub" / "kernel-metadata.json").read_text())
meta.update(id="yasunorim/ntl11-lik", title="ntl11-lik")
meta["kernel_sources"] = meta["kernel_sources"] + ["yasunorim/ntl11-lik-probe"]
meta["model_sources"] = sorted(set(meta["model_sources"]) | {SRCM[m] for m in MODELS})
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1)); print("wrote", d, meta["model_sources"])
