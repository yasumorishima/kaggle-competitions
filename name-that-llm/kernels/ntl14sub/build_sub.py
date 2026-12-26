# ntl14-dom submission kernel (yasunorim, kaggle-notes #26) = ntl13-all18 (LB 0.625; kernels/ntl13sub/sub as built by
# kernels/ntl13sub/build_sub.py) + ONE new part: the 4B reader adapted in-domain on train.csv (yasunorim/ntl14-dom, output
# folder dom/: the all18 adapter continued on all train rows, own torch trainer kernels/ntl14dom). Its z-scored test logits enter
# the score before famev with weight W_D, and the all18 reader's weight becomes W_A (8.0 = unchanged; 0.0 = replaced).
# Weights come from the prompt-grouped OOF (tools/ntl14_oof.py, halves confirm). It runs AFTER the GLM likelihood passes, so it
# can never take their time; it is skipped (= ntl13 exactly) if less than SKIP_H hours of the 9 are left or if the T4 copy does
# not reproduce the adapter's own train logits (full_train_logits.npy, CHECK rows: mean r >= R_MIN, argmax agreement >= A_MIN).
#   python3 build_sub.py W_A W_D   -> kernels/ntl14sub/sub (yasunorim/ntl14-dom-sub)
import json, sys, pathlib
W_A = float(sys.argv[1]); W_D = float(sys.argv[2]); R_MIN, A_MIN, CHECK, SKIP_H = 0.98, 0.85, 32, 8.55
here = pathlib.Path(__file__).parent; R = here.parent
nb = json.loads((R / "ntl13sub" / "sub" / "main.ipynb").read_text())
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
ci = [i for i, c in enumerate(nb["cells"]) if src(c).startswith("# ==== ours (yasunorim): ntl10 Qwen3-4B LoRA reader, inference")]; assert len(ci) == 1
nb["cells"][ci[0]]["source"] = (R / "ntl10" / "ours_qlr4.py").read_text()     # 12-26: accepts the dom report (starts from qlr_all18)
fin = nb["cells"][-1]; s = src(fin)
old = "    S2, nclose = apply_famev(S2, Ffam, list(cls), LAM, GAP)\n"
assert s.count(old) == 1 and s.count("S2 = S2 + 8.0 * DBT") == 1
new = f'''    try:   # ntl14: the 4B reader adapted on train.csv (yasunorim/ntl14-dom, dom/), checked against its own train logits
        import glob as _g14, os as _o14, time as _t14
        assert _t14.time() - _NB_T0 < {SKIP_H} * 3600, "not enough time left for the dom reader"
        assert DBT is not None and _src == "ntl13-tpu qlr_all18", "all18 reader missing"
        _root = _o14.path.dirname(sorted(_g14.glob("/kaggle/input/**/dom/lora.pt", recursive=True))[0])
        _J = np.load(f"{{_root}}/full_train_logits.npy"); assert len(_J) == len(tr)
        _sel = np.sort(np.random.RandomState(1).choice(len(tr), {CHECK}, replace=False))
        _T = qlr4_scores(list(te.text.values) + list(tr.text.values[_sel]), list(cls), log=log, raw=True, adapter="dom")
        _Tte, _Ttr = _T[:len(te)], _T[len(te):]; _Jt = _J[_sel]
        _r = float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(_Ttr, _Jt)])); _a = float(np.mean(_Ttr.argmax(1) == _Jt.argmax(1)))
        log("ntl14 dom check vs its train logits: mean r", round(_r, 5), "argmax agree", round(_a, 4), "need", {R_MIN}, {A_MIN})
        assert _r >= {R_MIN} and _a >= {A_MIN}, "dom adapter does not reproduce its train logits"
        DOM = (_Tte - _Tte.mean(1, keepdims=True)) / (_Tte.std(1, keepdims=True) + 1e-9); assert DOM.shape == S2.shape and np.isfinite(DOM).all()
        _l = S2.argmax(1); S2 = S2 + ({W_A} - 8.0) * DBT + {W_D} * DOM; log("ntl14 dom reader (w_all18 {W_A}, w_dom {W_D}): labels changed", int((S2.argmax(1) != _l).sum()))
    except Exception as e:
        log("ntl14 dom reader skipped, ntl13 kept:", repr(e))
'''
s = s.replace(old, new + old); compile(s, "fin", "exec"); fin["source"] = s
md = nb["cells"][0]; ms = src(md); assert ms.startswith("# ntl13-all18")
md["source"] = ms.replace("# ntl13-all18", "# ntl14-dom", 1) + (
    f"\n\nntl14: adds the 4B reader adapted in-domain on train.csv (yasunorim/ntl14-dom, own torch trainer `kernels/ntl14dom`), "
    f"weights all18 {W_A} / dom {W_D} from the prompt-grouped OOF; skipped (= ntl13) if short of time or if its train-logit check fails "
    "(`kernels/ntl14sub/build_sub.py`).")
d = here / "sub"; d.mkdir(exist_ok=True); (d / "main.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
meta = json.loads((R / "ntl13sub" / "sub" / "kernel-metadata.json").read_text())
meta.update(id="yasunorim/ntl14-dom-sub", title="ntl14-dom-sub"); meta["kernel_sources"] = meta["kernel_sources"] + ["yasunorim/ntl14-dom"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1)); print("wrote", d, W_A, W_D, meta["kernel_sources"])
