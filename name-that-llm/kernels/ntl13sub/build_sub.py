# ntl13-all18 submission kernel (yasunorim, kaggle-notes #26) = ntl12-glmlik (LB 0.588; kernels/ntl12/sub/main.ipynb as built by
# kernels/ntl12/build_sub.py 3.0 ...) with ONE part swapped: the Qwen3-4B LoRA reader now uses the adapter that the JAX TPU
# session yasunorim/ntl13-tpu trained on all usable Open Pool v19 rows of the 18 models (qlr_all18; ntl10 saw 6,000 rows per
# model). Same weight (8.0) as the ntl10 reader it replaces, so no weight was searched for the swap.
# Prompt-grouped OOF on the ntl12 stack (0.6569): +0.0218 [0.011, 0.032], halves confirm +0.004 / +0.028.
# Safety: the kernel also scores CHECK train rows with the new adapter and compares them with the JAX train logits the OOF was
# judged on (qlr_all18/train_logits.npy). If they disagree (mean row correlation < R_MIN or argmax agreement < A_MIN), or the
# new adapter fails, the ntl10 adapter (yasunorim/ntl-qlr4-train, qlr/) is used exactly as in ntl12.
#   python3 build_sub.py [R_MIN A_MIN]   -> kernels/ntl13sub/sub (yasunorim/ntl13-all18)
import json, sys, pathlib
R_MIN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.98; A_MIN = float(sys.argv[2]) if len(sys.argv) > 2 else 0.85; CHECK = 32
here = pathlib.Path(__file__).parent; R = here.parent
nb = json.loads((R / "ntl12" / "sub" / "main.ipynb").read_text())
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
old_lib = (R / "ntl10" / "sub" / "main.ipynb")
ci = [i for i, c in enumerate(nb["cells"]) if src(c).startswith("# ==== ours (yasunorim): ntl10 Qwen3-4B LoRA reader, inference")]; assert len(ci) == 1
nb["cells"][ci[0]]["source"] = (R / "ntl10" / "ours_qlr4.py").read_text()
fin = nb["cells"][-1]; s = src(fin)
old = '''    try:   # ntl10: our Qwen3-4B LoRA reader fit on the Open Pool v19 (LoRA from yasunorim/ntl-qlr4-train)
        DBT = qlr4_scores(te.text.values, list(cls), log=log)
        assert DBT.shape == S.shape and np.isfinite(DBT).all()
        _l = S2.argmax(1); S2 = S2 + 8.0 * DBT; log("qlr4 reader: labels changed", int((S2.argmax(1) != _l).sum()))
    except Exception as e:
        log("qlr4 reader failed, p18famev kept:", repr(e))
'''
assert s.count(old) == 1
new = f'''    DBT = None
    try:   # ntl13: the same 4B reader with the all-rows adapter of our TPU session yasunorim/ntl13-tpu (qlr_all18), checked on train rows
        import glob as _g13
        _root = __import__("os").path.dirname(sorted(_g13.glob("/kaggle/input/**/qlr_all18/lora.pt", recursive=True))[0])
        _J = np.load(f"{{_root}}/train_logits.npy"); assert len(_J) == len(tr)
        _sel = np.sort(np.random.RandomState(0).choice(len(tr), {CHECK}, replace=False))
        _T = qlr4_scores(list(te.text.values) + list(tr.text.values[_sel]), list(cls), log=log, raw=True, adapter="qlr_all18")
        _Tte, _Ttr = _T[:len(te)], _T[len(te):]; _Jt = _J[_sel]
        _r = float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(_Ttr, _Jt)])); _a = float(np.mean(_Ttr.argmax(1) == _Jt.argmax(1)))
        log("ntl13 all18 check vs JAX train logits: mean r", round(_r, 5), "argmax agree", round(_a, 4), "need", {R_MIN}, {A_MIN})
        assert _r >= {R_MIN} and _a >= {A_MIN}, "all18 adapter does not reproduce its train logits"
        DBT = (_Tte - _Tte.mean(1, keepdims=True)) / (_Tte.std(1, keepdims=True) + 1e-9); _src = "ntl13-tpu qlr_all18"
    except Exception as e:
        log("ntl13 all18 reader failed, falling back to the ntl10 adapter:", repr(e))
        try: __import__("torch").cuda.empty_cache()
        except Exception: pass
    try:   # ntl10 adapter (yasunorim/ntl-qlr4-train) only if the all18 adapter failed: then this run equals ntl12
        if DBT is None: DBT = qlr4_scores(te.text.values, list(cls), log=log); _src = "ntl10 qlr"
        assert DBT.shape == S.shape and np.isfinite(DBT).all()
        _l = S2.argmax(1); S2 = S2 + 8.0 * DBT; log("qlr4 reader (" + _src + "): labels changed", int((S2.argmax(1) != _l).sum()))
    except Exception as e:
        log("qlr4 reader failed, p18famev kept:", repr(e))
'''
s = s.replace(old, new)
fin["source"] = s
md = nb["cells"][0]; ms = src(md); assert ms.startswith("# ntl12-glmlik")
md["source"] = ms.replace("# ntl12-glmlik", "# ntl13-all18", 1) + (
    "\n\nntl13: the 4B reader uses the adapter of our TPU session yasunorim/ntl13-tpu (`kernels/ntl13tpu`, own JAX trainer; "
    "all usable Open Pool v19 rows of the 18 models), same weight 8.0; checked against its train logits in this run, "
    "falls back to the ntl10 adapter if they disagree (`kernels/ntl13sub/build_sub.py`).")
compile(s, "fin", "exec")
d = here / "sub"; d.mkdir(exist_ok=True); (d / "main.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
meta = json.loads((R / "ntl12" / "sub" / "kernel-metadata.json").read_text())
meta.update(id="yasunorim/ntl13-all18", title="ntl13-all18"); meta["kernel_sources"] = meta["kernel_sources"] + ["yasunorim/ntl13-tpu"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1)); print("wrote", d, meta["kernel_sources"])
