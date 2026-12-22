# ntl12 submission kernel (yasunorim, kaggle-notes #26) = ntl10-qlr4 (LB 0.555; kernels/ntl10/sub/main.ipynb as built by
# kernels/ntl10/build_sub.py 8.0) + LW x own exact-model likelihood reader, added after the 4B reader and before the famev gate.
# The test rows are scored inside this kernel under GLM-5.3-Flash and GLM-5.3 by our own streaming scorer
# (kernels/ntl12/ours_glmflash.py); the reader (class-balanced LR on the raw summaries, kernels/ntl12/ours_glmflash.py
# reader_X / reader_fit_predict) is fit on the train rows scored by our kernels yasunorim/ntl12-flash-train and
# yasunorim/ntl12-glm53-train with the same settings (nibble order, 160 text tokens). Any failure keeps ntl10 as it was.
#   python3 build_sub.py LW ORDER_FLASH ORDER_GLM53 [flash_only]   -> kernels/ntl12/sub (yasunorim/ntl12-glmlik)
import json, sys, pathlib
LW, OF, OG = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); FLASH_ONLY = "flash_only" in sys.argv[4:]
here = pathlib.Path(__file__).parent
GT = {"flash": 24000, "glm53": 0}      # tokens per ffn group (memory measured by ntl12-timing)
PASS = 200_000                         # tokens per pass: hidden streams live in CPU RAM (406k in one pass fitted a bare kernel; the test has ~600k)
DEADLINE_H = 8.3                       # hours after the notebook start; a later projected end keeps ntl10 as it was (limit 9 h)
nb = json.loads((here.parent / "ntl10" / "sub" / "main.ipynb").read_text())
fin = nb["cells"][-1]; src = fin["source"] if isinstance(fin["source"], str) else "".join(fin["source"])
anchor = "    S2, nclose = apply_famev("; assert src.count(anchor) == 1 and "ntl10: our Qwen3-4B LoRA reader" in src
blk = f'''    try:   # ntl12: own exact-model likelihood reader (GLM-5.3-Flash{"" if FLASH_ONLY else " + GLM-5.3"}), weight {LW}
        import gc, os as _os, json as _json, glob as _glob, time as _time, torch as _torch
        gc.collect(); _torch.cuda.empty_cache(); _t0 = _time.time()
        log("ntl12 RAM", [q.strip() for q in open("/proc/meminfo").readlines()[:3]])
        def _train_feats(tag, order):
            _rp = sorted(_glob.glob(f"/kaggle/input/**/lik/report.json", recursive=True))
            _rp = [p for p in _rp if _json.load(open(p)).get("tag") == tag and _json.load(open(p)).get("mode") == "train"]
            assert _rp, f"no train report for {{tag}}"
            _R = _json.load(open(_rp[0])); assert _R["ids"] == [str(v) for v in tr.id.values], "train order"
            assert int(list(_R["orders"])[0]) == order and _R["max_text"] == 160
            return np.load(_os.path.join(_os.path.dirname(_rp[0]), f"{{tag}}_o{{order}}.npz"))["F"]
        _Ftr = _train_feats("flash", {OF}); _Gtr = None if {FLASH_ONLY} else _train_feats("glm53", {OG})
        _o, _ = score_rows(list(te.text.values), "/kaggle/input", log=log, orders=({OF},), max_text=160, key=STORE_KEY["flash"], group_tok={GT["flash"]}, max_pass_tokens={PASS}, deadline=_NB_T0 + {DEADLINE_H} * 3600)
        _Fte = _o[{OF}][0]; gc.collect(); _torch.cuda.empty_cache(); log("flash test scored", round(_time.time() - _t0))
        _Gte = None
        if not {FLASH_ONLY}:
            _o, _ = score_rows(list(te.text.values), "/kaggle/input", log=log, orders=({OG},), max_text=160, key=STORE_KEY["glm53"], group_tok={GT["glm53"]}, max_pass_tokens={PASS}, deadline=_NB_T0 + {DEADLINE_H} * 3600)
            _Gte = _o[{OG}][0]; gc.collect(); _torch.cuda.empty_cache(); log("glm53 test scored", round(_time.time() - _t0))
        assert np.isfinite(_Fte[:, 1]).mean() > 0.99
        _ytr = np.searchsorted(cls, tr.model.values)
        LKZ = reader_fit_predict(reader_X(_Ftr, _Gtr), _ytr, reader_X(_Fte, _Gte), len(cls), C=0.1)
        assert LKZ.shape == S2.shape and np.isfinite(LKZ).all()
        _l = S2.argmax(1); S2 = S2 + {LW} * LKZ; log("glm lik reader: labels changed", int((S2.argmax(1) != _l).sum()))
    except Exception as e:
        log("glm lik reader failed, ntl10 kept:", repr(e))
'''
src = src.replace(anchor, blk + anchor).replace('OUT = "/kaggle/working/ntl10"', 'OUT = "/kaggle/working/ntl12"')
fin["source"] = src
lib = (here / "ours_glmflash.py").read_text()
cell = ("# ntl12: own exact-model likelihood scorer (kernels/ntl12/ours_glmflash.py), kept in its own namespace\n"
        f"_NTL12 = {{'__name__': 'ntl12'}}\nexec({lib!r}, _NTL12)\n"
        "score_rows, STORE_KEY, reader_X, reader_fit_predict = (_NTL12[k] for k in ('score_rows', 'STORE_KEY', 'reader_X', 'reader_fit_predict'))\n")
nb["cells"].insert(len(nb["cells"]) - 1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cell})
fc = next(c for c in nb["cells"] if c["cell_type"] == "code"); fs = fc["source"] if isinstance(fc["source"], str) else "".join(fc["source"])
fc["source"] = "import time as _t0m; _NB_T0 = _t0m.time()   # ntl12: start of the notebook, for the deadline\n" + fs
md = nb["cells"][0]; ms = md["source"] if isinstance(md["source"], str) else "".join(md["source"])
md["source"] = ms.replace("# ntl10-qlr4", "# ntl12-glmlik", 1) + (
    f"\n\nntl12: + own exact-model likelihood reader (`kernels/ntl12/ours_glmflash.py`, `kernels/ntl12/build_sub.py`): the test rows are "
    f"scored under GLM-5.3-Flash{'' if FLASH_ONLY else ' and GLM-5.3'} by our own int4 streaming scorer; train features from our GPU sessions "
    f"yasunorim/ntl12-flash-train{'' if FLASH_ONLY else ' and yasunorim/ntl12-glm53-train'}; weight {LW}. Weights used as parts only: "
    "l1ghtsource/glm53-flash-int4-g64-p1..p3 (GLM-5.3-Flash, Z.ai, MIT)" + ("" if FLASH_ONLY else ", l1ghtsource/glm53-int4-g64-p1..p6 (GLM-5.3, Z.ai, GLM-5.3 License)") +
    ". User-turn prefix idea: prvsiyan / estopadilla (public).")
d = here / "sub"; d.mkdir(exist_ok=True); (d / "main.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False))
meta = json.loads((here.parent / "ntl10" / "sub" / "kernel-metadata.json").read_text())
meta.update(id="yasunorim/ntl12-glmlik", title="ntl12-glmlik")
meta["kernel_sources"] = meta["kernel_sources"] + ["yasunorim/ntl12-flash-train"] + ([] if FLASH_ONLY else ["yasunorim/ntl12-glm53-train"])
meta["dataset_sources"] = meta["dataset_sources"] + [f"l1ghtsource/glm53-flash-int4-g64-p{i}" for i in (1, 2, 3)] + \
    ([] if FLASH_ONLY else [f"l1ghtsource/glm53-int4-g64-p{i}" for i in range(1, 7)])
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1)); print("wrote", d, meta["dataset_sources"])
