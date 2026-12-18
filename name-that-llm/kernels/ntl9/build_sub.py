# ntl9 submission kernel = ntl6-p18famev (the ntl7 recipe with the prompt-centred readers removed) + DW * our Qwen3-1.7B LoRA
# reader (ours_qlr.py, LoRA from our GPU session yasunorim/ntl-qlr-train), added before the famev gate. GPU kernel.
#   python3 build_sub.py DW   (called by build.py sub DW)
import json, sys, pathlib, re
DW = float(sys.argv[1]); here = pathlib.Path(__file__).parent
b7 = (here.parent / "ntl7" / "build.py").read_text()
a = b7.index("    try:   # ntl7: prompt-centred pool readers"); z = b7.index("    S2, nclose = apply_famev(")
dbt_block = f'''    try:   # ntl9: our Qwen3-1.7B LoRA reader fit on the Open Pool v19 (LoRA from yasunorim/ntl-qlr-train)
        DBT = qlr_scores(te.text.values, list(cls), log=log)
        assert DBT.shape == S.shape and np.isfinite(DBT).all()
        _l = S2.argmax(1); S2 = S2 + {DW} * DBT; log("qlr reader: labels changed", int((S2.argmax(1) != _l).sum()))
    except Exception as e:
        log("qlr reader failed, p18famev kept:", repr(e))
'''
b8 = b7[:a] + dbt_block + b7[z:]
for x, y in (('mode = sys.argv[1]; assert mode == "prel"\nLAM, GAP, W, NGW, PRW = map(float, sys.argv[2:7])',
              'mode = "qlr"; LAM, GAP, W, NGW, PRW = 0.5, 0.4, 0.35, 0.0, 0.0'),
             ('prl = (here / "ours_prel.py").read_text()', 'prl = (pathlib.Path(__file__).parent.parent / "ntl9" / "ours_qlr.py").read_text()'),
             ('name = "ntl7-prel"', 'name = "ntl9-qlr"'),
             ('d = here / mode; d.mkdir(exist_ok=True)', 'd = pathlib.Path(__file__).parent.parent / "ntl9" / mode; d.mkdir(exist_ok=True)'),
             ('"kernel_sources": [], "model_sources": []', '"kernel_sources": ["yasunorim/ntl-qlr-train"], "model_sources": ["qwen-lm/qwen-3/Transformers/1.7b-base/1"]'),
             ('"crtproduction/name-that-llm-open-pool"', '"yasunorim/ntl-pool-v19"'),   # 12-18: the public pool moved to v25 and broke the v19 prefix
             ('"enable_gpu": False, "enable_tpu": False,', '"enable_gpu": True, "enable_tpu": False, "machine_shape": "NvidiaTeslaT4",'),
             ("`kernels/ntl7/ours_prel.py`, `kernels/ntl7/build.py`", "`kernels/ntl9/ours_qlr.py`, `kernels/ntl9/qlr_train.py` (LoRA: our GPU session yasunorim/ntl-qlr-train, Qwen3-1.7B-base fine-tuned on the pool v19 only), `kernels/ntl9/build_sub.py`"),
             ("prompt-centred style and n-grams)", f"own Qwen3-1.7B LoRA reader w {DW})"),
             ('OUT = "/kaggle/working/ntl7"', 'OUT = "/kaggle/working/ntl9"')):
    assert x in b8, x; b8 = b8.replace(x, y)
b8 = b8.replace('here = pathlib.Path(__file__).parent; nl = here.parent.parent', 'here = pathlib.Path(__file__).parent.parent / "ntl7"; nl = here.parent.parent')
assert "prel_ngram_reader" not in b8 and "load_pool_groups" not in b8 and "(here / \"ours_prel.py\")" not in b8
exec(compile(b8, "ntl8_build", "exec"), {"__file__": str(here.parent / "ntl7" / "build.py"), "__name__": "__main__"})
