# ntl10 submission kernel = ntl6-p18famev (the ntl7 recipe with the prompt-centred readers removed) + DW * our Qwen3-4B LoRA
# reader (ours_qlr4.py, LoRA from our GPU session yasunorim/ntl-qlr4-train), added before the famev gate. GPU T4 x2 kernel:
# one merged fp16 copy of the 4B reader per T4, rows split between them (est. ~5 min for 4,000 rows on two T4s, ~10 min on one;
# the CPU stack is ~55 min, so the whole rerun is ~1.2 h of the 9 h limit). Same structure as kernels/ntl9/build_sub.py.
#   python3 build_sub.py DW [ADAPTER_KERNEL]   -> kernels/ntl10/sub (yasunorim/ntl10-qlr4)
#     DW: reader weight, picked on the 4B train logits with tools/dbt_oof.py (halves select / confirm, real ntl9 stack OOF)
#     ADAPTER_KERNEL: default yasunorim/ntl-qlr4-train; yasunorim/ntl-qlr4-resume if training needed the second run
import json, sys, pathlib
DW = float(sys.argv[1]); SRC = sys.argv[2] if len(sys.argv) > 2 else "yasunorim/ntl-qlr4-train"
here = pathlib.Path(__file__).parent
b7 = (here.parent / "ntl7" / "build.py").read_text()
a = b7.index("    try:   # ntl7: prompt-centred pool readers"); z = b7.index("    S2, nclose = apply_famev(")
blk = f'''    try:   # ntl10: our Qwen3-4B LoRA reader fit on the Open Pool v19 (LoRA from {SRC})
        DBT = qlr4_scores(te.text.values, list(cls), log=log)
        assert DBT.shape == S.shape and np.isfinite(DBT).all()
        _l = S2.argmax(1); S2 = S2 + {DW} * DBT; log("qlr4 reader: labels changed", int((S2.argmax(1) != _l).sum()))
    except Exception as e:
        log("qlr4 reader failed, p18famev kept:", repr(e))
'''
b8 = b7[:a] + blk + b7[z:]
for x, y in (('mode = sys.argv[1]; assert mode == "prel"\nLAM, GAP, W, NGW, PRW = map(float, sys.argv[2:7])',
              'mode = "sub"; LAM, GAP, W, NGW, PRW = 0.5, 0.4, 0.35, 0.0, 0.0'),
             ('prl = (here / "ours_prel.py").read_text()', 'prl = (pathlib.Path(__file__).parent.parent / "ntl10" / "ours_qlr4.py").read_text()'),
             ('name = "ntl7-prel"', 'name = "ntl10-qlr4"'),
             ('d = here / mode; d.mkdir(exist_ok=True)', 'd = pathlib.Path(__file__).parent.parent / "ntl10" / mode; d.mkdir(exist_ok=True)'),
             ('"kernel_sources": [], "model_sources": []', f'"kernel_sources": ["{SRC}"], "model_sources": ["qwen-lm/qwen-3/Transformers/4b-base/1"]'),
             ('"crtproduction/name-that-llm-open-pool"', '"yasunorim/ntl-pool-v19"'),   # 12-18: the public pool moved to v25 and broke the v19 prefix
             ('"enable_gpu": False, "enable_tpu": False,', '"enable_gpu": True, "enable_tpu": False, "machine_shape": "NvidiaTeslaT4",'),
             ("`kernels/ntl7/ours_prel.py`, `kernels/ntl7/build.py`", f"`kernels/ntl10/ours_qlr4.py`, `kernels/ntl10/qlr4_train.py` (LoRA: our GPU session {SRC}, Qwen3-4B-base fine-tuned on the pool v19 only), `kernels/ntl10/build_sub.py`"),
             ("`crtproduction/name-that-llm-open-pool` (pinned to its version 19 prefix;", "`crtproduction/name-that-llm-open-pool` (CC BY-SA 4.0; its version 19 prefix, read from our private pin `yasunorim/ntl-pool-v19`;"),
             ("prompt-centred style and n-grams)", f"own Qwen3-4B LoRA reader w {DW})"),
             ('OUT = "/kaggle/working/ntl7"', 'OUT = "/kaggle/working/ntl10"')):
    assert x in b8, x; b8 = b8.replace(x, y)
b8 = b8.replace('here = pathlib.Path(__file__).parent; nl = here.parent.parent', 'here = pathlib.Path(__file__).parent.parent / "ntl7"; nl = here.parent.parent')
assert "prel_ngram_reader" not in b8 and "load_pool_groups" not in b8 and "(here / \"ours_prel.py\")" not in b8 and "qlr_scores(" not in b8
exec(compile(b8, "ntl10_build", "exec"), {"__file__": str(here.parent / "ntl7" / "build.py"), "__name__": "__main__"})
