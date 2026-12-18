# ntl8 submission kernel = ntl6-p18famev (byte-for-byte the ntl7 recipe with the prompt-centred readers removed) + DW * our
# DeBERTa-v3 reader (ours_dbt.py, weights from our TPU session yasunorim/ntl-dbt-train), added before the famev gate.
#   python3 build_sub.py DW   (called by build.py sub DW)
import json, sys, pathlib, re
DW = float(sys.argv[1]); here = pathlib.Path(__file__).parent
b7 = (here.parent / "ntl7" / "build.py").read_text()
a = b7.index("    try:   # ntl7: prompt-centred pool readers"); z = b7.index("    S2, nclose = apply_famev(")
dbt_block = f'''    try:   # ntl8: our DeBERTa-v3 reader fit on the Open Pool v19 (weights from yasunorim/ntl-dbt-train)
        DBT = dbt_scores(te.text.values, list(cls), log=log)
        assert DBT.shape == S.shape and np.isfinite(DBT).all()
        _l = S2.argmax(1); S2 = S2 + {DW} * DBT; log("dbt reader: labels changed", int((S2.argmax(1) != _l).sum()))
    except Exception as e:
        log("dbt reader failed, p18famev kept:", repr(e))
'''
b8 = b7[:a] + dbt_block + b7[z:]
for x, y in (('mode = sys.argv[1]; assert mode == "prel"\nLAM, GAP, W, NGW, PRW = map(float, sys.argv[2:7])',
              'mode = "dbt"; LAM, GAP, W, NGW, PRW = 0.5, 0.4, 0.35, 0.0, 0.0'),
             ('prl = (here / "ours_prel.py").read_text()', 'prl = (pathlib.Path(__file__).parent.parent / "ntl8" / "ours_dbt.py").read_text()'),
             ('name = "ntl7-prel"', 'name = "ntl8-dbt"'),
             ('d = here / mode; d.mkdir(exist_ok=True)', 'd = pathlib.Path(__file__).parent.parent / "ntl8" / mode; d.mkdir(exist_ok=True)'),
             ('"kernel_sources": []', '"kernel_sources": ["yasunorim/ntl-dbt-train"]'),
             ("`kernels/ntl7/ours_prel.py`, `kernels/ntl7/build.py`", "`kernels/ntl8/ours_dbt.py`, `kernels/ntl8/dbt_train.py` (weights: our TPU session yasunorim/ntl-dbt-train, deberta-v3 fine-tuned on the pool v19 only), `kernels/ntl8/build_sub.py`"),
             ("prompt-centred style and n-grams)", f"own DeBERTa-v3 reader w {DW})"),
             ('OUT = "/kaggle/working/ntl7"', 'OUT = "/kaggle/working/ntl8"')):
    assert x in b8, x; b8 = b8.replace(x, y)
b8 = b8.replace('here = pathlib.Path(__file__).parent; nl = here.parent.parent', 'here = pathlib.Path(__file__).parent.parent / "ntl7"; nl = here.parent.parent')
assert "prel_ngram_reader" not in b8 and "load_pool_groups" not in b8 and "(here / \"ours_prel.py\")" not in b8
exec(compile(b8, "ntl8_build", "exec"), {"__file__": str(here.parent / "ntl7" / "build.py"), "__name__": "__main__"})
