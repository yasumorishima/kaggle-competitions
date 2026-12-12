"""Paired validation for b5x2 (never a submission): writes kernels/b5x2/b5x2_val.py.

    python enveda-casmi26/kernels/b5x2/build.py
    python enveda-casmi26/kernels/b5x2/build_val.py

Same fake test as kernels/b5x/build_val.py (400 e180-not-in-train + 250 np-examples with their spectra out of the
library, the analog index and the ae library); b5x/build_val.py is executed with its paths pointed here, then its
val_bundle is overridden: after b5 and F (b5x's fragment re-rank) it builds the analog-edit product table (all
products with site-model p, own library match) at TAU 0.95 / 0.90 / 0.85 and dumps base lists, F lists, truth and the
tables to b5x2_val_dump.pkl (keys only). val_rules.py then compares insertion rules offline (b5x = K 1, P 0.10, TAU 0.95).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
B5X = os.path.abspath(os.path.join(HERE, "..", "b5x"))
s = open(os.path.join(B5X, "build_val.py"), encoding="utf-8").read()
old_here = "HERE = os.path.dirname(os.path.abspath(__file__))\n"
assert s.count(old_here) == 1
s = s.replace(old_here, "HERE = " + repr(HERE) + "\n", 1)
s = s.replace('open(os.path.join(HERE, "b5x_val.py"), "w", encoding="utf-8").write(src)\nprint("wrote", os.path.join(HERE, "b5x_val.py"), len(src))\n', "")
ns = {"__name__": "b5xval"}
exec(compile(s, os.path.join(B5X, "build_val.py"), "exec"), ns)
src = ns["src"]

OVR = r'''

def val_bundle():   # noqa: F811 -- b5x2: dump the analog-edit tables for the offline rule comparison
    import pickle
    import lightgbm as _lgb
    test, truth, strip = VAL["test"], VAL["truth"], VAL["strip"]
    sub = pd.read_csv("submission.csv", dtype=str, keep_default_na=False)
    base = {str(m): [x for x in s.split(";") if x] for m, s in zip(sub.molecule_id, sub.smiles)}
    model = _lgb.Booster(model_str=b5x_write_mods())
    frs, nls, aes = b5x_spectra(test)
    F = b5x_frag(base, frs, B5X_INFO)
    lib = b5x_ae_library(COMP + "/train.parquet", strip)
    key = lambda s: B5X_S2K.get(s) or b5x_key14(s)  # noqa: E731
    tabs = {}
    for tau in (0.95, 0.90, 0.85):
        t = b5x2_table(F, aes, frs, B5X_INFO, lib, model, tau)
        tabs[tau] = {m: ([(k, float(p)) for k, _, p in prods], lm) for m, (prods, lm) in t.items()}
    dump = dict(truth=truth, base={m: [key(s) for s in l] for m, l in base.items()},
                F={m: [key(s) for s in l] for m, l in F.items()}, tabs=tabs,
                libmax={m: B5X_INFO.get(m, (0.0,))[0] for m in base}, stats=B5X_STATS)
    pickle.dump(dump, open("b5x2_val_dump.pkl", "wb"))
    log("VAL dump", {t: len(v) for t, v in tabs.items()}, json.dumps(B5X_STATS))
'''
anchor = "\n\ndef main():"
assert src.count(anchor) == 1
src = src.replace(anchor, OVR + anchor, 1)
src = src.replace('"""VALIDATION (b5x/build_val.py', '"""VALIDATION (b5x2/build_val.py over b5x/build_val.py', 1)
open(os.path.join(HERE, "b5x2_val.py"), "w", encoding="utf-8").write(src)
print("wrote", os.path.join(HERE, "b5x2_val.py"), len(src))
