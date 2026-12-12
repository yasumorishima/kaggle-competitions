"""Build kernels/b5r/main.py = kernels/b5x/main.py (b5x-1, LB 0.315: b5 + own F + own AE) + the own re-ranker R.

    python enveda-casmi26/kernels/b5r/build.py [model=<b5r_model.txt>] [mode=slot|gate]

R (own code): ours_rankfeat.py (31 features per candidate from b5's own channels + RDKit descriptors; the model sees
28 of them, never the library columns) and a LightGBM lambdarank model trained by train_ranker.py on held-out
class-2 simulations (Enveda-180 + COCONUT structures with all their spectra stripped from the library and the analog
index; enveda-np-examples never used for fitting or choosing).
mode=slot (default, the submitted form): only molecules with no library match at the gate; b5's order is kept for
  every candidate that has library spectra, and the candidates WITHOUT spectra (where a hidden class-2/3 answer can
  only be) are re-ordered by R among the positions they already hold. A class-1 answer cannot move.
mode=gate: R's score (x0.7 below 0.5 as b5) replaces b5's fusion for molecules with no gate match.
The library gate (lib >= 0.8 -> on top) and b5x's F + AE bundle after it are unchanged. Any error in R for a
molecule keeps b5's order for that molecule. kernels/b5x is not touched (its built main.py is read).
"""
import base64
import os
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
kv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
MODEL = kv.get("model", os.path.join(HERE, "b5r_model.txt"))
MODE = kv.get("mode", "slot")
assert MODE in ("slot", "gate")
src = open(os.path.join(HERE, "..", "b5x", "main.py"), encoding="utf-8").read()
feat = open(os.path.join(HERE, "ours_rankfeat.py"), encoding="utf-8").read()
model_txt = open(MODEL, encoding="utf-8").read()


def rep(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new, 1)


rep('"""CASMI26 B5X = b5 + own bundle (',
    '"""CASMI26 B5R = b5x + the own re-ranker R (kernels/b5r, mode ' + MODE + '). B5X = b5 + own bundle (')
HEAD = r'''

# ==== b5r (kernels/b5r/build.py): own re-ranker R ====
exec(compile(''' + repr(feat) + r''', "ours_rankfeat", "exec"))
import base64 as _b64, zlib as _zl  # noqa: E401
B5R_MODEL_TXT = _zl.decompress(_b64.b64decode(''' + repr(base64.b64encode(zlib.compress(model_txt.encode(), 9)).decode()) + r''')).decode()
B5R_MODE = ''' + repr(MODE) + r'''
B5R_STATS = {"ranked": 0, "fallback": 0, "gated_skip": 0, "top1_changed": 0}

'''
anchor = "\n\ndef main():"
assert src.count(anchor) == 1
src = src.replace(anchor, HEAD + anchor, 1)
rep('    smi = dict(zip(S.inchikey14, S.smiles))\n',
    '    smi = dict(zip(S.inchikey14, S.smiles))\n    fmass = dict(zip(S.inchikey14, S.fM))\n'
    '    b5r_model = lgb.Booster(model_str=B5R_MODEL_TXT)\n')
rep('    out = []\n    for mid, g in test.groupby("molecule_id"):\n        cands = cand[mid]\n',
    '    out = []\n    for mid, g in test.groupby("molecule_id"):\n        cands = cand[mid]\n        b5r_p = None\n')
rep('            if TP_F != 1.0:\n                dem = ',
    '            b5r_ok = False\n'
    '            if any(lib[c] >= LIB_GATE for c in cands):\n'
    '                B5R_STATS["gated_skip"] += 1\n'
    '            else:\n'
    '                try:\n'
    '                    _X = b5r_feats(cands, np.array([ana[c] for c in cands]), ll, np.array([lib[c] for c in cands]),\n'
    '                                   M, items, np.array([bool(lib_by_ik.get(c)) for c in cands]),\n'
    '                                   np.array([fmass[c] for c in cands]), float(tm.M[mid]),\n'
    '                                   [smi.get(c) for c in cands], len(g),\n'
    '                                   str(g.ionization_mode.iloc[0]).lower().startswith("p"), LIB_GATE, POW)\n'
    '                    _p = b5r_model.predict(_X[:, [FEATS.index(f) for f in MODEL_FEATS]])\n'
    '                    if len(_p) == len(cands) and np.all(np.isfinite(_p)):\n'
    '                        b5r_ok = True\n'
    '                        if B5R_MODE == "gate":\n'
    '                            pred = final_score(_p, _X[:, FEATS.index("has_spec")], _X[:, FEATS.index("lib")], LIB_GATE)\n'
    '                        else:\n'
    '                            b5r_p = dict(zip(cands, np.asarray(_p, float)))\n'
    '                except Exception as _e:  # keep b5\'s order for this molecule\n'
    '                    log("B5R fallback", mid, repr(_e)[:200])\n'
    '                B5R_STATS["ranked" if b5r_ok else "fallback"] += 1\n'
    '            if TP_F != 1.0 and not (b5r_ok and B5R_MODE == "gate"):\n                dem = ')
rep('        ranked = sorted(cands, key=lambda c: -score[c])[:25]\n',
    '        ranked = sorted(cands, key=lambda c: -score[c])\n'
    '        if b5r_p is not None:\n'
    '            try:\n'
    '                _free = [i for i, c in enumerate(ranked) if not lib_by_ik.get(c)]\n'
    '                _new = list(ranked)\n'
    '                for i, c in zip(_free, sorted([ranked[i] for i in _free], key=lambda c: -b5r_p[c])):\n'
    '                    _new[i] = c\n'
    '                B5R_STATS["top1_changed"] += int(bool(_new) and _new[0] != ranked[0])\n'
    '                ranked = _new\n'
    '            except Exception as _e:\n'
    '                log("B5R slot fallback", mid, repr(_e)[:200])\n'
    '        ranked = ranked[:25]\n')
rep('    sub.to_csv("submission.csv", index=False)\n    log("wrote", len(sub), "rows")\n',
    '    sub.to_csv("submission.csv", index=False)\n    log("wrote", len(sub), "rows", "B5R", B5R_MODE, B5R_STATS)\n')
open(os.path.join(HERE, "main.py"), "w", encoding="utf-8").write(src)
print("wrote", os.path.join(HERE, "main.py"), len(src))
