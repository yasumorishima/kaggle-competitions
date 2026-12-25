"""(12-25 val) OOF (5-fold x seeds 100-102, StratifiedKFold on PROGRESS) of the own-4 parts of all submitted versions
that are not stored yet: coxA, coxB (autocv recipes), coxJ / coxM (coxDE + extra J_ / J_,M_), rsf member of coxDE (for coxL).
usage: python3 -I val_assemble.py <src_dir> <data_root> <out.npz>"""
import sys, time, numpy as np
sys.path.insert(0, sys.argv[1])
import autocv as A
D = A.Data(sys.argv[2]); S = [100, 101, 102]
REC = {'coxA': {'feat': 'core0', 'members': ['cox'], 'signs': True, 'prior_mult': 3.0, 'drop_shift': False},
       'coxB': {'members': ['cox'], 'drop_shift': False},
       'coxJown': {'kappa': 0.5, 'members': ['cox', 'wb', 'gb', 'rsf'], 'extra': ['J_']},
       'coxMown': {'kappa': 0.5, 'members': ['cox', 'wb', 'gb', 'rsf'], 'extra': ['J_', 'M_']},
       'DErsf': {'kappa': 0.5, 'members': ['rsf']}}
out = {}
for nm, r in REC.items():
    t0 = time.time(); oof, al = A.run_cv(D, r, S, threads=3)
    assert not al['exceptions'] and not al['count_mismatch'], al
    for s in S:
        out[f'{nm}_real_{s}'], out[f'{nm}_sim_{s}'] = oof[s][0], oof[s][1]
    print(nm, round(time.time() - t0), 's', flush=True); np.savez(sys.argv[3], **out)
