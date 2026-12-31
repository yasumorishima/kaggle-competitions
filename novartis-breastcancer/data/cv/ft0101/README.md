# ft0101 — component FT: TabICL v2 fine-tuned on the training fold (01-01)
- `src/search1226/cv_ft.py` (OOF, plain TabICL on the same folds as the paired control) and `src/search1226/eval_ft.py`.
- Seed 100, 5 folds, own RMST pseudo-values, coxN's 75 columns. FinetunedTabICLRegressor (BSD-3), 30 epochs, early stopping.
- `eval_lr1e-5_s100.tsv`: default lr 1e-5 — Spearman(plain, ft) 0.992, single C 0.6397 vs plain 0.6402; +ft on coxN obs +0.0007, w_eq +0.0002.
- `eval_lr1e-4_s100.tsv`: lr 1e-4 — Spearman 0.953, single C 0.6358 (worse), +ft on coxN obs +0.0003, w_eq +0.0003; FT in place of TabPFN −0.0019 / −0.0021; shuffled control −0.0016 / −0.0012.
- Verdict: fine-tuning does not help (2 forms tried). Seeds 101/102 not run (the 1e-5 form equals plain TabICL, the 1e-4 form is worse alone).
