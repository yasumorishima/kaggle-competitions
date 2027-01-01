# kumo0101 — component KT: NVIDIA Kumo Tabular (01-01)
- `src/search1226/cv_kumo.py` (OOF, medium regressor, 8 estimators, own RMST pseudo-values, coxN's 75 cols) and `src/search1226/eval_ft.py` (rows named +ft = +KT, "ft for TabPFN" = KT in place of TabPFN; "plain" rows for seeds 101/102 are placeholders).
- `eval_m_all.tsv`: seeds 100-102. Single KT C obs 0.6488/0.6479/0.6381. +KT w1: obs +0.0024 [+0.0016,+0.0028], w_eq +0.0024 [+0.0015,+0.0033]. KT for TabPFN (w2): obs +0.0024 [+0.0010,+0.0035], w_eq +0.0026 [+0.0009,+0.0042]. Shuffled control −0.0008 / −0.0024.
- LB: coxKR 0.71 (1st of 26 in the unrounded order, first version above coxG), coxKT 0.71 (5th).
