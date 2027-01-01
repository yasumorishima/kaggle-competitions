# psh0101 — survival targets at day 365 and 1095 for Kumo Tabular and LimiX, on the coxKRLS base (01-01)
- `cv_psurv.py <model> <out> <seed> <H>`, seeds 100-102; `eval_krls.py` (base = coxKRLS = coxKR + LimiX + PS730 Kumo + PS730 LimiX).
- `evpsh.tsv` (added at w1, mean [min, max] over seeds):
  - **ps1095_limix: obs +0.0013 [+0.0011, +0.0018], w_eq +0.0020 [+0.0013, +0.0023]; shuffled −0.0012 / −0.0022. Passes.**
  - ps1095_kumo: +0.0004 / +0.0005 (inside noise). ps365_kumo: +0.0010 / −0.0002. ps365_limix: −0.0000 / −0.0013.
- 4 forms tried (Bonferroni: the passing one is still positive in all six seed-by-design cells, controls negative).
- Kernel `kernels/coxKRLS3` = coxKRLS + ps1095_limix at w1, fixed before the LB.
