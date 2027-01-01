# psurv0101 — component PS: a second target (KM survival at day 730, jackknife pseudo-values) for Kumo Tabular and LimiX (01-01)
- `src/search1226/cv_psurv.py` (kumo / limix), seeds 100-102; `eval_kr.py` rows KRL+ps_*.
- `evps.tsv` (differences there are against coxKR). Against coxKRL (= coxKR + LimiX w1), paired per seed:
  - + ps_kumo: obs +0.0002 / +0.0011 / +0.0010, w_eq +0.0012 / +0.0011 / +0.0018
  - + ps_limix: obs +0.0008 / +0.0002 / +0.0009, w_eq +0.0031 / +0.0017 / +0.0031
  - **+ both (w1 each): obs +0.0006 / +0.0010 / +0.0011 (mean +0.0009), w_eq +0.0037 / +0.0017 / +0.0041 (mean +0.0032)**
  - + both at w0.5: obs +0.0008, w_eq +0.0019
  - shuffled controls (vs coxKR, one column each): spread −0.0049 to +0.0070 on w_eq.
- Singles: ps_kumo 0.634-0.644, ps_limix 0.628-0.634.
- Chosen before the LB: coxKRLS = coxKRL + ps_kumo + ps_limix at weight 1 each (the form with the largest mean and all six positive). Forms tried: 4.
