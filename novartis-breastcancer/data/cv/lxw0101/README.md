# lxw0101 — LimiX-16M reads 148 wide columns: masked families kept by number, no meaning given (same column set as coxW). Built with StableAI LimiX.
- NV_WIDE=1 cv_limix.py (RMST target) and cv_psurv.py limix 1095; seeds 100-102; NV_BASE=krls3 eval_krls.py.
- Single C: 0.629 (RMST) / 0.635 (PS1095), vs 0.635-0.648 with 75 columns.
- Added at weight 1 on coxKRLS3: RMST obs −0.0009, w_eq −0.0002; PS1095 +0.0002 / +0.0009. Both inside the shuffled-control range (w_eq up to +0.0035). Does not help.
