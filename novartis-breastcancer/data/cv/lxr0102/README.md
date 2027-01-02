# lxr0102 — LimiX-16M with sample retrieval (GPU only). Built with StableAI LimiX.
- Kaggle GPU kernel yasunorim/novartis-lxretcv v2 (`src/search1226/kcv_lxret.py`, same folds, seeds 100-102).
- Single C: 0.625 (RMST) / 0.622 (PS1095). Without retrieval: 0.635-0.648.
- Added at weight 1 on coxKRLS3: obs −0.0000 / +0.0002, w_eq +0.0005 / +0.0010. Shuffled controls are as large (+0.0015 / +0.0018). Does not help.
