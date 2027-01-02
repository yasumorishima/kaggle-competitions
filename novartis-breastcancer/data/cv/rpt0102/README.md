# rpt0102 — sap-rpt-1-oss (formerly ConTextTab; SAP; code and weights Apache-2.0; sentence embedder all-MiniLM-L6-v2, Apache-2.0).
- `cv_rpt.py` regresses on coxN's 75 columns; masked columns keep their numbered names. Context 2048, bagging 1, CPU. Seeds 100-102.
- Single C: 0.6375 (RMST) / 0.6313 (PS1095).
- Added at weight 1 on coxKRLS3: RMST obs −0.0003, w_eq +0.0002; PS1095 −0.0005 / −0.0002. Shuffled controls reach +0.0029. Does not help.
