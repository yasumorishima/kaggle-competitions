# mitra0101 — component MI: Mitra regressor in coxKR (01-01)
- `src/search1226/cv_mitra.py` (autogluon/mitra-regressor, Apache-2.0, sha256 d8e75c62…, no fine-tuning, 2 estimators, median fill), seeds 100-102; `eval_kr.py` rows mitra / +mitra.
- `evmi.tsv`: single C 0.640 / 0.635 / 0.628 (Kumo Tabular medium 0.649 / 0.648 / 0.638). In place of Kumo: −0.0049 / −0.0060. Added at w1: obs +0.0006 [+0.0003, +0.0010], w_eq +0.0001 [−0.0010, +0.0009]; shuffled control −0.0020 / −0.0004 [−0.0041, +0.0045].
- Verdict: does not help (w_eq mixed and inside the control's spread). Not submitted. About 8 min per fold on 4 CPUs.
