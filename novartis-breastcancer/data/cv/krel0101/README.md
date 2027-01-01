# krel0101 — component KRel: Kumo Relational reads the raw per-visit tables (01-01)
- `src/kumorel.py` (wrapper), `src/search1226/cv_krel.py` (OOF, seeds 100-102, 5 folds, 8 estimators, 1 hop), `eval_kr.py` rows krel / +krel.
- Weights: nvidia/Kumo-Relational regressor.pt (OpenMDW-1.1, sha256 f863b363…), from the official Hugging Face page.
- `evkrel.tsv`: single C 0.599 / 0.600 / 0.605 (Kumo Tabular medium 0.649 / 0.648 / 0.638). In coxKR: replacing Tabular −0.0100 / −0.0103; adding at w1 +0.0002 / +0.0006 (mixed signs, shuffled control −0.0017 / +0.0011); w2 −0.0015 / −0.0012.
- Diagnostic, seed 100 single C: no related tables 0.620, ECOG + PriorMED only 0.608, all eight tables 0.592. The relational model is weaker than Tabular on the same columns, and the raw tables lower it further.
- Verdict: does not help. Not submitted.
