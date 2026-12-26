# ntl14 gate (12-26, kaggle-notes #26) — CPU checks of within-family parts against the ntl13 stack (OOF 0.6787)
`S=<scratchpad> R=name-that-llm`. `base13.py` rebuilds the ntl13 OOF stack; `eval_feat.py name=fam:file[,fam:file]` adds a
within-family score (log-softmax inside the family, centred) at weights 0.25..6, prompt bootstrap CI and half/half confirmation.
Feature makers (write `$S/tasks/ntl14/feat/*.npy`): `exp_src.py gpt|gemini` (pool TF-IDF by row selection / source balance),
`exp_len.py C all|len` (length and style head fit on train folds), `exp_dom.py fam -1,0,20,100` (train-only / pool / pool+train),
`exp_cl.py` (conditional-logit re-weighting of the stack's own parts), `bias.py` (gemini-3.7 bias). Results: `data/sim/ntl14_gate_1226.json`.
