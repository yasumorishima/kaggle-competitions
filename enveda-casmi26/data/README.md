# enveda-casmi26/data — own data (no competition files, no per-molecule truth)

- `b5x/val_summary_20261212.json`: local paired validation of the b5x bundle (kernels/b5x/build_val.py; 400
  e180-not-in-train + 250 np-examples molecules; arms base/F/N/AE/FN/FNAE; MRR@25 per class, paired diff, bootstrap 95%).
  The F+AE arm (default bundle) was derived from the same ranks: all +0.0061 [+0.0014, +0.0115], 30 up / 10 down.
- `b5x2/val_rules_20261212.json`: b5x2 (widened analog-edit insertion) offline rule comparison on the same 650 molecules
  (kernels/b5x2/val_rules.py; 75 settings TAU x K x P, exploration / confirmation halves). No setting beats b5x's rule:
  best on exploration (TAU 0.95, K 1, P 0.20) is -0.0015 on confirmation; the truth is among the products for only 7-8
  of 400 e180 molecules at any TAU, so wider insertion has almost nothing to find.
