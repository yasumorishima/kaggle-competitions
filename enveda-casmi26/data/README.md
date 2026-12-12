# enveda-casmi26/data — own data (no competition files, no per-molecule truth)

- `b5x/val_summary_20261212.json`: local paired validation of the b5x bundle (kernels/b5x/build_val.py; 400
  e180-not-in-train + 250 np-examples molecules; arms base/F/N/AE/FN/FNAE; MRR@25 per class, paired diff, bootstrap 95%).
  The F+AE arm (default bundle) was derived from the same ranks: all +0.0061 [+0.0014, +0.0115], 30 up / 10 down.
