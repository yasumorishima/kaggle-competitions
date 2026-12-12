# enveda-casmi26/data — own data (no competition files, no per-molecule truth)

- `b5x/val_summary_20261212.json`: local paired validation of the b5x bundle (kernels/b5x/build_val.py; 400
  e180-not-in-train + 250 np-examples molecules; arms base/F/N/AE/FN/FNAE; MRR@25 per class, paired diff, bootstrap 95%).
  The F+AE arm (default bundle) was derived from the same ranks: all +0.0061 [+0.0014, +0.0115], 30 up / 10 down.
- `b5x2/val_rules_20261212.json`: b5x2 (widened analog-edit insertion) offline rule comparison on the same 650 molecules
  (kernels/b5x2/val_rules.py; 75 settings TAU x K x P, exploration / confirmation halves). No setting beats b5x's rule:
  best on exploration (TAU 0.95, K 1, P 0.20) is -0.0015 on confirmation; the truth is among the products for only 7-8
  of 400 e180 molecules at any TAU, so wider insertion has almost nothing to find.
- `b5x3/bound_20261212.json`: upper bound for a wider analog-edit vocabulary (eval/ae/bound3.py; e180-not-in-train 400):
  truth among the products 7 (b5x vocabulary, tau 0.95) -> 10 (all vocabularies, 0.95) -> 13 (0.80-0.85); the NP
  additions add 0, the gain comes from med-chem series edits and substituent moves. 6 extra molecules / 400 = 1.95
  public molecules even if every one were ranked first, so b5x3 was stopped at the bound (coordinator rule: >= 2).
- `b5r_gap/`：12-12 の差の分解と b5r の手元の対（`slot_c4_ranks.csv`＝slot 形の c4 の正解の順位、`gate_c1o_ranks.csv`＝全面の並べ替え版の c1o、`c4_vt.csv`・`e180_vt.csv`＝公開の仮想層 VT の窓に正解が入るか。道具は `kernels/b5t/vt_probe.py`）。
