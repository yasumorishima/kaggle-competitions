# squares-in-squares/data（自前のデータだけ。第三者の座標表は入れない）

- `own_v1/per_n.csv`：v1（2026-12-12）の n ごとの L・点・格子の点・族（band／lift(band)／opt／grid）・自前の検証の可否。`own/build.py` の出力から `own/summarize.py` で作成。
- `own_v1/ranges.csv`：v1 の 100 本ごとの点・格子との差・改善した n の数と、族ごとの寄与。合計 23.9241（主催の採点でも同じ値・全 n 合格）。
