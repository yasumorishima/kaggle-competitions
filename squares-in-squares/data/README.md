# squares-in-squares/data（自前のデータだけ。第三者の座標表は入れない）

- `own_v1/per_n.csv`：v1（2026-12-12）の n ごとの L・点・格子の点・族（band／lift(band)／opt／grid）・自前の検証の可否。`own/build.py` の出力から `own/summarize.py` で作成。
- `own_v1/ranges.csv`：v1 の 100 本ごとの点・格子との差・改善した n の数と、族ごとの寄与。合計 23.9241（主催の採点でも同じ値・全 n 合格）。
- `own_v2/`：v2（作業中に更新）の同じ形の要約。`data/opt/` の自前の最適化の結果（n ごとの json）を build に入れたもの。
- `own_v3/`：v3（帯の段数を 14 まで・帯の各行の間引き／寄せ＋角の貪欲詰め＝bandx）の同じ形の要約。
- `own_v4/`：v4（bandx の探索を最後まで・各行の座標降下＋長方形の帯 bandr）の同じ形の要約。
- `bandr.json`：bandr 族のレシピ（帯を (L−i)×(L−j) の長方形に入れ、右に i 列・上に j 行の軸の正方形を足す。段数 r・c・c2・各行の (間引き数, 寄せ方) または null・i・j）。引数だけ。
- `bandx.json`：bandx 族のレシピ（段数 r・c・c2・各行の (間引き数, 寄せ方)）。座標ではなく自前の作図の引数だけ。build.py が読む。
- `opt/n*.json`：自前の最適化（`own/opt.py`・`own/fastopt.py`）で見つけ、自前の検証器で確かめた配置（L と各正方形の x, y, 角）。
