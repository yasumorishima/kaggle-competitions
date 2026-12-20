# squares-in-squares/data（自前のデータだけ。第三者の座標表は入れない）

- `own_v1/per_n.csv`：v1（2026-12-12）の n ごとの L・点・格子の点・族（band／lift(band)／opt／grid）・自前の検証の可否。`own/build.py` の出力から `own/summarize.py` で作成。
- `own_v1/ranges.csv`：v1 の 100 本ごとの点・格子との差・改善した n の数と、族ごとの寄与。合計 23.9241（主催の採点でも同じ値・全 n 合格）。
- `own_v2/`：v2（作業中に更新）の同じ形の要約。`data/opt/` の自前の最適化の結果（n ごとの json）を build に入れたもの。
- `own_v3/`：v3（帯の段数を 14 まで・帯の各行の間引き／寄せ＋角の貪欲詰め＝bandx）の同じ形の要約。
- `own_v4/`：v4（bandx の探索を最後まで・各行の座標降下＋長方形の帯 bandr）の同じ形の要約。
- `own_v5/`：v5（n=19・28・53 の最適化の更新）の同じ形の要約。合計 23.6684（主催の採点の写しでも同じ）。
- `own_v6/`：v6（傾いた長方形の塊 brect と、角の切り込みつきの帯 bandc を追加）の同じ形の要約。小さい n の最適化（`own/smalln.py`）も含めて合計 22.9452（主催の採点の写しでも同じ・全 n 合格）。
- `brect.json`：brect 族のレシピ（45° の r 行×p 個の長方形の塊。長辺は x+y=c と x+y=c+r√2、短辺は x−y=−L+e から p√2 の幅、L=(c+c2+r√2)/2。周りは軸の正方形を四隅から貪欲に詰める）。`own/brect_search.py` の出力。引数だけ。
- `bandc.json`：bandc 族のレシピ（帯の各行を、左上の角の直線 x−y=−L+e と右下の角の直線 x−y=L−e2 で切り、切った側に寄せる。軸の正方形は角ごとの格子から詰める zone_fill）。`own/bandc_search.py` の出力。引数 (r, c, c2, e, e2) だけ。
- `cell/results.csv`：境目の単位胞の試算（`own/cellopt.py`）。周期 k 段・自由な正方形 N 個ごとの最良の壁の位置 c・周期あたり／長さあたりの無駄・軸／45°／他の角の正方形の数。直線の境目の 0.354 を下回る胞は 0。
- `bandr.json`：bandr 族のレシピ（帯を (L−i)×(L−j) の長方形に入れ、右に i 列・上に j 行の軸の正方形を足す。段数 r・c・c2・各行の (間引き数, 寄せ方) または null・i・j）。引数だけ。
- `bandx.json`：bandx 族のレシピ（段数 r・c・c2・各行の (間引き数, 寄せ方)）。座標ではなく自前の作図の引数だけ。build.py が読む。
- `opt/n*.json`：自前の最適化（`own/opt.py`・`own/fastopt.py`）で見つけ、自前の検証器で確かめた配置（L と各正方形の x, y, 角）。
- `strip.json`：strip 族（`own/strip.py`）のレシピ（L・ブロックの p×q・左の帯と上の帯の棒の個数 m・位相・端の行数）。引数だけ。`own/strip.py 10 31 OUT` の探索で今の表より良かった n だけ。
- `gap_1220/gap_by_range_deficit.csv`：12-20 の差の再分解。n の範囲 × d/K の帯（K＝最前線の L の切り上げ・d＝K²−n）ごとの点の差・遅れている本数・1 本あたりの無駄の差（個）。最前線の L の値だけを使った集計で、n ごとの値や座標は入れない。
- `gap_1220/gap_by_family.csv`：同じ差を当方の族（bandc・strip・grid など）ごとに足したもの。
