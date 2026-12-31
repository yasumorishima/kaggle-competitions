# data/cv/gap1231 — 12-31：伏せていない因子の「coxN の差」と「公表の差」の食い違いの一覧

- `gap_table.tsv`（`src/search1226/gap_table.py`）：因子ごとに、登録の生の log-HR（raw・1 単位あたり）、coxN が付けている差（coxN＝登録の OOF の点を因子に回帰した傾き×Cox の傾き 0.29、種 100〜102 の平均）、公表の値（pub＝`nvlib_n.PUB_LOGHR`・ECOG は 1 点 0.30、B2・閉経前は RIBECCA）、食い違い×SD（gap_sd）。
- 読み：coxN は登録の生の値によく沿う（raw_gap_sd は META〔n 少〕以外 0.08 未満）。公表との食い違いが一番大きいのは基準の ECOG（coxN 0.073／点・公表 0.30／点・登録の生 0.12±0.06）。
- `src/search1226/val_ecog.py`：ECOG の差を 1 点 0.21（CompLEEment-1 の ECOG 2 の中央値 19.5 対 27.1 か月・PMC9073296・CC BY から：ECOG 2 は全体の平均より約 1.57 点高い）に合わせるずらしを、登録の検証の行に入れた対の差。obs −0.0013／−0.0004／−0.0017、w_equal_thirds −0.0020／−0.0008／−0.0015（種 100〜102）。ECOG を入れ替えた対照 −0.0019〜+0.0009。登録では負〜0。
