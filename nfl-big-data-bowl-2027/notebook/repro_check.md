# 公開 Notebook の下書きの再現チェック（2026-11-30）

- 対象：`notebook/bdb27_public.py`（Kaggle の script 形式・`# %%` のセル）と `writeup/writeup.md`（1,751 語・図 8 枚）。
- 実行：`BDB_DATA=/home/user/bdbdata/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027 BDB_OUT=<scratchpad> python3 notebook/bdb27_public.py`（cloud コンテナ・CPU 4 コア・キャッシュなし）。
- **実行時間：3 分 56 秒**（壁時計。基準の 30 分以内に収まります）。一番重いのは試合の追跡 CSV（2.1 GB）の読み込みと 1 プレーごとの特徴で、約 90 秒です。ブートストラップと並べ替え（MixedLM 200 回・GEE 300 回・GEE 1,000 回）は 4 プロセスで並列にしています。乱数の列は先に順番どおり作るので、並列にしても桁は変わりません。
- **結果：writeup の数字 86 個のうち 86 個が、writeup と同じ桁で一致しました（不一致 0）。**
  - 乱数を使う数字（ブートストラップ・並べ替え）も、元のスクリプトと同じ種と同じ呼び出し順にしているので、区間まで一致します。
- 図：9 枚すべてを出力先に保存します（`fig1_hoop_getoff.png` 〜 `fig9_forward_check.png`。12-02 に図 8 の地図を足し、前向きの検証は図 9 に繰り下げ）。数字の表は `numbers.csv` にも書き出します。repo の `figs/` は上書きしません（12-01 からは、この Notebook の出力を手で `figs/` に写したものを正本にしています）。
- `analysis/` からは何も import していません。必要な部分を Notebook の中に書き直しています。

## 数字と、元にしたスクリプト

| writeup の箇所 | 元のスクリプト（関数） | Notebook の節 |
|---|---|---|
| Data（118・115・106、ICC 0.060、縮みの係数 0.94） | `hier.py`（`plays`・`blup`） | 1・2 |
| 図 5（115 人、30 プレー未満で 0.63） | `fig_paths.py`（閉じた形の EB） | 2 |
| 図 4（109 人、6.3–6.6 秒・8.4–9.2 秒） | `fig_paths.py` | 2 |
| Result 1：年ごとの ρ（+0.10・+0.49・+0.33）、図 1 | `fig_hoop.py`（生の平均・30 プレー以上・103 人） | 3 |
| Result 1：R² −0.006・+0.082 | `focus.py` → `db_outcome.test`（生の平均・103 人） | 3 |
| Result 1：R² +0.096、上積み +0.036 [+0.007, +0.062] | `hier.py` (a) → `db_outcome.test`（BLUP・106 人） | 3 |
| Result 1：+0.021 秒 [+0.005, +0.037]・p=0.01、SD 0.446 | `hier.py` (b) | 3 |
| Result 2：起用との相関・場面の調整 +0.013・96% | `hier.py` (b)(c) | 4 |
| Result 2：場面の中の ρ、図 2・図 3 | `fig_within.py` | 4 |
| 頑健さ：2023 年 +0.07 [−0.27, +0.42]・OLB −0.43・+0.23・Q p=0.16・+0.34 | `year2023.py`（`fig_within.py` と同じブートストラップ） | 5 |
| Result 3：v10 の ρ（+0.41・+0.44）と偏相関（+0.37・+0.32）、図 6 | `trait_translation.py`・`fig_curve.py` | 6・7 |
| Result 3：GEE +0.146 など、92%・[−0.04, +0.30]、DL 全体 +0.075 | `pillar2c.py` | 7 |
| Result 3：2025 年 −0.21・Brinson・3.2%・Wald p=0.14・3 分位、図 7 | `pillar2d.py` | 7 |
| Result 4：ρ +0.44 [+0.28, +0.58]・+0.43・+0.00 [−0.09, +0.09]・CB・EDGE、図 8 | `forward.py`（対の選び方は `trait_translation.py` の BH q）・`fig_forward.py` | 8 |

## 数字の突き合わせ（Notebook の出力をそのまま表にしたもの）

| # | 節 | 数字 | writeup | notebook | 一致 |
|---|---|---|---|---|---|
| 1 | Data | DL rookies tracked (players.csv) | 118 | 118 | ○ |
| 2 | Data | of them with get-off | 115 | 115 | ○ |
| 3 | Data | analysis set (hoop rep + get-off) | 106 | 106 | ○ |
| 4 | Data | ICC of get-off (MixedLM) | 0.060 | 0.060 | ○ |
| 5 | Data | median shrink factor | 0.94 | 0.94 | ○ |
| 6 | Data | Fig 5 players | 115 | 115 | ○ |
| 7 | Data | shrink factor, < 30 plays (Fig 5) | 0.63 | 0.63 | ○ |
| 8 | Data | Fig 4 DL with a hoop rep | 109 | 109 | ○ |
| 9 | Data | Fig 4 three fastest (s) | 6.3–6.6 | 6.3–6.6 | ○ |
| 10 | Data | Fig 4 three slowest (s) | 8.4–9.2 | 8.4–9.2 | ○ |
| 11 | Data | Fig 4 fastest all edge / slowest all DT | yes | yes | ○ |
| 12 | R1 | rho hoop vs raw get-off, 2023 | +0.10 (n=30) | +0.10 (n=30) | ○ |
| 13 | R1 | rho hoop vs raw get-off, 2024 | +0.49 (34) | +0.49 (34) | ○ |
| 14 | R1 | rho hoop vs raw get-off, 2025 | +0.33 (39) | +0.33 (39) | ○ |
| 15 | R1 | CV R2 base (stopwatch + draft slot) | −0.006 | −0.006 | ○ |
| 16 | R1 | CV R2 hoop alone, raw target | +0.082 | +0.082 | ○ |
| 17 | R1 | CV R2 hoop alone, shrunken target | +0.096 | +0.096 | ○ |
| 18 | R1 | R2 uplift over base (shrunken) | +0.036 | +0.036 | ○ |
| 19 | R1 | uplift interval (write-up says 95%; script used 5-95 pct) | [+0.007, +0.062] | [+0.007, +0.062] | ○ |
| 20 | R1 | hoop sd (s) | 0.446 | 0.446 | ○ |
| 21 | R1 | play-level beta per sd, base-adjusted (s) | +0.021 | +0.021 | ○ |
| 22 | R1 | its 95% CI | [+0.005, +0.037] | [+0.005, +0.037] | ○ |
| 23 | R1 | its p | 0.01 | 0.01 | ○ |
| 24 | R2 | rho hoop vs edge share | −0.37 | −0.37 | ○ |
| 25 | R2 | rho hoop vs third share | −0.32 | −0.32 | ○ |
| 26 | R2 | rho hoop vs shotgun share | −0.25 | −0.25 | ○ |
| 27 | R2 | beta with situation controls (s) | +0.013 | +0.013 | ○ |
| 28 | R2 | its 95% CI | [−0.002, +0.027] | [−0.002, +0.027] | ○ |
| 29 | R2 | its p | 0.09 | 0.09 | ○ |
| 30 | R2 | cluster bootstrap share > 0 | 96% | 96% | ○ |
| 31 | R2 | within: pooled rho | +0.37 | +0.37 | ○ |
| 32 | R2 | within: pooled 95% CI | [+0.20, +0.51] | [+0.20, +0.51] | ○ |
| 33 | R2 | within: Pass plays | +0.34 | +0.34 | ○ |
| 34 | R2 | within: Run plays | +0.25 | +0.25 | ○ |
| 35 | R2 | within: Pass from shotgun | +0.27 | +0.27 | ○ |
| 36 | R2 | within: 1st & 2nd down | +0.32 | +0.32 | ○ |
| 37 | R2 | within: 3rd & 4th down | +0.36 | +0.36 | ○ |
| 38 | R2 | all five situation CIs above 0 | yes | yes | ○ |
| 39 | Rob | 2023 rho | +0.07 | +0.07 | ○ |
| 40 | Rob | 2023 95% CI | [−0.27, +0.42] | [−0.27, +0.42] | ○ |
| 41 | Rob | 2023 players | 31 | 31 | ○ |
| 42 | Rob | 2023 OLB rho | −0.43 | −0.43 | ○ |
| 43 | Rob | 2023 OLB players | 9 | 9 | ○ |
| 44 | Rob | 2023 rho without the 3 most suppressing players | +0.23 | +0.23 | ○ |
| 45 | Rob | Cochran's Q p across years | 0.16 | 0.16 | ○ |
| 46 | Rob | pooled (Fisher) rho | +0.34 | +0.34 | ○ |
| 47 | R3 | CB drill v10 vs game burst rho | +0.41 | +0.41 | ○ |
| 48 | R3 | CB beyond split + weight (partial rho) | +0.37 | +0.37 | ○ |
| 49 | R3 | DT drill v10 vs game burst rho | +0.44 | +0.44 | ○ |
| 50 | R3 | DT beyond split + weight (partial rho) | +0.32 | +0.32 | ○ |
| 51 | R3 | DT/NT rookies with v10 and rush snaps | 41 | 41 | ○ |
| 52 | R3 | pass-rush snaps | 10,600 | 10,600 | ○ |
| 53 | R3 | GEE beta per sd of v10 | +0.146 | +0.146 | ○ |
| 54 | R3 | odds ratio | 1.16 | 1.16 | ○ |
| 55 | R3 | 95% CI (of beta) | [+0.026, +0.265] | [+0.026, +0.265] | ○ |
| 56 | R3 | p | 0.017 | 0.017 | ○ |
| 57 | R3 | with the full base | +0.154 | +0.154 | ○ |
| 58 | R3 | with situation controls | +0.157 | +0.157 | ○ |
| 59 | R3 | GLMM with a player intercept | +0.145 | +0.145 | ○ |
| 60 | R3 | player bootstrap share > 0 | 92% | 92% | ○ |
| 61 | R3 | player bootstrap 95% interval | [−0.04, +0.30] | [−0.04, +0.30] | ○ |
| 62 | R3 | all DL beta | +0.075 | +0.075 | ○ |
| 63 | R3 | all DL p | 0.13 | 0.13 | ○ |
| 64 | R3 | 2025 class beta | −0.21 | −0.21 | ○ |
| 65 | R3 | 2025 class 95% CI | [−0.51, +0.10] | [−0.51, +0.10] | ○ |
| 66 | R3 | 2025 class players | 14 | 14 | ○ |
| 67 | R3 | 2025 without Warren Brinson | +0.00 | +0.00 | ○ |
| 68 | R3 | random 14-player group as low as 2025 | 3.2% | 3.2% | ○ |
| 69 | R3 | Wald p, v10 x year | 0.14 | 0.14 | ○ |
| 70 | R3 | pressure rate, low v10 tercile | 0.060 [0.045, 0.069] | 0.060 [0.045, 0.069] | ○ |
| 71 | R3 | pressure rate, mid v10 tercile | 0.067 [0.041, 0.083] | 0.067 [0.041, 0.083] | ○ |
| 72 | R3 | pressure rate, high v10 tercile | 0.081 [0.065, 0.091] | 0.081 [0.065, 0.091] | ○ |
| 73 | R3 | high / low tercile ratio | 1.35 | 1.35 | ○ |
| 74 | R3 | monotone low < mid < high | yes | yes | ○ |
| 75 | R4 | 2025 rookies pooled | 103 | 103 | ○ |
| 76 | R4 | pooled rho, drill + stopwatch + weight | +0.44 | +0.44 | ○ |
| 77 | R4 | its 90% interval | [+0.28, +0.58] | [+0.28, +0.58] | ○ |
| 78 | R4 | pass rule met (rho >= 0.2, interval > 0) | yes | yes | ○ |
| 79 | R4 | shuffled-target fits (per pair, mean of 200) | +0.00 | +0.00 | ○ |
| 80 | R4 | pooled rho, stopwatch + weight only | +0.43 | +0.43 | ○ |
| 81 | R4 | gain over the stopwatch | +0.00 | +0.00 | ○ |
| 82 | R4 | its 90% interval | [−0.09, +0.09] | [−0.09, +0.09] | ○ |
| 83 | R4 | CB v10, F − S | +0.24 [−0.38, +0.88] | +0.24 [−0.38, +0.88] | ○ |
| 84 | R4 | CB 2025 players | 13 | 13 | ○ |
| 85 | R4 | EDGE v10 -> top speed, F − S | +0.29 [−0.02, +0.67] | +0.29 [−0.02, +0.67] | ○ |
| 86 | R4 | EDGE 2025 players | 14 | 14 | ○ |

## 一致はしたが、writeup の書き方に直したほうがよい点（4 つ）

数字は全部再現できました。ただ、再現の途中で、writeup の言葉と計算の中身がずれている所が 4 つ見つかりました。writeup は今回は編集していません。

1. **Result 1 の「95% bootstrap interval of [+0.007, +0.062]」は、実際は 90% 区間です。**
   - `db_outcome.test` は 5〜95 パーセンタイルを出しています。
   - 同じブートストラップの 95% 区間（2.5〜97.5）は **[+0.001, +0.066]** で、こちらも 0 を超えます。
   - 直し方の案：「90% 区間 [+0.007, +0.062]」と書くか、95% 区間の [+0.001, +0.066] に差し替えます。
2. **Result 3 の「odds ratio of 1.16 [+0.026, +0.265]」は、括弧の中が係数（log オッズ）の区間です。**
   - オッズ比の 95% 区間は [1.03, 1.30] です。
   - 直し方の案：「β +0.146 [+0.026, +0.265]（オッズ比 1.16 [1.03, 1.30]）」。
3. **図 4 の「速い組は 2 周目でも 4–5 yd/s を保ち、遅い組は約 2 yd/s に落ちる」は、同じ経過時間で比べたときにだけ成り立ちます。**
   - 経過時間 4.0〜5.5 秒の平均速度は、速い組が 3.8・3.9・3.6 yd/s、遅い組が 2.9・2.7・2.4 yd/s です。この時間に遅い組はまだ 1 周目から 2 周目への切り返しにいます。
   - 各選手の「自分の 2 周目」の最高速は、速い組 4.8・4.6・4.8、遅い組 4.8・4.6・3.9 で、ほとんど変わりません。
   - 直し方の案：「同じ時刻（4〜5.5 秒）に、速い組は 2 周目を 4 yd/s 前後で走り、遅い組はまだ 2〜3 yd/s で切り返している」。この数字は Notebook の図 4 の節に表示しています（表には入れていません）。
4. **同じ節の中で、目的変数の違う数字が並んでいます。**
   - Result 1 の年ごとの ρ（+0.10・+0.49・+0.33、計 103 人）と R² の土台 −0.006 は、生の平均（30 プレー以上）から出しています。
   - 一方、+0.096・+0.036 と、頑健さの節の 2023 年 +0.07（31 人）は、縮めた目的変数（BLUP、106 人）から出しています。
   - 縮めた目的変数での年ごとの ρ は、2023 年 +0.07・2024 年 +0.52・2025 年 +0.37 です（図 2 の下の 3 行）。
   - 直し方の案：Result 1 の年ごとの数字を BLUP（106 人）にそろえるか、「生の平均・103 人」と書き添えます。

ほかに 2 つ書いておきます。

- 「shuffled targets give +0.00」は、7 つの主仮説それぞれの 200 回の平均です（−0.02〜+0.01）。まとめた 1 つの値ではありません。
- `analysis/fig_hoop.py` は、図 1 の棒の値（−0.006・+0.082・+0.022）を数字で直接書いています。Notebook ではその場で計算していて、値は同じです。

## まだ残っていること

- **Kaggle の上ではまだ走らせていません。**
  - 手元のライブラリは pandas 3.1.1・numpy 2.4.6・scipy 1.17.1・scikit-learn 1.9.1・statsmodels 0.15.0 です。Kaggle の画像は版が違うことがあり、MixedLM や GEE の最適化の桁がずれるおそれがあります。
  - 公開の前に Kaggle の CPU Notebook で 1 回走らせて、最後の表で 86/86 を確かめます。
  - データの場所は `/kaggle/input/nfl-big-data-bowl-2027`（入れ子と `/kaggle/input/competitions/...` も）を自動で探します。手元で走らせるときは `BDB_DATA` を使います。
- 上の 4 点を writeup に直すかどうかの判断。


## 図の点検と作り直し（2026-12-01・12-07 の節目「図の確定」）

- 図は Notebook の出力を唯一の正本にしました。`analysis/fig_*.py` の古い図（題に主張がなく、配色や番号が本文と食い違っていたもの）は `figs/` から外しました。
- 点検の項目（8 枚すべてに当てはめ、作り直したあとは全部を満たします）：
  1. 題が主張の 1 文になっていて、図の番号が付いている。
  2. 副題に、対象の人数・方法・区間の種類が書いてある。
  3. 軸は言葉と単位で書き、どちら向きが良いか（例：lower = quicker）を示している。コードの名前（v10_40 など）を使わない。
  4. 色の意味がそろっている（青＝追跡のドリル、橙＝ストップウォッチ、ドラフト年は 3 色で固定）。幅 10 インチ・150 dpi で文字の大きさをそろえる。
  5. 図の中の数字が本文と一致する（数字は Notebook の中で計算した値を差し込み、手で書かない）。
  6. 番号が本文に出てくる順になっている。
- 直す前に見つかった食い違い：
  - 図 1（旧）は本文が「縮めた get-off」と書いているのに生の平均（103 人）を描き、右の棒は「両方」が「hoop だけ」より低く見えて、本文の「上積み +0.036」と逆の印象でした。→ 縮めた値（106 人）と、土台 +0.015 → 土台＋hoop +0.051（上積み +0.036・90% [+0.007, +0.062]）の形に作り直しました。
  - 番号の順が本文の出てくる順（4・5・1・2・3・6・7・8）と違っていました。→ 1〜8 を出てくる順に付け直し（旧 4→2、旧 5→3、旧 2→4、旧 3→5）、本文の「問い」の節で図 1 を最初に指すようにしました。
  - 図 8 の EDGE の主の対は上積み +0.06 で、本文の +0.29 は副の対（v10 → 最高速）の値でした。→ 本文に「副の対」と明記しました。
  - 図 3（旧図 5）の副題の ICC 0.063（閉じた形）が本文の 0.060（MixedLM）と並ぶと紛らわしいので、図からは外しました。
- 作り直したあとの実行：cloud コンテナで 86 個中 86 個の数字が一致、2〜4 分。


## 9 枚目の図（翻訳の地図）を足した点検（2026-12-02・12-07 の節目）

- Notebook の節 8 の頭に、地図の数字 8 個を表に足しました（112 組・BH q < 0.10 が 10 本・そのうち年の水準のずれによる見かけ 1 本・その見かけの −0.31 → 年の中で −0.01・S / EDGE / OL の固定の組 +0.03 / +0.02 / −0.05・EDGE の 40 の立ち上がり → 試合の最高速 +0.47）。
  - 見かけの判定：年の中で順位を取った相関が、符号が変わるか、元の 1/3 未満に縮むもの。10 本のうち当たるのは WR の加速の合成値 → 試合の最大加速だけです（`analysis/trait_translation_out.txt` の wcls と同じ結論）。
  - 図の題の「9 本すべてが 40 ヤード走から」は、Notebook の中で assert で確かめてから描きます。
- 実行：cloud コンテナで **94 個中 94 個が一致**、77〜159 秒。図 1〜7 は前の版とバイト単位で同じでした（乱数の種が固定されていることの確認にもなります）。図 9 は題の番号だけが変わりました。
- 図 8 にも点検の 6 項目を当てました：題が主張の 1 文／副題に組数・方法（BH）・見かけの扱い／軸は言葉（行＝ドリル、列＝試合の同じ能力）／色は青＝正・赤＝負の 2 色で中央は灰色（青＝追跡のドリルの約束と向きがそろう）／数字は計算値を差し込み／番号は本文に出る順（結果 4 の最初の段落）。
- Kaggle の上での再実行（版の違いの確認）は、次に kernel を回すときに 94/94 を確かめます。
