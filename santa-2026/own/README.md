# santa-2026/own — 自前の解析と組み直しの道具（12-20〜）

判断のコードはすべて自前で書いたものです（第三者のコードの写しはありません。自前の割合 100%）。
配布物と解（命令列）は repo に置かず、scratchpad の `data/santa-2026/` で動かします。

| ファイル | 中身 |
|---|---|
| `gap_table.py` | 題ごとの下限（証明できるもの：目標の数＋最初の目標に届くまでの段数）と、数え上げの見込み（証明ではない）を、種類・桁ごとに表にする |
| `to_txt.py` | puzzles.csv と pool.csv を、C++ の道具が読む平文に直す |
| `rederive.cpp` | 1 つの値（目標、または共有の途中の値）を消すと死ぬ命令の塊（cone）を、残りの値から**網羅的に**作り直す。深さ 1〜3 は全形、深さ 4 は (q·q)·c・(q·c)·q・((q·c)·e)·f の 3 形（中間一致）。レジスタを割り当て直し、再生で検証してから採る |
| `pairs.cpp` | 2 つの目標を、新しい共有の値 1 つ（深さ 1〜2）で一緒に作り直す |
| `from_txt.py` | C++ の出力を、`tools/merge.py` が読む CSV（id,program）に直す |
| `exact_small.py` | 補助の命令の数で反復深化する厳密探索（作れる目標はすぐ作る）。小さい題の最適の証明と、下限の引き上げ |

使い方（例）：
```
python3 -I to_txt.py puzzles.csv pool.csv pool.txt
g++ -O2 -march=native -o rederive rederive.cpp
./rederive 4 60 5 < pool.txt > better.txt      # 深さ 4 まで・1 回 60 秒まで・cone 5 以上
./rederive 3 30 2 1 < pool.txt > better.txt    # 共有の途中の値も対象
```
出力は改善した題だけを `id 長さ op i j d ...` の 1 行で出します。
