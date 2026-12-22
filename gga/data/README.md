# gga/data（自前で作ったデータだけ。ゲーム・配布物・公開ノートブックの写しは入れない）
- `practice/own_cpu_1210.txt`：自前の agent（gga/own/）の練習場 13 本×1 分の CPU 試走（ダミーの LLM・速い層だけ・v4 の対）。`gga/own/report.py` の出力。
- `practice/own_pairs3_1212.txt`：3 対（種 own1210・own1211a・own1211b）の判定（`gga/own/pairs.py` の出力）。
- `practice/own_dead_1212.txt`：LLM の URL が死んでいるとき（own1-1 で serve が立たなかった場合の条件）の練習場 13 本×1 分と速い層だけの対（`gga/own/report.py` の出力）。
- `practice/own7_cpu_1222.txt`：own7（LLM が入力の列を書く直接の actor）の練習場 13 本×1 分（ダミーの LLM）と own6 との対、手の内訳、自作の遊び 4 本（`gga/own/simbench.py`・oracle）の own6 と own7。
- `practice/ownweb_dummy_1222.txt`：自作のゲーム 8 本を乱数の答えで回した表（何もしない版の点）。
