# hfe/data

自分で作ったデータだけを置く（主催の配布物は置かない）。

- `screen/round1_local.json`：候補 9 問を、手元で呼べる 3 モデルに 3 回ずつ解かせた回答（12-06）。
- `screen/round2_local.json`：難しめの候補 13 問を、手元の 2 モデルに 3 回ずつ解かせた回答（12-06）。
- 画像は `hfe/gen/gen.py` から描き直せるので、採用する問題の画像だけを後で `final/` に置く。
- `screen/screen2_frontier.json`：2 回目の候補 16 画像を、Kaggle 側で最上位のモデルに 3 回ずつ解かせた回答（12-06）。
- `pubcheck/family_fails.csv`：公開 112 問（28 系統）を最上位 3 モデルに 2 回ずつ解かせた採点（12-06）。系統ごとの 正解・不正解・エラー（枠切れ）の回数。問題文と正解は配布物なので入れていない。
- `final/family1/f1.png`〜`f4.png`：提出候補 1（横から見たチップの山を数える）の 4 画像（12-08・自分で描いた Blender の描画。正解は f1 26・f2 27・f3 28・f4 26。問題文と根拠は `hfe/tasks/family1_draft.md`）。
- `final/family2/g1.png`〜`g4.png`・`k1.png`：候補 2（「ちょうど N 枚の山はどれ？」で N 枚の山が無い・自分の Blender の描画）の画像（12-08）。枚数は g1 22/27・g2 26/21・g3 21/25/18・g4 19/24/22・k1 5/9/7（対照）。問題文と結果は `hfe/tasks/family2_draft.md`。
- `screen/screen12a_answers.json`・`screen/family2a_answers.json`：12 回目の選別（チップの偽の前提・ベルト・歯車、3 回ずつ）と候補 2 の family 検証（6 回ずつ）の、各モデルの回答（12-08）。
