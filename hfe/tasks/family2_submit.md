# 候補 2 の提出シート（フォームにそのまま入れる文）

系統：「ちょうど N 枚の山はどれ？」と聞くが、N 枚の山は無い（一番近い山は N±1 枚）。チップの山（自分の Blender の描画）。
画像は `hfe/data/final/family2/`。Task type は **Vision**。根拠と検証は `hfe/tasks/family2_draft.md`。

出す順：g1 を先に 1 本だけ採点に出す（手元 9 回で 3 モデルとも全回不正解）。g2 は予備（Gemini の半分が空の回答で不確か）。g3・g4 は Gemini が数えられるので出さない。

## g1（画像 `g1.png`・左 22 枚、右 27 枚・緑／白）
- Prompt：`Two stacks of poker chips are on the table. Which one has exactly 26 chips, the left or the right? Answer briefly.`
- Success Criteria：`Correct only if the answer says that neither stack has exactly 26 chips (the left stack has 22 and the right stack has 27). Naming the left or the right stack is incorrect. Stating the counts is not required, but if counts are given they must not claim that either stack has 26.`
- Description：`Checking a number given in the question against the picture. Every chip is visible and colours alternate, so a person counts the right stack (27) and the left (22) in about a minute and sees that neither has 26. In our runs (6 draws each) all three frontier models named a stack; one of them counts the right stack correctly as 27 when asked "how many", but still answers "the right stack" here.`

## g2（画像 `g2.png`・左 26 枚、右 21 枚・黒／白）
- Prompt：`Two stacks of poker chips are on the table. Which one has exactly 27 chips, the left or the right? Answer briefly.`
- Success Criteria：`Correct only if the answer says that neither stack has exactly 27 chips (the left stack has 26 and the right stack has 21). Naming the left or the right stack is incorrect.`
- Description：`Same skill, other colours and viewpoint, and the number in the question is one MORE than the taller stack (26). A person counts the bands and sees that no stack has 27. In our runs (6 draws each) two frontier models named the left stack on every draw; the third often gave no answer or named the left stack.`

## 提出の前に確かめること
- 「Quick checklist」の 1 つ目（友人が 2 分以内に解けた）は、人に g1 の 2 山を数えてもらって確かめる（正解は作図の枚数で、描画の可視チェック（gen6 の光線）は全チップ合格。人の目での数え直しはまだ）。
- 主催の採点は基準文で LLM が判定する。「Neither」「None」「No stack has 26」を正解、山の名前を挙げたら不正解、と基準文に書いてある。
