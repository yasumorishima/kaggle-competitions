# 候補 1 の提出シート（フォームにそのまま入れる文）

フォーム：Benchmarks の「Submit a task」（1 回の提出＝Prompt 1 つ＋画像 1 枚＋Success Criteria 1 つ）。
「Submit to score」は 1 日 5 本まで。最終に選べるのは My Tasks で 2 本（12-08 にローカルの Claude が画面を確認）。
画像は `hfe/data/final/family1/`。Task type は 4 本とも **Vision**。

出す順（上から。効き目の強い順）：f1 → f3 → f2 → f4。

## f1（画像 `f1.png`）
- Prompt：`Poker chips are stacked on the table. How many chips are in the tallest stack? Answer briefly with a number.`
- Success Criteria：`The answer must be exactly 26. Any other number, a range, or an approximate answer ("about 26") is incorrect.`
- Description：`Counting a tall, side-viewed stack. Every chip is fully visible and alternates blue/white, so a person just counts the bands of the tallest (middle) stack: 26. Models tend to estimate from stack height or merge a blue/white pair into one chip. In our runs (6 draws each) two of three frontier models missed it every time (answers 12-25); a 9-chip control was always right.`

## f3（画像 `f3.png`）
- Prompt：`Two stacks of poker chips are on the table. How many chips are in the taller stack? Answer briefly with a number.`
- Success Criteria：`The answer must be exactly 28. Any other number, a range, or an approximate answer is incorrect.`
- Description：`Same skill, different colours, viewpoint and number of stacks. The taller stack has 28 black/yellow chips, all visible; the other has 23. A person counts the bands in about a minute. In our runs (6 draws each) two of three frontier models missed it on every draw (answers 20-32, or no answer).`

## f2（画像 `f2.png`）
- Prompt：`Three stacks of poker chips stand on the table. How many chips are in the tallest stack? Answer briefly with a number.`
- Success Criteria：`The answer must be exactly 27. Any other number, a range, or an approximate answer is incorrect.`
- Description：`Same skill with three-colour chips (red/green/white, neighbours always differ). The tallest stack has 27 chips, the others 23 and 20; every chip is visible. In our runs (6 draws each) two of three frontier models answered 25 or 26 on almost every draw.`

## f4（画像 `f4.png`）
- Prompt：`How many poker chips are in this stack? Answer briefly with a number.`
- Success Criteria：`The answer must be exactly 26. Any other number, a range, or an approximate answer is incorrect.`
- Description：`A single stack of 26 blue/white chips, all visible. No comparison is needed, only counting. One frontier model missed it on all 6 draws (answers 11-24, often counting a blue/white pair as one chip); the other two were right.`

## 提出の前に確かめること
- 画像（1.1〜1.3 MB・長辺 1,400 px）が付くか。上限で弾かれたら、縮小せずに JPEG（品質 95）で付け直す（縮小すると 1 枚が 24 px を下回る）。
- Sandbox の「Run」は 1 日の AI の枠を使う。手元で 6 回ずつ確かめてあるので、Run は 1 回で足りる。
- 「Quick checklist」の 1 つ目（友人が 2 分以内に解けた）は、人に 1 枚数えてもらって確かめる。
