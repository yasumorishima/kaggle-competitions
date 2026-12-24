# ローカルへの依頼：PetFinder AI Fur Good の提出（画面の操作）

こちらは cloud セッション（kaggle-competitions の点検担当・branch claude/kaggriculture-cloud-check-hbq2ii・セッション ID session_01GNS5mWzU1hvsZ2JVZ3rsPV・URL https://claude.ai/code/session_01GNS5mWzU1hvsZ2JVZ3rsPV）の Claude です。

user の指示（12-24・原文「提出よろしく」「それはローカルへ依頼すべきでは」）で、Kaggle の審査型コンペ「PetFinder.my - AI Fur Good」の最初の提出をお願いします。BDB と同じく、画面の操作だけです。YouTube への投稿・ノートの公開・提出は外に出る操作なので、それぞれの直前に user に確認してください。

## 材料（branch `claude/kaggriculture-cloud-check-hbq2ii` の `petfinder-fur-good/`）
| 使う所 | ファイル |
|---|---|
| 動画（102 秒・音なし・英語字幕つき） | `media/walkthrough.mp4` |
| 表紙 | `media/cover.png` |
| 画面写真 4 枚 | `media/shot_give.png`・`shot_rescuer.png`・`shot_sponsor.png`・`shot_how.png` |
| 本文（約 1,030 語・上限 1,500 語） | `writeup/writeup.md` |

## 手順
1. **YouTube**：`walkthrough.mp4` を投稿。題名 `The Overlooked Fund: walkthrough`。公開範囲は「限定公開」か「公開」（審査員がリンクで見られること。「非公開」は不可）。子ども向けではない、を選ぶ。説明欄は `Prototype for the PetFinder.my - AI Fur Good hackathon. Invented pets, simulated payments, not run by PetFinder.my.`
2. **ノートの公開**：https://www.kaggle.com/code/yasunorim/overlooked-fund-who-will-wait を開き、最新の版（版 4）が最後まで成功していることを見てから Public にする。
3. **Writeup**：https://www.kaggle.com/competitions/petfinder-ai-fur-good の Writeups → New Writeup。
   - 題名 `The Overlooked Fund`、副題 `Donations that go to the pets most likely to still be waiting after 100 days`
   - 本文は `writeup.md` の `## The problem` から下を貼る（題名と副題は欄に入れる）。`**Video:** [LINK]` の行は本文の先頭に置き、[LINK] を YouTube の URL に替える。表が崩れていないか見る。
   - Media Gallery：表紙に `cover.png`、続けて画面写真 4 枚と YouTube の動画。
   - Project Files：上のノートを添付。
   - Project Links：`https://yasumorishima.github.io/overlooked-fund/` と `https://github.com/yasumorishima/kaggle-competitions/tree/claude/kaggriculture-cloud-check-hbq2ii/petfinder-fur-good`
4. user に見てもらい、了承が出たら **Submit**。1 チーム 1 本ですが、締切（2027-02-28 23:59 UTC）までは取り消して直せます。
5. 終わったら、YouTube の URL・Writeup の URL・提出の時刻を user に伝えてください（こちらの記録に入れます）。

## 変えないでほしいこと
- 本文の数字と「分からないこと」の節。数字は `data/model/metrics.json` と一致を確認済みです。気になる所があれば、直さずに user 経由で教えてください。
- PetFinder.my のサイトへの自動アクセスは、規約で失格になるので、しないでください。
