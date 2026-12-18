# 🔒 非公開の置き場所

他人の公開ノートブック・セル・dataset の写しと、それを少し変えたものは、2026-12-10 に公開 repo から消し、非公開の repo へ移しました（公開 commit c24ff28）。

- 🔒 置き場所：https://github.com/yasumorishima/kaggle-private/tree/main/from-public/gga （owner だけが開けます）
- 判断の理由：kaggle-private の `from-public/PURGE_1210.md`

移したディレクトリ（パスは公開 repo と同じ）：

- `gga/kernels/gpu`
- `gga/kernels/gpu12`
- `gga/kernels/gpu13`
- `gga/kernels/gpu14`
- `gga/kernels/gpu15`
- `gga/kernels/gpu16`

## 🔒 練習場のゲームの出典と license（2026-12-10）
- 一覧（ゲーム名・URL・license・採否）は非公開の repo にだけ置きます：https://github.com/yasumorishima/kaggle-private/blob/main/gga/practice_games_sources.md
- Kaggle の私用 dataset `gga-practice-games`（private）には、明示の open-source license がある 4 本だけを入れます（`datasets/practicegames/prepare.sh` が GHA 上で取る。ゲームのファイルはこの公開 repo に入れません）。
