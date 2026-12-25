# data/cv/coxN3 — 12-24〜12-25 に測った部品（基準は coxN2・種 100〜102・5 分割・患者のブートストラップ 400 回）

- `Y_own4_vs_coxN2_s100.json`：部品 Y（治験の層だけ、治験に似た 742 人で学習した自前 4 本で順位づけ）。`+Q` の行が Y。coxN3 の根拠
- `Yctl_own4_vs_coxN2_s100.json`：Y の対照（同じ人数を無作為に選んで学習）
- `Y_tabsubset_s100only.json`・`Y_tabsubset_s100-101.json`：Y で TabPFN も 742 人で学習した版（使わない・P12 −0.0077、2 種とも負）
- `S_own4_s100.json`・`S_own4_s500.json`：群 S（周期の開始日の格子の値）、自前 4 本＋R との対
- `P_own4_s100.json`：群 P（病気の進み方の速さ）
- `Q_own4_s100.json`：群 Q（固定の重みの合成点）
- `X_own4_s100.json`・`X_vs_coxN2_s100.json`：群 X（THERAPY1 による効果の違い）
- `A_ipcw_horizons_s100.json`：IPCW の期間 6・12・18・24 か月の TabPFN の member（と Q の組み合わせ）
- `T1_s100.json`・`T1ctl_s100.json`・`T2_s100.json`・`T2ctl_s100.json`：テストの特徴を目的なしで使う 2 形と対照（`+Q` の行）
- `W_landmark_s100.json`：ランドマークの自前 Cox（180 日で学習を始め、730 日で打ち切り）
