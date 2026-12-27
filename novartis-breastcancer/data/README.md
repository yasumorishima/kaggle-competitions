# novartis-breastcancer/data（自分で作ったデータだけ。配布物は置かない）
- `cv/f_sched_s100.txt`・`cv/f_sched_s500.txt`：部品 F（`src/cv_sched.py`）の対の CV。DE（coxDE）・Fs（後期の窓だけ）・Fnf（欠けの印なし）・Fpct（数えの列を研究内の百分位）・F（3 つの束）。real＝実の記録日、sim＝検証の患者の問診票を 8 週ごとの日程（56±7 日）へ動かした場合。種 100／500。
- `cv/f_sched_ns_s100.txt`・`cv/f_sched_ns_s500.txt`：同じく Fns（欠けの印なし＋後期の窓）＝ coxF。
- `cv/auto/`：自動の検証（`src/autocv.py`）の表。`run-<id>.md`（人が読む表）・`run-<id>.tsv`（全数字）・`run-<id>.txt`（記録）・`ledger.tsv`（累積）・`optuna-<id>.json`・`best.json`（基準・履歴・雑音の幅）。数字だけで配布物は含まない。
- `autosub/`：自動の提出（`src/autosub.py`・`novartis-autosub.yml`）の記録。`submissions.tsv`（出した版・状態・公開の点・memo）・`runs.tsv`（回ごとの判断）。
