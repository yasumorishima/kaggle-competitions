# novartis-breastcancer/data（自分で作ったデータだけ。配布物は置かない）
- `cv/f_sched_s100.txt`・`cv/f_sched_s500.txt`：部品 F（`src/cv_sched.py`）の対の CV。DE（coxDE）・Fs（後期の窓だけ）・Fnf（欠けの印なし）・Fpct（数えの列を研究内の百分位）・F（3 つの束）。real＝実の記録日、sim＝検証の患者の問診票を 8 週ごとの日程（56±7 日）へ動かした場合。種 100／500。
- `cv/f_sched_ns_s100.txt`・`cv/f_sched_ns_s500.txt`：同じく Fns（欠けの印なし＋後期の窓）＝ coxF。
