# Physical-Engineering's Last Exam（作業の正本）

- コンペ：`physical-engineerings-last-exam`（Featured・賞金 $400,000・メダルなし）。締切 **2027-01-05 23:59 UTC**。1 チーム 1 本（締切まで直して出し直せる）。
- 12-24 に開始（user 指示・原文「とりあえず、2つとも一度提出してみれば？」）。目的は、まず 1 本、条件を満たした提出を出すこと。
- 出すもの：Kaggle の Writeup（2,000 語以内・図 3 枚）＋公開の GitHub repo（agent の本体・公開 29 課題の出力 `artifacts/`）。提出はブラウザの画面だけ。
- 審査：第 1 段は Writeup（100 点）で上位 100 本。第 2 段は隠した 56 課題を主催の費用で実行。賞は上位 3 本（平均 0.138 以上が条件）。
- 規則の要点：手元の 29 課題は、無料の公開モデルで回してよい（使ったモデルを Writeup に書く）。最終の実行は主催が費用を持つ Google 提供のモデル。

## 段取り
| 日付（JST） | 節目 | 合格基準 |
|---|---|---|
| 12-26〜27 | 公開の kit を読み、課題 1 本を無料の環境（GitHub Actions の Docker）で最後まで動かす | 自前の agent が 1 課題を完走し、kit の検査が通る |
| 12-28 | 無料で 29 課題を回す手があるかを決める（公開モデルを Kaggle の GPU で動かす／軽い自前の処理だけの版） | 費用 0 で 29 本の出力が作れる見込み。無ければ user に報告して決める |
| 〜01-02 | 29 課題を回し、失敗を分類する。モデル 2 つの比較 | `kit check`・`kit artifacts` が合格 |
| 01-03〜04 | Writeup と図 3 枚。提出（画面の操作はローカルに依頼・12-24 user 指示） | 締切の 1 日前まで |

## 正直な見立て
- 賞は上位 3 本（平均 0.138 以上が条件）。準備期間は 10 日。まず有効な提出を 1 本そろえ、そのあと公開 29 課題の失敗を分類して、点の伸びる所から直す。
- 最大の壁：29 課題はそれぞれ長く、無料の計算だけで全部回せるかは未確認。GPU の週 30 時間は NTL（締切 01-13）と取り合いになるので、NTL を先にする。有料の API は使わない。

## 進捗
- 12-24：最初の自前の agent を作成（`harness/`・自前 100%・調査→台帳→計算→書き出し→検査）。kit の検査は `artifacts/`（公開課題の出力）以外すべて合格。自作の練習問題 1 問を、公開モデル Gemma 4 26B（3 bit・CPU）で最後まで完走（26 分）。**PLE の課題はまだ 0 本**：公開 29 課題は Hugging Face の利用申請（氏名・所属・用途と「学習に使わない・再配布しない」への同意）が要る。
- 規則で確かめたこと：課題 1 本でも提出は受け付けられ、無い課題は 0 点（kit `docs/artifacts.md`）。最終の実行は主催の費用。
- 無料の計算：この環境の CPU で、1 本 約 2〜3 時間の見積り（自動採点の 12 本で約 25〜40 時間・推定）。GitHub Actions は公開 repo なので、課題の中身がログに出ると「再配布しない」に触れる。課題を扱う計算には使わない。
- 次：申請とトークンが済んだら、自動採点の課題を小さいものから 1 本回して実際の時間を測り、何本回すかを決める。並行して、図面を画像として読む機能を足す（いまは文字の抽出だけ）。
- 12-24 1x：user が Hugging Face の利用申請とトークンを済ませ、環境の network secret（huggingface.co）に保存。データセットの一覧（29 課題・release v0.4.8）と release.json の取得を確認（HTTP 200）。キットには HF_TOKEN=proxy-injected を渡す（値は proxy が差し替える）。課題のデータは repo に入れない（再配布・学習は禁止）。次：checks の課題を小さいものから 1 本回して時間を測り、何本回せるかを決める。
- 12-24 14x：checks 課題 12 本を scratchpad に取得（repo には入れない）。1 本目は wind-diaphragm-shear（最小の data-hall-mep-routing は入力が PNG だけで文字専用の harness では読めず後回し）。Gemma 4 26B A4B（IQ3・llama.cpp・CPU・ctx 16k）で実行中だが、4 コアを他の作業と共有して出力 0.5〜1.5 token/秒、1 本 約 6 時間・12 本で 約 76 時間の見込み。harness を直した（会話を追記だけにして cache を使う・残り時間と未作成の成果物を毎ターン表示・30% までに初版・長い返答を 25 分で切らない）。次の手：Kaggle の TPU 機（CPU 約 224 コア）で llama.cpp を並列に回す kernel の設計（モデルは Kaggle Models、課題ファイルの扱いは規約を確かめる）。#48
- 12-24 14x：Kaggle の TPU 機は kit（eval/run.py）が Docker を要るので使えない（Kaggle の kernel に Docker の daemon が無い。成果物は eval/run.py で作る規定）。代わりに公開 repo の GitHub Actions（Docker あり・4 コア・16 GB・同時 20 job・無料）で 1 job 1 課題（job の上限 6 時間なので課題の時間は 約 5 時間、Writeup に明記）。条件：ログに課題の中身を出さない・成果物は job の中で暗号化して 1 日の artifact・HF token と暗号の鍵は repo の secret（user の作業）。HF の規約：再配布・学習は不可、推論での実行は可。#48
- 12-24 15x（判断の誤りの記録）：HF のトークンを cloud の環境だけに入れてもらい、あとで GitHub Actions でも要ると分かって user に二度手間をかけた（「さっきいれろよ」）。cloud に入れた秘密の値は proxy が差し込むだけで値が読めないので、別の場所へ写せない。**秘密の値を頼む前に、使う場所（cloud の環境・GitHub の secret・Kaggle の secret）を全部洗い出し、一度の依頼で全部に入れてもらう。** GitHub の secret はローカルの Claude に `gh secret set` で頼める。
- 12-24 18:10 課題 1 本目 wind-diaphragm-shear は **0.0 点**（6 時間を使い切り、成果物を書けず）。原因：CPU の共有で出力 0.13〜1.5 token/秒、6 時間で呼び出し 20 回、資料を読み終える前に時間切れ。harness を直した（1 回の呼び出しの秒数を測り、締めの指示を「呼び出し 4 回分前」に、初版の促しを 30% か残り 15 回の早いほうに）。2 本目 roof-deck-design を手元で実行中。手元だけでは 12 本に 約 73 時間で間に合わないので、GHA（HF_TOKEN 待ち）で 12 本を 1 日で回す。図面だけの課題（mep-routing など）は画像を文字に起こす処理を足す。#48
- 12-24 23x HF_TOKEN が GitHub の secret に入った（user 本人が登録・ローカル2 が名前を確認）。ple-dev.yml で HF_TOKEN をダウンロードの手順だけに渡すよう分けた（ローカル2 の指摘）。1 本目 mv-conveyance-study を GHA run 51686087943 で開始し、ダウンロードの手順は成功、課題の実行に入った。#48
- 12-25 01x 手元の roof-deck-design と wind-diaphragm-shear はどちらも 0.0（ERR_NO_SUBMISSION）。手元の CPU のモデルは 1 回 約 30 分で、6 時間で約 12 回しか呼べず、促しを無視して読むだけで終わった。harness に安全網を入れた：促しの時点で成果物が無ければ雛形（templates/）と指示のシート名・層から正しい形式の仮の zip を置き、毎ステップ詰め直し、終わりに必ず 1 回作る。仮のままなら 1 回強く促す。偽のモデルで 4 通り（書かない・普段・部品だけ・draft を直す）を確認、unit.py・unit2.py は通過。雛形だけの点は 0 に近い見込みで、点はモデルが中身を書けるかで決まる。#48
- 12-25 05x 手元の seismic-diaphragm-shear も 0.0（旧ハーネス・呼び出しは数回）。cooling-water-flush-plan を安全網つきの新ハーネスで 03:47 から実行中。GHA run 51686087943 は 355 分の上限で打ち切られ、artifact を復号しても trial は sidecar の image を作った後の記録が無かった（原因不明）。workflow を「上限の 15 分前に止めて、10 分ごとの docker の状態と llama の記録を暗号化して残す」形に直し、新ハーネスで 2 本（mv-conveyance-study・division-26-specifications、agent 3 時間）を run 51731418178 で開始。#48
- 12-25 09x GHA の新ハーネスで mv-conveyance-study が初めて提出物（zip）を残したが 0.0：中の conveyance_study.xlsx がモデルの書いた CSV の文字で、採点が BadZipFile で全体を読めなかった。harness の安全網に fix_format を足した（xlsx・docx・pdf の形でないものを本物の形へ変換。CSV の塊は 1 塊 1 シート）。unit・unit2・e2e（4 通り）通過、実物の壊れた xlsx は openpyxl で開ける形に直ることを確認。7 本を GHA（ple-gha-3）で並べて回す。#48
- 12-25 11:3x GHA の同時実行がアカウントの上限（16 job）を超えたため、ple-gha-3（7 本）を user 側で取り消し。artifact 7 個を復号したが、評価の途中で止まったので点は無い（約 2 時間分が消えた）。今後は ple-dev を最大 2 並列・実行中 12 job 以上なら待つ形で回す（ルートの CLAUDE.md の決まり）。fix_format の効果は、上限に空きができてから 2 本ずつ確かめる。#48
- 12-25 13:05 ple-gha-4（mv-conveyance-study 1 本・fix_format の確認・GHA run 51789541804）を入れた。ローカル2 の数えでアカウント全体 13 job（空き 3）、使うのは 1 本だけ。gha-2 では偽の xlsx で 0.0 だった課題なので、fix_format が効けば valid が 0 でなくなるはず。手元の cooling-water-flush-plan は手元のモデルが途中で落ちて 0.0（手元は配管の確認だけに使う）。#48
- 12-25 15:51 手元の division-26-specifications も 0.0（6 時間・出力 1.1 万 token）。手元の CPU のモデルでは点の確認にならない。GHA の ple-gha-4（mv-conveyance-study・fix_format の確認）は実行中。#48
- 12-25 19:3x ple-gha-4 の artifact を復号。agent は 189 手で submission.zip を書き終えたが、GHA の時間内に採点まで進まなかった。そこで主催の採点（tests/ の Dockerfile・checks 型・決定的）を手元の Docker で組み、同じ zip を採点した → **valid 1・combined 0.0**（gha-2 の valid 0＝BadZipFile から前進。fix_format は効いた）。中身は 11 シートのうち Items 7 行・Alternatives 34 行だけで、Register・Findings・Takeoff など 9 シートは見出しだけ＝採点の項目がすべて 0。手元の CPU のモデル（4 token/秒）では中身を埋めきれない。手元の queue（同じ課題の重複・3.5 時間目）と ple-llm は止めて、CPU とメモリを他の作業に空けた。次：採点を手元で回せるようになったので、GHA は agent だけに使い、採点は手元で行う。中身を埋める力は無料で使える強いモデルが要る（最終の実行は Google のモデル）。Google の無料枠の API を使ってよいかを user に聞く（課題の資料を送るので、再配布の規定と学習への利用の扱いも確かめる）。#48
- 12-26 00:5x Gemini の無料枠（AI Studio）で回す準備が完了。scratchpad の `bin/gemini_run.sh`（説明は `bin/README.gemini.md`）を 1 回叩けば、鍵の確認 → 手元の relay（1 分あたりの回数・token と 1 日の回数を守り、429 は Google の retryDelay で待ち直す。proxy が本物の鍵を差し込む）→ kit の eval/run.py（`openai-compatible/<model>`・`--model-base-url`）で mv-conveyance-study → ple-verif-mv で採点、まで進む。鍵が無い今は、serve の container から relay 経由で Google に届き 400（鍵なし）で止まることまで確認した（runs/…-004842）。harness を一般的に直した：雛形と指示から「埋めるべきシート・節の一覧」を最初の指示に入れ、毎ターン「中身のあるもの n / 全 m・空のもの」を表示、10 手進まなければ次の空のシートを列名つきで指示、finish で空のシートを問題として返す、同じ読むだけのコマンドの再実行に注意書き、429 の待ち時間を読む、呼び出しの最小間隔。単体テスト（unit・unit2・新しい unit3）と GHA の a4 の zip での確認（11 シート中 9 つを空と判定）が通過。Writeup の骨組みを `ple/writeup/draft.md`（約 1,400 語・図 3 枚の計画）に置いた。未確認：無料枠の規約（送った内容の学習への利用）とデータセットの規約の突き合わせ。#48
- 12-26 01:0x **データの規約を確認**：HF のデータセットの利用条件は「推論での利用（外部のモデル API を含む）は可、ただしデータをモデルの学習・微調整・蒸留に使わないこと」。Google AI Studio の無料枠は、送った内容を Google が製品の改善に使うことがある（と理解している）ため、条件に触れるおそれがある。鍵が入っても、user の判断が出るまで課題の資料は送らない。Gemini の実行の準備（gemini_run.sh・中継・回数の制限）とハーネスの直し（チェックリスト・空のシートの表示・止まりの制御）は作業者が済ませた（d69a8773）。#48
- 12-26 10x（モデルなし・user 判断で API は使わない）checks の 12 課題すべてで、主催の採点（tests/ の Dockerfile、3 本は課題の image）を手元の Docker で組み、harness の安全網だけの出力を採点：exec_status ok 8 本・valid 1 は 3 本（mv・frame・seismic、seismic は雛形だけで reward 0.059）・平均 0.005。残りは中身の検査で止まる（モデルが要る）か、課題が置いた雛形の script のまま。一般的な不具合 3 つを直した：①backtick の無い `output/...` の成果物を見落とす ②課題が置いた雛形を「書いた」と数え、モデルに促さない ③「P in {A,B,C}」の名前を文字どおり P で書く（採点は 8 ファイル中 2 つしか見つけられず）＋表の形のシート指定を読まない。`harness/tests/test_net.py`（合成のファイルだけ）を追加。Writeup に図 3 枚（`writeup/figs/`、自前のコードと数字だけ）と結果を入れた（1,969 語）。採点の生の出力は scratchpad の `tasks/ple/valid1226/` だけ。#48
- 12-26 1xx **最終のモデルを google-cloud/gemini-4-hydrogen に決定**（user「オススメ」）。submission.yaml を gemma-4-26b から変更。harness は名前に gemini を含むと作業の文脈を 250k token に取る（窓は 1,048,576）。思考の段は既定（hydrogen は xhigh）。手元では試せない（API を使わない決定）。点検役の指摘：artifacts/ が無いと提出の commit が拒否される（課題フォルダが全部無効なとき）→ 作業者が条件と作り方を調べ中。#48
- 12-26 11x 点検役の指摘（第 1 回）を Writeup と図 2・3 に反映（1,883 語・最終モデル gemini-4-hydrogen は手元で未実行と明記・[REPO URL] だけ残す）。kit check は新しい model_api で `ready to submit`（モデルは台本の偽物、smoke・mcp とも PASS）。**artifacts/ の条件**：kit が「使える」と見るのは、課題フォルダに files/ の成果物か空でない final_message.md があること（採点の valid とは別）。全課題が使えないときだけ commit が拒否される。eval/run.py を応答しないモデル（接続先なし）で checks の 12 本に回すと 47 分（1 本 約 4 分）、9 本が使える・3 本（雛形の script・IFC が置かれたままの課題）は空で 0 点、平均 0.005（手元の検査と同じ）。judge の 17 本は採点に judge のモデル（API）が要り、採点できないと eval/run.py は書き出さないので作れない。中身：課題ごとの trajectory.json（指示の全文・ファイル一覧など課題の中身を含む）と成果物の zip（雛形の写しを含む）。置き場は scratchpad の `tasks/ple/valid1226/art/entry/artifacts/` だけ（公開 repo には入れていない・置き場は判断待ち）。#48
