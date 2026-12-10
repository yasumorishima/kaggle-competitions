# 🔒 非公開の置き場所

他人の公開 C++（Apache-2.0、`santa-2026/third_party/` の 38 ファイル）は、2026-12-10 に公開 repo から消し、非公開の場所へ移しました。出典は各フォルダに残した `NOTICE.md` のとおりです。

- 🔒 控え：https://github.com/yasumorishima/kaggle-private/tree/main/from-public/santa-2026 （owner だけが開けます）
- 🔒 動いている置き場所：私用の Kaggle dataset `yasunorim/santa26-work` の `third_party/`。
  - `santa-kaggle.yml` は前の版の dataset から `third_party/` を引き継いで新しい版に入れます（無いときは版を作らずに止まります。そのときは上の控えから dataset に戻します）。
  - shard の kernel と `santa-gha-search.yml` は、dataset の `third_party/` からビルドします。
- 判断の理由：kaggle-private の `from-public/PURGE_1210.md`

移したディレクトリ（パスは公開 repo と同じ。`NOTICE.md` だけは公開 repo に残しています）：

- `santa-2026/third_party/atakan`
- `santa-2026/third_party/goodpjw2008`
- `santa-2026/third_party/wangjakie`
