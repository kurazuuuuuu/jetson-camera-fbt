# fbt

カメラ1台のフルボディトラッキング。Jetson Xavier NXで推定し、WindowsのSteamVRドライバ (`driver/`) へUDPで送る。文書の一覧は `README.md`。

## 確認のしかた

- 全部: `scripts/check.sh`。Jetsonでもそれ以外でも動き、CIとpre-pushも同じものを使う
- テスト1つだけ: `cargo test --release legs::tests::reaching_arm`。Jetson以外では `devbox run -- cargo test --release --no-default-features …`
- 推論 (`shim/trt.cpp`)、JPEG専用回路 (`src/hwjpeg.rs`)、Jetsonのカメラ入力は、Jetsonでしかビルドも確認もできない。そこを変えて実機で試していない時は、報告に書く
- 3D化の変更は、記録の再生で前後の出力を比べる (`docs/development.md`)

## 決めごと

- 対象はarm64だけ (Jetson、Apple Silicon、arm64のCI)。NEONを直接使っているので、x86用の分岐や代替実装は足さない。Windows用ドライバだけは例外でx86_64
- 速度の数値は `docs/hardware-notes.md` にだけ、測定日と条件を付けて書く。実測していない値は書かない。Jetson以外での処理時間は根拠にしない
- 動いている `fbt` を止める時はSIGINTかSIGTERMを1回送って待つ。推論の途中で落とすとNVDLAが固まることがある
- 個人の体の実測値 (身長、骨の長さや比率) は、コード、テスト、文書、コミットに書かない。リポジトリは公開で、履歴に残ると消せない。測った値は `body.conf` に置く
- 挙動や設計判断を変えたら、対応する `docs/` も同じ変更で直す。READMEは入口だけにする
- mainへはPRで入れる。直接のコミットとpushはgit hookでも止まる
- `recordings/`、`models/`、`*.conf` はgitに入っておらず、消すと戻せない (録り直し、30分の変換、校正のやり直しになる)。掃除のつもりで消さない
- ドキュメントとコミットメッセージは日本語 (`feat: …` の形)、コード中のコメントは英語

## 間違えやすい所

- `target-cpu=native` を使わない。JetsonのCPU (carmel) でrustcがクラッシュする
- `/mnt/nas` はJetsonにだけある。既定のエンジンの場所やMinGWもそこを指す
