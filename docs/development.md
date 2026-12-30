# 開発

## 対象のCPU

Jetson側のプログラム、開発環境、CI、コンテナはarm64だけを対象にする。`src/image.rs` と `shim/head.cpp` がNEONと半精度命令を直接使っていて、本番のJetsonも手元のApple Siliconもarm64なので、x86には対応しない。例外はWindowsで動くSteamVRドライバ (`driver/`) で、x86_64用に作る。

## 環境

    direnv allow

`.envrc` が環境に応じて次を行う:

- git hookを有効にする (`core.hooksPath` を `.githooks` に)
- **Jetson以外**: `devbox.json` のツールを使えるようにする (Rust、GStreamer、libjpeg-turbo、Python、shellcheck、git)。版は `devbox.lock` で固定される
- **Jetson**: JetPackが入れたCUDAとTensorRTを使う。`/mnt/nas/toolchain/env.sh` があれば読む。devboxは呼び出さない

direnvを使わない時は `devbox shell` で入り、`git config core.hooksPath .githooks` を一度実行する。

devboxに `git` を入れてあるのは、Nixの環境の中ではmacOS標準の `git` が動かないため。消さない。

## テスト

    scripts/check.sh

整形、shellcheck、`cargo test`、ドライバとの通信をまとめて確かめる。CI (`.github/workflows/check.yml`、arm64のランナー) とpre-pushも同じものを使う。

TensorRTとJPEG専用回路はfeature `jetson` (既定で有効) に分けてある。Jetson以外では無効にする。`shim/trt.cpp` と `shim/nvjpg.cpp` の代わりに `shim/no_jetson.cpp` が入り、推論エンジンを読む所でエラーになる。それ以外は同じコードが動く:

    devbox run -- cargo test --release --no-default-features

**CIでは確かめられないもの**: `shim/trt.cpp`、JPEG専用回路 (`src/hwjpeg.rs`、`shim/nvjpg.cpp`、`shim/crop.cu`)、V4L2/CSIカメラ、`nvvidconv` を使う動画の再生、処理時間。変えたらJetsonで確かめる。

### 記録の再生

`--record` は、関節、HMD、コントローラー、トラッカーの位置と、起動時の設定 (身長、体の比率、レンズを含む) を、1回の起動につき1つのフォルダに記録する。体の値が入るので公開しない。映像は入らない。`--pictures` も付けた時だけ、人が写った画像を `/dev/shm/fbt` に残すので、使い終わったら消す。画像はカメラが送った向きのままで、記録の座標は縦に起こした映像のもの (`turn`)。カメラもGPUも使わずに再生でき、3D化の変更を同じ動きで比べられる:

    ./run.sh replay recordings/日時_メモ --out 出力先    # trackers.csv と joints.csv を書く
    ./run.sh replay recordings/日時_メモ --check         # 記録した時と完全に同じ結果か確かめる

`--body` で体の比率だけを変えられる。

### ドライバとの通信

SteamVRなしで、模擬vrserverと本物のドライバのコードをつなぐ。Jetson以外では `scripts/check.sh` に含まれる。Jetsonでは動作中の `fbt` とポートが重なるので、`unshare -rn` の中で、次の2つを同時に動かす:

    cargo test --release talks_to_the_driver -- --ignored --nocapture
    ./mock_host driver_fbt.so track.txt 秒数 位相

`track.txt` は1行6列 (HMDのxyz、腰のxyz)、毎秒30行。`driver_fbt.so` は `driver/build.sh` が `target/` に作る。手で作るなら (macOSでも可):

    c++ -std=c++14 -O2 '-DFBT_VERSION="1.1.0"' -shared -fPIC driver/driver.cpp -o target/driver_fbt.so
    c++ -std=c++14 -O2 driver/test/mock_host.cpp -o target/mock_host    # 古いLinuxでは -ldl -pthread も

### 処理時間

`--frames N` はNコマで止めて内訳を出す。Jetson以外の数値は参考にならない。

## ドライバを変える時

1. `driver/VERSION` を上げる。上げないと `driver/build.sh` とpre-commitが止まる
2. 通信形式を変えたら `src/steamvr.rs` と `driver/driver.cpp` を揃える。古いドライバも読めるようにする (`reads_old_and_new_drivers`)
3. `driver/build.sh` でzipを作り直す

版はzipとフォルダの名前、install.bat、SteamVRのログ、Web画面に出る。版のない古いものは 1.0.0 と表示する。

## git hook (`.githooks/`)

| hook | 内容 |
|---|---|
| `pre-commit` | mainへの直接コミット、設置場所ごとの設定・モデル・5 MB超のファイル、`driver/VERSION` の上げ忘れ、`cargo fmt`、`shellcheck` (あれば) |
| `pre-push` | mainへの直接push、`scripts/check.sh` |

どうしても必要な時は `--no-verify` で飛ばせる。

## Claude Code

[公式のベストプラクティス](https://code.claude.com/docs/en/best-practices) に沿って分けてある。

| 場所 | 書くこと |
|---|---|
| `CLAUDE.md` | 毎回必要で、コードからは分からないことだけ。短く保つ |
| `.claude/rules/` | 一部のファイルにだけ関係すること。`paths:` に合うファイルを読んだ時だけ読み込まれる |
| `.claude/settings.json` の hook | 例外なく毎回行うこと |
| `.claude/settings.json` の deny | 取り返しがつかない操作 (git管理外のデータや未コミットの変更を消す)。必要な時は人が実行する |
| `docs/` | 詳しい理由や手順。上の3つからはリンクだけする |

- `hooks/format.py` 編集した `.rs` に `rustfmt` をかける。構文エラーはClaudeに返す
- `hooks/session-start.sh` git hookが無効な時と、Jetson以外で動いている時にClaudeへ知らせる
- 個人の設定は `.claude/settings.local.json` と `CLAUDE.local.md` に書く (gitに入れない)
