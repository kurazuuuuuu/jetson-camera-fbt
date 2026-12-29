# fbt

カメラ1台のフルボディトラッキング。Jetson Xavier NX で姿勢推定を動かし、USBケーブルかLAN経由で SteamVR に出力する。

## 使い方

Jetson側 (初回は [docs/setup.md](docs/setup.md) の手順でビルドする):

    sudo systemctl start fbt       # 普段の起動 (サービス。初回は docs/setup.md)
    ./run.sh --lan --record        # 同じことを手で行う
    ./run.sh                       # USB接続のみ、記録なし
    ./run.sh -i 動画.mp4 --demo    # 録画をループ再生

カメラを使う時は、止まったり落ちたりすると自動で起動し直す。終わる時は `sudo systemctl stop fbt`、手で起動した時はCtrl-Cを1回押して待つ。

`--lan` はUSB以外からのWeb/ドライバ接続も許可する。**同じネットワークにカメラ映像が公開される**。

PC側:

1. micro-USBで接続し、http://192.168.55.1:8080 を開く (`--lan` なら `http://<JetsonのLANアドレス>:8080` でもよい)
2. ドライバをダウンロードして `install.bat` を実行
3. SteamVRを起動し、HMDを被って歩く

手で入れるのは身長だけ。カメラの高さと傾きは自動で決まる。

## 検証環境

開発と実測に使っている構成。処理速度は [docs/hardware-notes.md](docs/hardware-notes.md#処理速度) に測定条件と一緒に記録する。

| | |
|---|---|
| 本体 | NVIDIA Jetson Xavier NX (8GB) |
| 電力モード | 20W・6コア (`nvpmodel` のモード8)。初期設定は10W (モード5) なので変更が必要 |
| CPU | NVIDIA Carmel (ARMv8.2) 6コア、このモードでは最大1.4 GHz |
| GPU | Volta 384コア (Tensorコア48基)、最大1.1 GHz |
| 推論専用回路 | NVDLA 2基、最大1.1 GHz (比較用の `--pose dla` だけが1基使う) |
| メモリ | 8GB 128-bit LPDDR4x (CPUとGPUで共有) |
| ソフトウェア | JetPack 5.1.8 (Jetson Linux 35.7、Ubuntu 20.04)、TensorRT 8.5.2。どちらもこの機種の最終版 |
| カメラ | USBカメラ1台、MJPEG 1280x720 |
| HMD | Quest Pro + Virtual Desktop |

電力モードの確認と変更 (Jetson側。変更時に再起動を求められることがある):

    sudo nvpmodel -q      # 今のモード
    sudo nvpmodel -m 8    # 20W・6コア

NVIDIAの公式資料:

- [Jetson Xavierシリーズの仕様表](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-xavier-series/)
- [Xavier NX モジュールのデータシート](https://developer.nvidia.com/embedded/downloads#?search=Data%20Sheet&tx=$product,jetson_xavier_nx) (ダウンロードセンターの検索結果)
- [電力モードごとのコア数とクロック](https://docs.nvidia.com/jetson/archives/r35.7.0/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonXavierNxSeriesAndJetsonAgxXavierSeries.html) (Jetson Linux 35.7 開発者ガイド)
- [JetPack 5.1.8](https://developer.nvidia.com/embedded/jetpack-sdk-518)

TensorRTのエンジンは機種ごとに作り直す必要がある ([docs/setup.md](docs/setup.md))。

## 開発環境

[devbox](https://www.jetify.com/devbox) と [direnv](https://direnv.net) を入れて、cloneした場所で一度だけ:

    direnv allow

必要なツールとgit hookがそろう。`scripts/check.sh` でテストまで動く。対象はarm64だけで (Apple Silicon、arm64のLinux)、推論はJetsonでだけ動く。詳しくは [docs/development.md](docs/development.md)。

## ドキュメント

| 文書 | 内容 |
|---|---|
| [docs/setup.md](docs/setup.md) | ビルド、エンジンの作成、起動オプション、設定ファイル、PCとの接続 |
| [docs/architecture.md](docs/architecture.md) | 処理の流れと各ファイルの役割 |
| [docs/tracking.md](docs/tracking.md) | 3D化とキャリブレーションの設計判断、既知の弱点 |
| [docs/development.md](docs/development.md) | 開発環境、検証方法、ドライバの変更手順、git / Claude Code の設定 |
| [docs/hardware-notes.md](docs/hardware-notes.md) | Jetson固有の実測と、試してやめた方法 |
