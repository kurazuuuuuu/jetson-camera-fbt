# セットアップと運用

Jetsonでの手順。機種と版は [README](../README.md#検証環境) を参照。

## ビルド

    . /mnt/nas/toolchain/env.sh
    driver/build.sh          # Windows用DLLとzip (MinGW)、テスト用 .so
    cargo build --release

- `target-cpu=native` は使わない。rustc 1.101 (LLVM) が carmel でクラッシュする
- `third_party/nvinfer` は `libnvinfer-dev` の .deb を展開したもの (`apt-get download` + `dpkg-deb -x`)

## 姿勢推定のエンジン

| 指定 | モデル | 特徴 |
|---|---|---|
| `--pose dla` (**普段使う方**) | RTMPose m (body26)、NVDLA 1基 | 速い。奥行きは出ない (HMDがある間は使わないので困らない) |
| `--pose gpu` (指定しない時の既定) | RTMW3D-l、GPU | 遅いが、奥行きと手も出る |

GPU用のエンジンの作成 (約30分)。別機種では作り直す:

    trtexec --onnx=models/rtmw3d-l.onnx --fp16 --saveEngine=models/rtmw3d-l_fp16.engine

重いx版に戻すには `--pose gpu --pose-gpu /mnt/nas/bench/engines/rtmw3d-x_fp16.engine`。

速度の実測値は [hardware-notes.md](hardware-notes.md#処理速度)。

エンジンの既定の場所は `src/main.rs` の `Args` にある (`/mnt/nas` 以下)。DLA用は、同じ場所に頭部の重み `.head` も必要。

## 起動オプション

全部は `./run.sh --help`。よく使うもの:

| オプション | 意味 |
|---|---|
| `-i` | `/dev/videoN` (差し直して番号が変わっても自動で見つける)、`csi:N`、動画ファイル、`gst:<パイプライン>` |
| `--demo` | 動画を実時間でループ再生 |
| `--lan` | USB以外からの接続を許可 (カメラ映像が公開される) |
| `--slots 1..3` | 同時に処理する画像の数。1で重ねない |
| `--rate` | SteamVRへ送る毎秒の回数 (既定180) |
| `--record ファイル` | 関節の座標とHMDの位置だけを記録 ([development.md](development.md)) |
| `--frames N` | Nコマで止めて処理時間の内訳を出す |

## 設定ファイル

どれも設置場所ごとの値なので、gitには入れない。

| ファイル | 内容 |
|---|---|
| `fbt.conf` | 身長などの設定。Webの設定ページから変える |
| `camera.conf` | 前回求めたカメラの位置 (自動保存)。起動時に読み、HMDと合わなければ捨てて測り直す |
| `lens.conf` | レンズ校正の結果。あれば画角の設定より優先 |

レンズ校正 (`tools/calibrate.py`、cv2.fisheye) はWeb画面から起動し、映像に出る枠に模様を重ねて13枚撮る。

## PCとの接続

配布するzipには、ダウンロード時にUSBとLANの両方のアドレスが書き込まれる。ドライバは応答した方を使い、切れたらもう一方へ移る。JetsonのIPが変わったら入れ直す。
