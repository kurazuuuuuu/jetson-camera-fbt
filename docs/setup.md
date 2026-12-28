# セットアップと運用

Jetsonでの手順。機種と版は [README](../README.md#検証環境) を参照。

## ビルド

    . /mnt/nas/toolchain/env.sh
    driver/build.sh          # Windows用DLLとzip (MinGW)、テスト用 .so
    cargo build --release

- `nvcc` (CUDA) と、JetPackのMultimedia API (`/usr/src/jetson_multimedia_api`) も使う
- `target-cpu=native` は使わない。rustc 1.101 (LLVM) が carmel でクラッシュする
- `third_party/nvinfer` は `libnvinfer-dev` の .deb を展開したもの (`apt-get download` + `dpkg-deb -x`)

## 姿勢推定のエンジン

| 指定 | モデル | 特徴 |
|---|---|---|
| `--pose dla` (**普段使う方**) | RTMPose m (body26)、NVDLA 1基 | 速い。奥行きは出ない (HMDがある間は使わないので困らない) |
| `--pose gpu` (指定しない時の既定) | RTMW3D-l、GPU | 遅いが、奥行きと手も出る |

エンジンは作った機種でしか使えないので、別機種では作り直す。

GPU用 (約30分):

    trtexec --onnx=models/rtmw3d-l.onnx --fp16 --saveEngine=models/rtmw3d-l_fp16.engine

NVDLA用 (数分)。元のモデルの入手先は `tools/engine/build.sh` の先頭にある。NVDLAで動かない演算を置き換え、頭部を切り離して `.head` に書き出す:

    tools/engine/build.sh end2end.onnx models/m26_256_dla_fp16

Pythonの `onnx`、`onnxruntime`、`numpy` が必要。Jetsonに入れたくない時は、別のマシンで `ONNX_ONLY=1` を付けて `.onnx` と `.head` だけを作り、最後の `trtexec` だけをJetsonで実行する。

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
| `--jpeg circuit\|cpu` | カメラのJPEGの展開。既定は専用回路で、失敗したらCPUが代わる ([hardware-notes.md](hardware-notes.md#usbカメラのmjpegの展開)) |
| `--slots 1..3` | 同時に処理する画像の数。1で重ねない |
| `--rate` | SteamVRへ送る毎秒の回数 (既定180) |
| `--record ファイル` | 関節の座標とHMDの位置だけを記録 ([development.md](development.md)) |
| `--frames N` | Nコマで止めて処理時間の内訳を出す |
| `--alone` | 見張り役なしで動かす |

## 自動再起動と止め方

カメラを使う時は、見張り役のプロセスが本体を子プロセスとして起動する。NVDLAの中で止まった推論は、プログラムの中からは終わらせられないため。

- 本体が落ちるか15秒反応しないと、間を空けて起動し直す。1枚も処理できない起動が4回続いたらあきらめる
- 起動し直した時は、`--record` などの出力を `名前-2.txt` のような別名で書き、前の記録を残す
- 止める時はCtrl-CかSIGTERMを1回送って待つ。推論を終えてから止まる。もう一度Ctrl-Cを押すと強制終了するが、NVDLAが固まることがある
- `--frames` と動画ファイルの時、`--alone` を付けた時は、見張り役なしで動く

## 設定ファイル

どれも設置場所ごとの値なので、gitには入れない。

| ファイル | 内容 |
|---|---|
| `fbt.conf` | 身長などの設定。Webの設定ページから変える |
| `body.conf` | 体の比率。なければ平均値を使う。`名前=身長に対する割合` を1行ずつ書く。名前は `src/shape.rs` にあり、間違いがあると起動しない |
| `camera.conf` | 前回求めたカメラの位置 (自動保存)。起動時に読み、HMDと合わなければ捨てて測り直す |
| `lens.conf` | レンズ校正の結果。あれば画角の設定より優先 |

レンズ校正 (`tools/calibrate.py`、cv2.fisheye) はWeb画面から起動し、映像に出る枠に模様を重ねて13枚撮る。

## PCとの接続

配布するzipには、ダウンロード時にUSBとLANの両方のアドレスが書き込まれる。ドライバは応答した方を使い、切れたらもう一方へ移る。JetsonのIPが変わったら入れ直す。
