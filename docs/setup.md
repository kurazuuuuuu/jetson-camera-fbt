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
| `--pose body` (**既定、普段使う方**) | RTMPose m (body26)、GPU | カメラの全部の画像を使える。奥行きは出ない (HMDがある間は使わないので困らない) |
| `--pose depth` | RTMW3D-l、GPU | 遅いが、奥行きが出る |
| `--pose dla` | `body` と同じモデル、NVDLA 1基とCPU | `body` より遅い。比較用 |

エンジンは作った機種でしか使えないので、別機種では作り直す。

`body` と `dla` 用 (約20分、先に `fbt` を止める)。元のモデルの入手先は `tools/engine/build.sh` の先頭にある。NVDLA用は、動かない演算を置き換え、頭部を切り離して `.head` に書き出す。全部できてから古いファイルと置き換わる:

    tools/engine/build.sh end2end.onnx models/m26_256

`depth` 用 (約30分):

    trtexec --onnx=models/rtmw3d-l.onnx --fp16 --saveEngine=models/rtmw3d-l_fp16.engine

Pythonの `onnx`、`onnxruntime`、`numpy` が必要。Jetsonに入れたくない時は、別のマシンで `ONNX_ONLY=1` を付けて2つの `.onnx` と `.head` だけを作り、最後の `trtexec` だけをJetsonで実行する。

重いx版を使うには `--pose depth --engine /mnt/nas/bench/engines/rtmw3d-x_fp16.engine`。違う種類のエンジンを渡すと、理由を出して止まる。

速度の実測値は [hardware-notes.md](hardware-notes.md#処理速度)。

エンジンの既定の場所は `src/pose.rs` の `Network` にある (`/mnt/nas` 以下)。DLA用は、同じ場所に頭部の重み `.head` も必要。人の検出のエンジンは別で、`--det` で指定する (既定は `/mnt/nas/bench/engines/rtmdet_raw_fp16.engine`)。

## 起動オプション

全部は `./run.sh --help`。よく使うもの:

| オプション | 意味 |
|---|---|
| `-i` | `/dev/videoN` (差し直して番号が変わっても自動で見つける)、`csi:N`、動画ファイル、`gst:<パイプライン>` |
| `--demo` | 動画を実時間でループ再生 |
| `--lan` | USB以外からの接続を許可 (カメラ映像が公開される) |
| `--jpeg circuit\|cpu` | カメラのJPEGの展開。既定は専用回路で、失敗したらCPUが代わる ([hardware-notes.md](hardware-notes.md#usbカメラのmjpegの展開)) |
| `--rate` | SteamVRへ送る毎秒の回数 (既定180) |
| `--record [メモ]` | 再生に必要な座標と設定を、`recordings/日時_メモ/` に記録。映像は入らない ([development.md](development.md#記録の再生)) |
| `--frames N` | Nコマで止めて処理時間の内訳を出す |
| `--alone` | 見張り役なしで動かす |

## サービス

普段はsystemdのサービスとして動かす。起動オプションは `deploy/fbt.service` に書く。入れる時と変えた時:

    sudo install -m 644 deploy/fbt.service /etc/systemd/system/ && sudo systemctl daemon-reload

    sudo systemctl start|stop|restart fbt
    journalctl -u fbt -f

電源を入れた時に自動で始めるのは、`sudo systemctl enable fbt` をした時だけ。

## 自動再起動と止め方

カメラを使う時は、見張り役のプロセスが本体を子プロセスとして起動する。NVDLAの中で止まった推論は、プログラムの中からは終わらせられないため。

- 本体が落ちるか15秒反応しないと、間を空けて起動し直す。1枚も処理できない起動が4回続いたらあきらめる
- 設定ページで「カメラの向き」を変えた時は、すぐに起動し直す
- 起動し直した時は、`--record` の記録も新しいフォルダになり、前の記録は残る
- 止める時はCtrl-CかSIGTERMを1回送って待つ。推論を終えてから止まる。もう一度Ctrl-Cを押すと強制終了するが、NVDLAが固まることがある
- `--frames` と動画ファイルの時、`--alone` を付けた時は、見張り役なしで動く

## 設定ファイル

どれも設置場所ごとの値なので、gitには入れない。

| ファイル | 内容 |
|---|---|
| `fbt.conf` | 身長などの設定。Webの設定ページから変える |
| `body.conf` | 体の比率。なければ平均値を使う。`名前=身長に対する割合` を1行ずつ書く。名前は `src/shape.rs` にあり、間違いがあると起動しない |
| `camera.conf` | 前回求めたカメラの位置 (自動保存)。起動時に読み、HMDやカメラの向き (`turn`) と合わなければ捨てて測り直す |
| `lens.conf` | レンズ校正の結果。あれば画角の設定より優先 |

レンズ校正 (`tools/calibrate.py`、cv2.fisheye) はWeb画面から起動し、映像に出る枠に模様を重ねて13枚撮る。

## PCとの接続

配布するzipには、ダウンロード時にUSBとLANの両方のアドレスが書き込まれる。ドライバは応答した方を使い、切れたらもう一方へ移る。JetsonのIPが変わったら入れ直す。
