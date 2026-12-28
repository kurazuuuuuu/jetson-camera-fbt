# Jetson固有のメモ

機種と版は [README](../README.md#検証環境)。資料と実測は `/mnt/nas/bench/nvidia`。

## 処理速度

測り直したら行を足し、測定日、コミット、電力モード、`--slots` を書く。`--frames N` で内訳が出る。

| 姿勢推定 | 結果 | 測定日・条件 |
|---|---|---|
| `--pose dla` (RTMPose m) | 1枚約11 ms | 記録なし (2026-12-28より前) |
| `--pose gpu` (RTMW3D-l) | 約44fps | 記録なし (2026-12-28より前) |
| `--pose gpu` (RTMW3D-x) | 約32fps | 記録なし (2026-12-28より前) |

## USBカメラのMJPEGの展開

既定 (`--jpeg circuit`) では、JetsonのJPEG専用回路 (NVJPG) で展開し、推論に必要な部分だけをGPUで切り出す (`src/hwjpeg.rs`、`shim/nvjpg.cpp`、`shim/crop.cu`)。CPUの負担を減らすため。`--jpeg cpu` で以前の方法 (libjpeg-turbo) に戻せる。

次の時は自動でCPUが代わる:

- 専用回路が失敗した時。たまに理由なく失敗するが、デコーダーを作り直すとまた動く。失敗が続いたら60秒休ませる
- 欠けた画像と、ブロックの行ごとにリスタートマーカーがない画像。専用回路は欠けたデータに気づかないので、先に `jpeg::complete` で確かめる
- 切り出す前に次の画像が来た時。専用回路は同じメモリに上書きするので、使えるのは最新の1枚だけ

CPUとの差と処理時間は、Jetsonで次のテストが表示する (`FBT_JPEG` にカメラの画像のディレクトリを渡せる):

    cargo test --release same_input_as_on_the_cpu -- --ignored --nocapture
    FBT_JPEG=画像のディレクトリ cargo test --release circuit_gives_the_same_pose -- --ignored --nocapture

### 試してやめた方法

- GStreamerの `nvv4l2decoder` / `nvjpegdec` は、このカメラで失敗した
- 2026-12-27に、`NvJPEGDecoder` で展開してVICで縮小する方法を試した。12,000枚で失敗はなかったが、5.5〜6.3 msかかり、当時のCPU方式の5.3 msより速くなかった (CPU時間は約3 msに減った)。VICでBGRxに直接変換すると暗部がつぶれる。試験用コードは `/mnt/nas/work/jpeg`
- 専用回路のメモリをCPUから直接読むと、とても遅い。切り出しをGPUでするのはこのため
