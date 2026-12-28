# Jetson固有のメモ

機種と版は [README](../README.md#検証環境)。資料と実測は `/mnt/nas/bench/nvidia`。

## 処理速度

測り直したら行を足し、測定日、コミット、電力モード、`--slots` を書く。`--frames N` で内訳が出る。

| 姿勢推定 | 結果 | 測定日・条件 |
|---|---|---|
| `--pose dla` (RTMPose m) | 1枚約11 ms | 記録なし (2026-12-28より前) |
| `--pose gpu` (RTMW3D-l) | 約44fps | 記録なし (2026-12-28より前) |
| `--pose gpu` (RTMW3D-x) | 約32fps | 記録なし (2026-12-28より前) |

## USBカメラのMJPEGはCPUで展開する

以前 `nvv4l2decoder` / `nvjpegdec` はこのカメラで失敗した。

2026-12-27に `NvJPEGDecoder` を直接呼ぶ方法を試した:

- カメラの生のMJPEGも読めた (12,000枚で失敗なし)
- VICでの縮小まで含めて5.5〜6.3 msで、今のCPU方式5.3 msより速くはない。CPU時間は約3 msに減る
- VICでBGRxに直接変換すると暗部がつぶれるので、YUV444のまま縮小してCPUで色を変える
- 試験用コードは `/mnt/nas/work/jpeg`
