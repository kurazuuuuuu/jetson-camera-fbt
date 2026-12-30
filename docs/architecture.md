# 構成

## 処理の流れ

    カメラ / 動画
      → capture            画像を取り出す
      → hwjpeg か jpeg     JPEG専用回路かCPUで展開
      → detect, image      人を探し、切り出す (専用回路の時はGPUで切り出す)
      → pose, trt, head    姿勢推定 (普段はGPU。NVDLAは比較用)
      → filter             飛んだ検出を捨てる・平滑化
      → calib              HMDと映像からカメラの位置を求める
      → legs / solve       3D化 (HMDあり / なし)
      → stand              VRChatキャリブレーション用の立ち姿勢
      → smooth, steamvr    補間してドライバへ (UDP 39600)
      → osc, web           VRChat OSC、Webプレビュー

画像の展開・切り出し、GPUへの投入、結果の受け取りは、`pipeline` が別スレッドで重ねる。

## Jetson側 (`src/`, `shim/`)

| ファイル | 役割 | Jetson依存 |
|---|---|---|
| `main.rs` | 引数、メインループ | |
| `record.rs`, `session.rs` | 記録 (`--record`) と、起動時の条件 | |
| `replay.rs` | 記録の再生 (`fbt replay`) | |
| `pictures.rs` | カメラの画像を一時的に残す (`--record --pictures`) | |
| `testrun.rs` | テスト用の、カメラの前を歩く人 | |
| `supervise.rs` | 見張り役。本体を子プロセスで動かし、落ちるか止まったら起動し直す。見張り役が強制終了された時に本体も終わるのはLinuxだけ (`prctl`) | |
| `capture.rs` | GStreamerからのフレーム取得 | V4L2 / CSI / nvvidconv |
| `hwjpeg.rs`, `shim/nvjpg.cpp`, `shim/crop.cu` | JPEG専用回路での展開と、GPUでの切り出し。feature `jetson` が無効なら `shim/no_jetson.cpp` | NVJPG / CUDA |
| `jpeg.rs`, `shim/jpeg.cpp` | libjpeg-turboでの展開。専用回路が使えない時の代わり | |
| `image.rs` | CPUでの切り出しと正規化。入力1画素を3x3点の平均で作る。`shim/crop.cu` と揃える。縦に置いたカメラの映像は、切り出す時に起こす (`Turn`)。これより後の座標は、すべて起こした映像のもの | arm64 |
| `detect.rs` | 人の検出 | TensorRT |
| `pose.rs` | 使えるネットワーク (`Network`) と、結果の復号。RTMW3Dの奥行きは `(bin / (bins/2) - 1) * 2.1744869` m (MMPose SimCC3DLabel) | TensorRT |
| `head.rs`, `shim/head.cpp` | DLA用モデルの後段をCPUで計算 | arm64 (fp16) |
| `trt.rs`, `shim/trt.cpp` | TensorRTの薄いラッパー。feature `jetson` が無効なら `shim/no_jetson.cpp` | CUDA / TensorRT |
| `pipeline.rs` | 上の処理を重ねる。誰もいない間は毎秒約10回だけ人を探す | |
| `tracking.rs` | 姿勢推定の後の処理をまとめる。本番と記録の再生が同じものを使う | |
| `filter.rs` | 1〜2フレームだけ飛んだ検出を3D化の前に捨て (`Gate`)、信頼度の低い関節ほど強く平滑化 | |
| `calib.rs` | カメラの位置・傾き・遅延の自動推定 | |
| `legs.rs` | HMDがある時の3D化 | |
| `shape.rs` | 体の比率。平均値と、`body.conf` の読み込み | |
| `solve.rs` | HMDがない時の3D化 (プレビュー用)、カメラとレンズの計算 | |
| `stand.rs` | VRChatのキャリブレーション用の立ち姿勢 | |
| `smooth.rs` | フレーム間の補間 | |
| `steamvr.rs` | ドライバとの通信 | |
| `osc.rs` | VRChat OSCトラッカー | |
| `web.rs`, `web/` | プレビュー、設定、ドライバ配布 (axum)。1コマ = WebSocketの1通 (MessagePackで状態とJPEG、約30通/秒)。カメラのJPEGは作り直さずに送る。開けるのはIPアドレス、ドットのない名前、`.local` の名前だけ | |

`tools/engine/` は `body` と `dla` 用のエンジンを作るスクリプト ([setup.md](setup.md#姿勢推定のエンジン))。

3D化の考え方は [tracking.md](tracking.md)。

## PC側 (`driver/`)

- `driver.cpp` SteamVRドライバ。**通信形式は `src/steamvr.rs` と揃えて変更する**
- `openvr/openvr_driver.h` は `GetPose` だけMinGW用に変更してある (MSVCの呼び出し規約に合わせるため)。更新する時に消さない
- `pkg/` 配布するzipの中身
- `test/mock_host.cpp` ネイティブ版ドライバを読み込む模擬vrserver
