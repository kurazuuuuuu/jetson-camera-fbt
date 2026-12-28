# fbt

カメラ1台のフルボディトラッキング。Jetson Xavier NX で姿勢推定を動かし、USBケーブルかLAN経由で SteamVR に出力する。

姿勢推定は2通り:

- `--pose dla` **普段使う方**。RTMPose m (body26) をNVDLA 1基で動かす。1枚約11 ms。奥行きは出ない (HMDがある間は使わないので困らない)
- `--pose gpu` 指定しない時の既定。RTMW3D-l をGPUで動かす。約44fps

    ./run.sh                          # /dev/video0 (差し直して番号が変わっても自動で見つける)
    ./run.sh -i 動画.mp4 --demo       # 録画をループ再生
    ./run.sh --lan --pose dla --slots 3   # 普段の起動
    ./run.sh --lan                    # USB以外からのWeb/ドライバ接続も許可(カメラ映像が公開される)

PC側: micro-USBで接続 → http://192.168.55.1:8080 → ドライバをダウンロードして install.bat → SteamVR起動 → HMDを被って歩く。

LAN経由なら `--lan` で起動し、PCで http://<JetsonのLANアドレス>:8080 からダウンロードする。zipには配布時にUSBとLANの両方のアドレスが書き込まれ、ドライバは応答した方を使う (切れたらもう一方へ)。JetsonのIPが変わったら入れ直す。

## ビルド

    . /mnt/nas/toolchain/env.sh
    driver/build.sh          # Windows用DLLとzip (MinGW)、テスト用 .so
    cargo build --release

- ドライバを変えたら `driver/VERSION` を上げる (上げないと `build.sh` が止まる)。版はzipとフォルダの名前、install.bat、SteamVRのログ、Web画面に出る。版のない古いものは 1.0.0 と表示する
- `target-cpu=native` は使わない。rustc 1.101 (LLVM) が carmel でクラッシュする。
- `third_party/nvinfer` は `libnvinfer-dev` の .deb を展開したもの (`apt-get download` + `dpkg-deb -x`)。
- GPU用のエンジンは `trtexec --onnx=models/rtmw3d-l.onnx --fp16 --saveEngine=models/rtmw3d-l_fp16.engine` で作成 (約30分)。別機種では作り直す。
- 重いx版に戻すには `--pose /mnt/nas/bench/engines/rtmw3d-x_fp16.engine` (約32fps)。

手で入れるのは身長だけ。カメラの高さと傾きは自動で決まり、`fbt.conf` に保存される。

## 検証

`--record ファイル` で関節の座標とHMDの位置だけを記録する (映像は残さない)。記録はカメラもGPUも使わずに再生できる:

    FBT_REC=in.txt FBT_OUT=out.csv cargo test --release replay -- --ignored --nocapture

`--frames N` はNコマで止めて、処理時間の内訳を出す。

## 構成

- `src/pose.rs` RTMW3D復号。奥行きは `(bin / (bins/2) - 1) * 2.1744869` m (MMPose SimCC3DLabel)
- `src/pipeline.rs` 画像の展開・切り出し、GPUへの投入、結果の受け取りを別スレッドで重ねる (`--slots 1` で重ねない)。誰もいない間は毎秒約10回だけ人を探す
- `src/calib.rs` HMDの位置と、映像の中の目の位置から、カメラの位置・傾き・遅延を自動で求める (PnP)。HMDを被って歩くだけでよいが、目が映っている必要がある。カメラが動くと自動で探し直す。床の高さは、HMDが3秒以上あった一番高い位置と身長から決める
- `src/legs.rs` HMDがある時の3D化。HMDの本当の距離、骨の長さ、床から関節の位置を解く。モデルの奥行きは使わない。**弱点**: 少しだけ上げた足は、後ろに引いた足と区別できない
  - 胸・腰・膝の**向き**は、関節の位置ではなく足の向きから出す (正面から見た腰の幅では、わずかな雑音が大きな角度になる)。カメラが見た差は12度を超えた分だけ足す。胸はHMDの向きも使う (ドライバ1.1.0以降)
  - 手首の奥行きはコントローラーの位置から取る (ドライバ1.1.0以降)。肘の奥行きもそこから決まる。腕は胴体を引っぱらない
  - コントローラーの原点から手首までのずれ (`WRIST`, 約16 cm) はQuest Proのコントローラー + Virtual Desktopで実測した値
  - 胸はHMDの傾きも見て置く。下を向くとHMDは首より前に出るため
  - 肘のトラッカーは最初はオフ (`fbt.conf` の `elbows=1` か設定ページでオン)。腕は速く、遅れて曲がって見えるため
  - 足の高さ: 上から見下ろすカメラでは「上げた足」と「後ろに引いた足」が同じ場所に写る。普段の立ち位置から画面でどれだけ動いたかで高さを連続的に決め、よく静止している足ほど早く「そこに立っている」とみなす (`PLANTED` 以下の定数)。上げた/上げていないの切り替えは、60 cm跳ぶ不具合を出したので使わない
  - モデルの奥行きは使わない。手首で実測した誤差は標準偏差12〜17 cm (`recordings/2026-12-27-vr5.txt` とコントローラーの比較)
- `src/solve.rs` HMDがない時の3D化 (プレビュー用)。身長から求めた手足の長さで距離を解く
- `src/steamvr.rs` ↔ `driver/driver.cpp` UDP 39600。通信形式は両方を揃えて変更する
- `src/smooth.rs` カメラのフレーム間の姿勢を予測で埋め、毎秒180回 (`--rate`) 送る。予測が外れた分は約60msかけて消す。予測を強めると遅延は減るが揺れが増幅される (実測で決めた値)
- `src/filter.rs` 1〜2フレームだけ飛んだ検出を3D化の前に捨て (`Gate`)、信頼度の低い関節ほど強く平滑化
- `driver/openvr/openvr_driver.h` は `GetPose` だけMinGW用に変更 (MSVCの呼び出し規約に合わせるため)
- `driver/test/mock_host.cpp` ネイティブ版ドライバを読み込む模擬vrserver
  - GPUなしでの通信の確認: `unshare -rn` の中で、これと `cargo test --release talks_to_the_driver -- --ignored` を同時に動かす
- `src/stand.rs` VRChatのキャリブレーション用。直立して両腕を真横に広げている間、HMDの下に理想の立ち姿勢を送る (足先は18°外向き)。腕を下ろすと実測に戻る
- `camera.conf` 前回求めたカメラの位置 (自動保存)。起動時に読み、HMDと合わなければ捨てて測り直す
- `tools/calibrate.py` レンズ校正 (cv2.fisheye)。Web画面から起動し、映像に出る枠に模様を重ねて13枚撮る。`lens.conf` に保存。あれば画角の設定より優先
- USBカメラのMJPEGはCPUでデコードする。以前 `nvv4l2decoder` / `nvjpegdec` はこのカメラで失敗した。2026-12-27に NvJPEGDecoder を直接呼ぶ方法を試すと、カメラの生のMJPEGも読めた (12,000枚で失敗なし)。VICでの縮小まで含めて5.5〜6.3 msで、今のCPU方式5.3 msより速くはないが、CPU時間は約3 msに減る。VICでBGRxに直接変換すると暗部がつぶれるので、YUV444のまま縮小してCPUで色を変える。試験用コードは `/mnt/nas/work/jpeg`
- JetPack 5.1.8 と TensorRT 8.5.2 がこの機種の最終版。資料と実測は `/mnt/nas/bench/nvidia`
