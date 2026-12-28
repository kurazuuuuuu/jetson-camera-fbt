---
paths:
  - "driver/**"
  - "src/steamvr.rs"
---
# SteamVRドライバと通信

- 通信形式は `src/steamvr.rs` と `driver/driver.cpp` を同時に変える。配布済みの古いドライバも読めるままにする
- ドライバを変えたら `driver/VERSION` を上げる (pre-commitと `driver/build.sh` が確かめる)
- `driver/openvr/openvr_driver.h` の `GetPose` はMinGW用に変更済み。上流の版で上書きしない
- 通信は模擬vrserverで確認できる (`docs/development.md`)
