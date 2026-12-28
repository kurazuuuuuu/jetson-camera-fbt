---
paths:
  - "src/{capture,jpeg,hwjpeg}.rs"
  - "shim/{jpeg,nvjpg}.cpp"
  - "shim/crop.*"
---
# カメラ入力

- 変える前に `docs/hardware-notes.md` を読む。JPEG専用回路の癖と、試してやめた方法がある
- 切り出しは `src/image.rs` (CPU) と `shim/crop.cu` (GPU) の両方にある。同じ結果になるように揃えて変える
