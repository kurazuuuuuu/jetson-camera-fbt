---
paths:
  - "src/{calib,filter,legs,smooth,solve,stand}.rs"
---
# 3D化とキャリブレーション

- 方式や定数を変える前に `docs/tracking.md` を読む。試してやめた方法と、実測で決めた値の理由がある
- モデルの奥行きと、足の「上げた/上げていない」の切り替えは、実測の結果やめた。戻さない
- 効果は記録の再生 (`docs/development.md`) で前後を比べて示す
