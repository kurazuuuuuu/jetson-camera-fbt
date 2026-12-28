#!/bin/bash
# SessionStart: stdout becomes context for Claude.
cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0
if [ "$(git config core.hooksPath)" != .githooks ]; then
    echo "git hookが無効。有効にするには: direnv allow (または git config core.hooksPath .githooks)"
fi
if [ ! -e /etc/nv_tegra_release ]; then
    echo "この環境はJetsonではない。cargoには --no-default-features を付け、devboxの中で動かす (scripts/check.sh は両方を自動で行う)。推論は動かない。"
fi
exit 0
