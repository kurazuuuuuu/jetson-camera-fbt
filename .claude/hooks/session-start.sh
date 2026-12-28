#!/bin/bash
# SessionStart: stdout becomes context for Claude.
cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0
if [ "$(git config core.hooksPath)" != .githooks ]; then
    echo "git hookが無効。有効にするには: direnv allow (または git config core.hooksPath .githooks)"
fi
if [ ! -d /usr/local/cuda ] || [ ! -d third_party/nvinfer ]; then
    echo "この環境にはCUDA/TensorRTがなく、cargo build / test は通らない (docs/development.md)。"
fi
exit 0
