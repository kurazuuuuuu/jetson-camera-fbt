#!/bin/bash
# Makes the NVDLA pose engine from OpenMMLab's RTMPose-m body26 (Halpe-26, 256x192):
#   tools/engine/build.sh end2end.onnx models/m26_256_dla_fp16
# end2end.onnx is inside
# https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip
#
# The Python part needs onnx, onnxruntime and numpy and runs on any machine. The last step has to run
# on the Jetson, because an engine only fits the machine it was built on. It takes a few minutes.
set -e
[ $# = 2 ] || { sed -n '2,9p' "$0"; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
python3 "$here/make_static.py" "$1" "$tmp/a"            # fixed shapes, only operations the NVDLA has
python3 "$here/make_dla.py" "$tmp/a_dla.onnx" "$tmp/b"  # cut off the head, which runs on the CPU
python3 "$here/export_head.py" "$tmp/b_head.onnx" "$2.head"
[ -n "$ONNX_ONLY" ] && { cp "$tmp/b_bb.onnx" "$2.onnx"; exit; }
/usr/src/tensorrt/bin/trtexec --onnx="$tmp/b_bb.onnx" --saveEngine="$2.engine" --useDLACore=0 --duration=2 \
    --fp16 --inputIOFormats=fp16:chw16 --outputIOFormats=fp16:chw16
