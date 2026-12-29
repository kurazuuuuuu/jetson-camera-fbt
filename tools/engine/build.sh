#!/bin/bash
# Makes the pose engines for the GPU and the NVDLA from OpenMMLab's RTMPose-m body26 (Halpe-26, 256x192):
#   tools/engine/build.sh end2end.onnx models/m26_256
# writes models/m26_256_gpu_fp16.engine, models/m26_256_dla_fp16.engine and models/m26_256_dla_fp16.head.
# end2end.onnx is inside
# https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip
#
# The Python part needs onnx, onnxruntime and numpy and runs on any machine. The last steps have to run
# on the Jetson, because an engine only fits the machine it was built on. The GPU one takes about 20 minutes.
# Stop the tracker first: with little free memory TensorRT leaves out faster variants.
# With ONNX_ONLY=1 the script stops before them and writes .onnx files instead.
set -e
[ $# = 2 ] || { sed -n '2,11p' "$0"; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
# On the same disk as the results, which replace the old files only when all of them are done.
new=$(mktemp -d "$2.XXXXXX")
trap 'rm -rf "$tmp" "$new"' EXIT
python3 "$here/make_static.py" "$1" "$tmp/a"            # fixed shapes, and operations that the NVDLA has
python3 "$here/make_dla.py" "$tmp/a_dla.onnx" "$tmp/b"  # cut off the head, which runs on the CPU
name=$(basename "$2"); gpu=$new/${name}_gpu_fp16 dla=$new/${name}_dla_fp16
python3 "$here/export_head.py" "$tmp/b_head.onnx" "$dla.head"
if [ -n "$ONNX_ONLY" ]; then
    cp "$tmp/a_static.onnx" "$gpu.onnx"
    cp "$tmp/b_bb.onnx" "$dla.onnx"
    mv "$new"/* "$(dirname "$2")"
    exit
fi
# Without a trial run: stopping one on the NVDLA could hang it.
trtexec=/usr/src/tensorrt/bin/trtexec
$trtexec --onnx="$tmp/a_static.onnx" --saveEngine="$gpu.engine" --buildOnly --fp16
$trtexec --onnx="$tmp/b_bb.onnx" --saveEngine="$dla.engine" --useDLACore=0 --buildOnly \
    --fp16 --inputIOFormats=fp16:chw16 --outputIOFormats=fp16:chw16
mv "$new"/* "$(dirname "$2")"
