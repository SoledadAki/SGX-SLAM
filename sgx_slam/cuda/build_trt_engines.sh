#!/usr/bin/env bash
# Build TensorRT FP16 engines for XFeat (320x224) and YOLOv8n (640x640) on Jetson / NVIDIA GPU
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MODELS_DIR="${REPO_ROOT}/models"
OUT_DIR="${1:-${MODELS_DIR}}"
TRTEXEC="${TRTEXEC:-$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec)}"

if [ ! -x "${TRTEXEC}" ]; then
    echo "[ERROR] trtexec not found at ${TRTEXEC}. Set TRTEXEC=/path/to/trtexec." >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"

echo "=== [1/2] Building XFeat 320x224 TensorRT FP16 Engine ==="
"${TRTEXEC}" \
    --onnx="${MODELS_DIR}/xfeat_320x224.onnx" \
    --saveEngine="${OUT_DIR}/xfeat_320x224_fp16.engine" \
    --fp16 \
    --workspace=1024

echo "=== [2/2] Building YOLOv8n 640x640 TensorRT FP16 Engine ==="
"${TRTEXEC}" \
    --onnx="${MODELS_DIR}/yolov8n.onnx" \
    --saveEngine="${OUT_DIR}/yolov8n_fp16.engine" \
    --fp16 \
    --workspace=1024

echo "=== TensorRT FP16 engines built successfully ==="
ls -lh "${OUT_DIR}/xfeat_320x224_fp16.engine" "${OUT_DIR}/yolov8n_fp16.engine"
