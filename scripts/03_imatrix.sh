#!/usr/bin/env bash
# Importance matrix = per-tensor activation stats + per-expert call counts (used for pruning AND quantizing).
# Option A (default): a published imatrix for this exact model (Xylolabs, 64 x 4096-token chunks).
# Option B: IMATRIX_OWN=1 computes your own from a calibration text (slow: the source GGUF streams from SSD).
set -euo pipefail; source "$(dirname "$0")/env.sh"
if [ "${IMATRIX_OWN:-0}" = "1" ]; then
  : "${CALIB:?set CALIB=/path/to/calibration.txt (code + chat + Solana/Rust text works well)}"
  "$LLAMA_CPP/build/bin/llama-imatrix" -m "$WORK/dsv41-flash-src.gguf" -f "$CALIB" -o "$WORK/imatrix.gguf" -c 4096 --chunks 64
else
  hf download Xylolabs/DeepSeek-V4.1-Flash-1214-GGUF imatrix-DeepSeek-V4.1-Flash-1214.gguf --local-dir "$WORK"
  mv "$WORK/imatrix-DeepSeek-V4.1-Flash-1214.gguf" "$WORK/imatrix.gguf"
fi
