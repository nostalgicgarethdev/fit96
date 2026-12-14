#!/usr/bin/env bash
# Keep the KEEP most-used routed experts in each of the 40 MoE layers (byte-exact slice, no requant).
set -euo pipefail; source "$(dirname "$0")/env.sh"
python3 -m pip install -q "gguf>=0.17" numpy
python3 -m fit96.prune --model "$WORK/dsv41-flash-src.gguf" --imatrix "$WORK/imatrix.gguf" --keep "$KEEP" \
  --out "$WORK/dsv41-flash-pruned.gguf" --out-imatrix "$WORK/imatrix-pruned.gguf"
