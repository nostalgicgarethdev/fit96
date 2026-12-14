#!/usr/bin/env bash
# Official weights: FP8 dense + FP4 experts + FP8 Engram tables, 48 shards, ~510 GB.
set -euo pipefail; source "$(dirname "$0")/env.sh"
python3 -m pip install -U "huggingface_hub[cli]"
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir "$HF_DIR"
