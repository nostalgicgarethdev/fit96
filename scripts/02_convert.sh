#!/usr/bin/env bash
# HF -> GGUF. llama.cpp copies the routed experts bit-exact as MXFP4 and writes the Engram tables
# as one BF16 per_layer_token_embd tensor (~393 GB). DSpark/MTP and vision go to separate files we skip.
set -euo pipefail; source "$(dirname "$0")/env.sh"
python3 "$LLAMA_CPP/convert_hf_to_gguf.py" "$HF_DIR" --outtype bf16 --outfile "$WORK/dsv41-flash-src.gguf"
echo "done. You can delete $HF_DIR now to get ~510 GB back."
