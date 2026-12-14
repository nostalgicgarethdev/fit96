#!/usr/bin/env bash
# Mixed-precision quant from the planner's recipe. Dry run first so you see the size before burning hours.
set -euo pipefail; source "$(dirname "$0")/env.sh"
cd "$WORK"
python3 -m fit96.cli recipe --experts "$KEEP" --expert-type "$EXPERT_TYPE" --ctx "$CTX" --out recipe.txt
Q=(--allow-requantize --imatrix imatrix-pruned.gguf --tensor-type-file recipe.txt
   --token-embedding-type q8_0 --output-tensor-type q6_k)
"$LLAMA_CPP/build/bin/llama-quantize" --dry-run "${Q[@]}" dsv41-flash-pruned.gguf "$(echo "$EXPERT_TYPE" | tr a-z A-Z)"
"$LLAMA_CPP/build/bin/llama-quantize" "${Q[@]}" dsv41-flash-pruned.gguf dsv41-flash-fit96.gguf "$(echo "$EXPERT_TYPE" | tr a-z A-Z)"
ls -lh dsv41-flash-fit96.gguf
