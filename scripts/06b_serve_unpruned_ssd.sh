#!/usr/bin/env bash
# Alternative: all 384 experts (no pruning), quantized to IQ2_XXS (~140 GB of experts), with the routed
# experts left on the CPU side so they page in from NVMe on demand. Full model quality-wise, but tokens/s
# is bounded by SSD reads for experts that are not already in page cache. Build it with KEEP=384 and skip 04.
set -euo pipefail; source "$(dirname "$0")/env.sh"
exec "$LLAMA_CPP/build/bin/llama-server" -m "$WORK/dsv41-flash-full-iq2xxs.gguf" \
  --alias dsv41-flash-fit96 --jinja -c "$CTX" -ngl 99 \
  --load-mode mmap --lazy-mode on -fa on -ot "ffn_(gate|up|down)_exps=CPU" \
  --temp 1.0 --top-p 1.0 --host 127.0.0.1 --port 8080
