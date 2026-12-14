#!/usr/bin/env bash
# OpenAI-compatible server on :8080. The Engram tables are read lazily from the mmap'd file (--lazy-mode on, needs mmap), so they stay on the SSD: never pass --mlock or --no-mmap.
set -euo pipefail; source "$(dirname "$0")/env.sh"
if [ "$(uname)" = "Darwin" ]; then
  # macOS caps GPU-wired memory at ~75% of RAM by default. Let Metal use 88 GB of a 96 GB machine.
  sudo sysctl iogpu.wired_limit_mb=${WIRED_MB:-90112}
fi
exec "$LLAMA_CPP/build/bin/llama-server" -m "$WORK/dsv41-flash-fit96.gguf" \
  --alias dsv41-flash-fit96 --jinja -c "$CTX" -ngl 99 \
  --load-mode mmap --lazy-mode on -fa on \
  --temp 1.0 --top-p 1.0 --host 127.0.0.1 --port 8080
