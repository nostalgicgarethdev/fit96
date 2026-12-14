#!/usr/bin/env bash
# Build llama.cpp (has the deepseek41 architecture: Engram, compressed sparse attention, hyper-connections).
set -euo pipefail; source "$(dirname "$0")/env.sh"
[ -d "$LLAMA_CPP" ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_CPP"
cd "$LLAMA_CPP"
cmake -B build -DCMAKE_BUILD_TYPE=Release        # Metal is on by default on macOS; add -DGGML_CUDA=ON for NVIDIA
cmake --build build -j --target llama-server llama-quantize llama-imatrix llama-cli
python3 -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
