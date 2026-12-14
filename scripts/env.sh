# Shared paths. Override any of these before running the numbered scripts.
export WORK="${WORK:-$HOME/fit96-work}"            # peak ~1.3 TB at the prune step (delete the download after 02 and the converted file after 04), ~290 GB at the end
export LLAMA_CPP="${LLAMA_CPP:-$WORK/llama.cpp}"
export HF_DIR="${HF_DIR:-$WORK/DeepSeek-V4.1-Flash-1214}"
export KEEP="${KEEP:-192}"                          # routed experts kept per layer (of 384)
export EXPERT_TYPE="${EXPERT_TYPE:-iq2_xxs}"
export CTX="${CTX:-131072}"
mkdir -p "$WORK"
