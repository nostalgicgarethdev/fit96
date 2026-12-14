# fit96

**Fit DeepSeek-V4.1-Flash-1214 into a 96 GB machine, then run a local Solana dev agent on it.**

On 2026-12-14 DeepSeek shipped [DeepSeek-V4.1-Flash-1214](https://x.com/deepseek_ai/status/2132452693746864478): "on par with open-source models several times its size", with parallel tool calling to cut agent round trips. Toly [asked](https://x.com/toly/status/2132603332783169720): *"Can someone fit this thing into 96gb?"*

The checkpoint is 510 GB on disk. The smallest community quants we could find are 213 GB. This repo gets the resident footprint to **about 85.5 GB at 128K context**, with a recipe, the scripts to build it, a planner that shows every gigabyte, and a Solana agent that uses the model's parallel tool calls against mainnet.

## The model, in real numbers

Every number below comes from the official repo [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214): its [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json), its reference code [inference/model.py](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/model.py), and the tensor shapes in the 48 safetensors headers. [fit96/inventory.py](fit96/inventory.py) downloads only those headers (HTTP range requests) and writes [fit96/data/dsv41-flash-1214.json](fit96/data/dsv41-flash-1214.json). Its total matches the parameter count Hugging Face reports for the repo, to the parameter (a test checks this).

| | |
|---|---|
| Total parameters | **763.2 B** (763,205,315,794) |
| Routed experts | 543.6 B = 40 layers x 384 experts x 3 x (2304 x 5120), stored FP4 |
| Engram n-gram tables | 196.6 B = 2 tables (layers 1 and 14), 384 M rows x 256, stored FP8 |
| Attention (low-rank Q and grouped low-rank O, one shared 512-dim KV latent) | 5.06 B |
| Shared experts | 1.42 B (1 per layer) |
| Embedding / output head | 0.66 B each, vocab 129,280 |
| MTP / DSpark draft layers | 14.2 B (3 layers; speculative decoding only) |
| Vision tower | 0.49 B |
| Active per token | **about 16.1 B** (6 of 384 experts + shared + attention + head; our sum from the shapes, not a DeepSeek figure) |
| Native dtype | FP8 E4M3 dense, FP4 experts, UE8M0 block scales |
| Context | 1,048,576 tokens (YaRN x16 over 65,536) |
| Attention | 128-token sliding window on every layer, plus compressed sparse attention: layers 2/8/14 compress KV 2:1 and layer 20 keeps it 1:1, other layers reuse those caches through a two-level indexer (top 512) |

### Why it does not "just fit"

Even at a 2.06-bit quant (IQ2_XXS), the 384 routed experts alone are **140 GB**, and the Engram tables are another **197 GB** at 8 bits. Published GGUFs for this model start at [213.5 GB (IQ2_XXS)](https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-GGUF) and the smallest [MLX build is 313 GB](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-1214-oQ2e-mtp).

### Two things make it fit

1. **The Engram tables do not need RAM.** They are lookup tables, not matmul weights. Per token the model reads 2 layers x 3 n-gram orders x 8 heads = 48 rows of 256 values, about **12.8 KB** at Q8_0. llama.cpp's `deepseek41` support stores them as one `per_layer_token_embd` tensor that is read with `GET_ROWS` on the CPU side, so with mmap (the default) only the rows you touch get paged in from the SSD. 209 GB stays on disk.
2. **Drop the experts the router rarely picks.** A llama.cpp importance matrix records how often each expert is called (`blk.N.ffn_down_exps.weight.counts`, one count per expert). [fit96/prune.py](fit96/prune.py) keeps the top 192 of 384 in each layer, slicing the expert tensors, router rows and router biases byte for byte, and writes a matching pruned imatrix. This is the same "remove the cold experts" idea as Cerebras' REAP work, done on a GGUF.

## The recipe (default, 96 GB)

```
$ fit96 plan
DeepSeek-V4.1-Flash-1214 | 192/384 experts | ctx 131,072 | RAM 96 GB
class             params(B)     type       GB  where
engram_tables       196.614     q8_0    208.9  disk
routed_experts      271.791  iq2_xxs    70.07  ram
attention             5.065     q8_0     5.38  ram
shared_experts        1.416     q8_0      1.5  ram
token_embd            0.662     q8_0      0.7  ram
output                0.662     q6_k     0.54  ram
engram_proj           0.315     q8_0     0.33  ram
router                0.079      f32     0.31  ram
small_f32              0.04      f32     0.16  ram
attention_aux         0.062     q8_0     0.07  ram
weights in RAM         79.08 GB
weights on SSD         208.9 GB  (mmap, ~12.8 KB read per token)
KV cache                0.42 GB  (3200 B/token)
compute + hot pages      6.0 GB
RESIDENT                85.5 GB of 88 usable -> headroom 2.5 GB
FITS
```

Routed experts at 2.06 bits (IQ2_XXS), everything that runs every token (attention, shared expert, Engram projection) at 8.5 bits (Q8_0), output head at Q6_K, router and hyper-connection mixers in F32. 8 GB is held back for macOS and apps, so the box has about 10.5 GB free in total. The GGUF file is about 288 GB, of which 79 GB is resident.

| Context | KV cache (f16) | Resident | Fits in 96 GB |
|---|---|---|---|
| 32K | 0.11 GB | 85.2 GB | yes |
| 128K | 0.42 GB | 85.5 GB | yes |
| 256K | 0.84 GB | 85.9 GB | yes |
| 1M | 3.36 GB | 88.4 GB | no (0.4 GB over); yes with a q8_0 KV cache (86.9 GB) |

The KV cache is tiny because only four layers keep a long-range cache, compressed to 3,200 bytes per token in total (the formula is in `kv_bytes_per_token`, taken from the reference `model.py`).

Other budgets: `fit96 search --ram 128` and the like list every combination of experts kept and expert bit-width that fits, best first. The rule: never go below 2 bits on experts, keep as many experts as possible, then spend what is left on more bits.

## Lean proof

[proofs/](proofs/) is a Lean 4 project (`cd proofs && lake build`, Lean 4.37.0, no Mathlib, no `sorry`). All the arithmetic is exact, in `Nat`, with bits per weight stored in sixteenths so every llama.cpp type is an integer. It proves:

- `fits_96GiB`: the shipped recipe's resident total (every resident weight group's params times its bits, plus the KV cache at 128K, plus the compute-buffer and hot-page overheads) is at most 96 GiB.
- `fits_usable`: the same total is also at most 88 GB (96 GB minus the 8 GB OS reserve), which is the planner's own budget.
- `resident_exact`: the total is exactly 85,501,238,368 bytes.
- `unpruned_does_not_fit`: the same recipe with all 384 experts kept does not fit in 96 GiB.
- `weightUnits_mono`, `residentUnits_mono`, `lower_one_group` and `fits_of_lower`: the size formula is monotone in bits per weight. Lowering any group's bits never raises the total, so every lower-bit variant of a recipe that fits also fits.

`tests/test_lean_constants.py` re-derives every constant in `proofs/Fit96/Recipe.lean` from the planner, and fails if any differs. It also checks that the exact Lean total equals the planner's total and runs `lake build`.

## Website

https://fit96.vercel.app has the same planner ported to JavaScript as an interactive calculator ([web/planner.js](web/planner.js)). `tests/test_js_planner.py` runs it under Node and checks that it matches the Python planner to the byte on the shipped recipe and five other recipes.

## Quickstart

```bash
git clone https://github.com/nostalgicgarethdev/fit96 && cd fit96
python3 -m venv .venv && . .venv/bin/activate && pip install -e '.[test]'
pytest -q                  # 23 tests: planner, pruner (synthetic GGUF), agent, Lean constants, JS calculator parity
fit96 plan                 # the table above
fit96 plan --experts 384   # see why the unpruned model does not fit
fit96 search --ram 96
```

### Build and run the 96 GB model

You need llama.cpp (it has the `deepseek41` architecture), about 1.3 TB of free disk while converting (about 300 GB at the end) and a fast NVMe SSD.

```bash
scripts/00_build_llamacpp.sh   # build llama-server, llama-quantize, llama-imatrix
scripts/01_download.sh         # 510 GB official weights
scripts/02_convert.sh          # HF -> GGUF (experts copied bit-exact as MXFP4, Engram as BF16)
scripts/03_imatrix.sh          # published imatrix for this model, or IMATRIX_OWN=1 CALIB=file.txt
scripts/04_prune.sh            # keep 192/384 experts per layer by router usage
scripts/05_quantize.sh         # planner recipe -> llama-quantize --dry-run, then the real quant
scripts/06_serve.sh            # OpenAI-compatible server on http://127.0.0.1:8080/v1
```

`06_serve.sh` raises the macOS GPU wired-memory limit to 88 GB (`sysctl iogpu.wired_limit_mb`), keeps the Engram tables on the CPU side (`-ot per_layer_token_embd=CPU`), and serves with `--jinja` so tool calls go through the model's chat template. Don't add `--mlock` or `--no-mmap`, because the Engram tables have to stay on disk.

**No pruning, slower:** `scripts/06b_serve_unpruned_ssd.sh` keeps all 384 experts at IQ2_XXS (149 GB) and leaves them on the CPU side so the cold ones page in from the SSD. You get the full expert set, but how fast it runs depends on how often a token needs an expert that isn't already in memory.

**Rough speed ceiling:** each token reads about 10.5 GB of active weights at this recipe. A memory-bandwidth-bound decoder therefore tops out around 38 tok/s at 400 GB/s and 78 tok/s at 819 GB/s. Real numbers will be lower. We have not measured them.

## sol96: the Solana agent

sol96 is a local agent that talks to any OpenAI-compatible server (llama-server above, mlx_lm.server, vLLM). It sends `parallel_tool_calls: true` and runs every tool call from one model turn at the same time, which is what V4.1-Flash-1214 was tuned for. It is standard library only and has no dependencies.

**On chain it only reads.** The RPC client refuses any method that isn't on a read-only allowlist (`sendTransaction` raises before any network call). It never loads a keypair, never signs, and its system prompt tells the model never to ask for keys.

| Tool | What it does |
|---|---|
| `get_balance` | SOL balance |
| `get_token_accounts` | non-zero SPL and Token-2022 balances |
| `get_recent_transactions` | latest signatures for an address |
| `get_transaction` | fee, success, compute units, programs, log tail |
| `get_account_info` | owner, lamports, executable, parsed data |
| `get_program_accounts` | program accounts with a required dataSize/memcmp filter |
| `get_cluster_status` | slot, epoch, node version |
| `scaffold_anchor_program` | writes a minimal Anchor program (PDA seeds, has_one, checked math) to a local folder |
| `review_anchor_program` | static checks: AccountInfo without `/// CHECK`, mutable accounts with no has_one/constraint/seeds, no Signer, unchecked arithmetic, unwrap, raw invoke, init_if_needed, remaining_accounts |

```bash
# against the 96 GB model
python -m sol96 ask "Compare what vines1vzrYbzLMRdu58ou5XTby4qAqVRLmqo36NKPTg holds on mainnet with its last 3 transactions"

# any tool directly, no model needed
python -m sol96 tool get_balance address=vines1vzrYbzLMRdu58ou5XTby4qAqVRLmqo36NKPTg
python -m sol96 --rpc devnet tool get_cluster_status
python -m sol96 tool review_anchor_program path=./programs/my_prog

# try the loop without the model: a mock server that emits parallel tool calls
python -m sol96.mock_server 8089 &
SOL96_BASE_URL=http://127.0.0.1:8089/v1 python -m sol96 ask "What does vines1vzrYbzLMRdu58ou5XTby4qAqVRLmqo36NKPTg hold?"
```

Environment variables: `SOL96_BASE_URL` (default `http://127.0.0.1:8080/v1`), `SOL96_MODEL`, `SOL96_RPC` (`mainnet`, `devnet`, `testnet` or your own RPC URL). Public RPCs are rate limited, so for real use point `SOL96_RPC` at your own endpoint. Put a keyed RPC URL in your shell environment, not in code.

## What was tested, and what was not

Tested:
- The parameter inventory matches Hugging Face's count exactly. Planner math, KV formula and CLI exit codes all pass (11 tests).
- The Lean proof builds with no `sorry`, and its constants match the planner (3 tests). The JS calculator matches the Python planner (2 tests).
- The pruner was run on a synthetic GGUF with F32 and Q8_0 expert tensors: the right experts are kept, expert_count is rewritten, router rows and bias are sliced, and the imatrix is pruned to match.
- The sol96 tools were run against live Solana mainnet (balance, token accounts, transactions, account info, filtered program accounts, cluster status). The agent loop with parallel tool calls was run end to end against the mock model server.

Not tested (yet):
- We have not built the 96 GB GGUF or run it. That needs 510 GB of downloads and a 96 GB machine, and this repo was written on a box without either.
- We have not measured the quality loss from 50% expert pruning plus 2-bit experts. Expect a real drop compared with the full model. REAP-style results on other MoEs suggest that pruning cold experts costs less than going below 2 bits, which is why the planner prefers pruning, but you should benchmark it on your own tasks.
- The planner's overheads (8 GB for the OS, 4 GB of compute buffers, 2 GB of hot Engram pages) are estimates. The weight sizes are exact for the chosen types. `llama-quantize --dry-run` in `05_quantize.sh` prints the real file size before you commit hours.
- How well tool calls work through llama-server depends on llama.cpp's template and parser support for this model. If tool calls come back as plain text, update llama.cpp.
- The MTP/DSpark speculative-decoding layers and the vision tower are left out of the 96 GB build.
- We used llama.cpp rather than MLX because we did not find a way to keep the 197 GB Engram tables out of RAM in mlx-lm. llama.cpp does this today through mmap and CPU-side `GET_ROWS`.

## Sources

- toly: https://x.com/toly/status/2132603332783169720
- DeepSeek launch post: https://x.com/deepseek_ai/status/2132452693746864478
- Model card, config, reference code: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214
- llama.cpp `deepseek41` arch and tensor names: https://github.com/ggml-org/llama.cpp/blob/master/src/llama-arch.cpp
- llama.cpp converter (MXFP4 experts, Engram as `per_layer_token_embd`): https://github.com/ggml-org/llama.cpp/blob/master/conversion/deepseek41.py
- llama-quantize `--tensor-type` (regex), `--dry-run`: https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/quantize.cpp
- imatrix per-expert counts: https://github.com/ggml-org/llama.cpp/blob/master/common/imatrix-loader.cpp
- Published imatrix and GGUF sizes: https://huggingface.co/Xylolabs/DeepSeek-V4.1-Flash-1214-GGUF
- Smallest MLX build: https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-1214-oQ2e-mtp

MIT licensed. The model weights are MIT licensed by DeepSeek.
