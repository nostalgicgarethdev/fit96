"""Build a tensor inventory straight from the Hugging Face safetensors headers.

Only the JSON header of each shard is downloaded (HTTP Range requests), never the weights.
Run:  python -m fit96.inventory deepseek-ai/DeepSeek-V4.1-Flash-1214 > fit96/data/dsv41-flash-1214.json
"""
from __future__ import annotations
import json, re, struct, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

HF = "https://huggingface.co"

# HF tensor name -> planner class. Order matters (first match wins).
CLASS_RULES = [
    (r"\.scale$", "scales"),                                   # FP8/FP4 block scales, folded into any requant
    (r"^mtp\.", "mtp"),                                        # DSpark / MTP draft layers (separate GGUF in llama.cpp)
    (r"^(vision|aligner|image_)", "vision"),                   # vision tower (mmproj GGUF)
    (r"^layers\.\d+\.ffn\.experts\.\d+\.w[123]\.weight$", "routed_experts"),
    (r"^layers\.\d+\.ffn\.shared_experts\.", "shared_experts"),
    (r"^layers\.\d+\.attn\.(wq_a|wq_b|wkv|wo_a|wo_b)\.weight$", "attention"),
    (r"^layers\.\d+\.attn\.(indexer|compressor)\.", "attention_aux"),
    (r"^layers\.\d+\.ffn\.gate\.", "router"),
    (r"^layers\.\d+\.engram\.embed\.weight$", "engram_tables"),
    (r"^layers\.\d+\.engram\.", "engram_proj"),
    (r"^embed\.weight$", "token_embd"),
    (r"^head\.weight$", "output"),
    (r".*", "small_f32"),                                      # norms, hyper-connection mixers, sinks
]

def classify(name: str) -> str:
    for pat, cls in CLASS_RULES:
        if re.search(pat, name):
            return cls
    return "small_f32"

def logical_params(dtype: str, shape: list[int], name: str) -> int:
    n = 1
    for d in shape:
        n *= d
    # FP4 experts are packed two per byte and stored as I8
    if dtype == "I8" and ".experts." in name:
        n *= 2
    return n

def _get(url: str, rng: str) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={rng}", "User-Agent": "fit96"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()

def shard_header(repo: str, fname: str) -> dict:
    url = f"{HF}/{repo}/resolve/main/{fname}"
    n = struct.unpack("<Q", _get(url, "0-7")[:8])[0]
    return json.loads(_get(url, f"8-{8 + n - 1}"))

def build(repo: str) -> dict:
    with urllib.request.urlopen(f"{HF}/api/models/{repo}", timeout=60) as r:
        meta = json.load(r)
    shards = sorted(s["rfilename"] for s in meta["siblings"] if re.match(r"model-.*\.safetensors$", s["rfilename"]))
    with urllib.request.urlopen(f"{HF}/{repo}/raw/main/config.json", timeout=60) as r:
        config = json.load(r)
    with ThreadPoolExecutor(8) as ex:
        headers = list(ex.map(lambda f: shard_header(repo, f), shards))
    classes: dict[str, dict] = {}
    for h in headers:
        for name, t in h.items():
            if name == "__metadata__":
                continue
            c = classes.setdefault(classify(name), {"params": 0, "tensors": 0, "source_bytes": 0, "dtypes": {}})
            c["tensors"] += 1
            c["source_bytes"] += t["data_offsets"][1] - t["data_offsets"][0]
            c["dtypes"][t["dtype"]] = c["dtypes"].get(t["dtype"], 0) + 1
            if c is not classes.get("scales"):
                c["params"] += logical_params(t["dtype"], t["shape"], name)
    tc = config["text_config"]
    return {"repo": repo, "url": f"{HF}/{repo}", "shards": len(shards),
            "safetensors_total_bytes": sum(c["source_bytes"] for c in classes.values()),
            "config": {k: tc[k] for k in ("hidden_size", "moe_intermediate_size", "num_hidden_layers", "n_routed_experts",
                       "n_shared_experts", "num_experts_per_tok", "head_dim", "num_key_value_heads", "num_attention_heads",
                       "sliding_window", "compress_ratios", "kv_source_layer_ids", "index_source_layer_ids",
                       "index_head_dim", "engram_layer_ids", "engram_num_embeddings", "engram_max_ngram_size",
                       "engram_n_heads", "engram_head_dim", "max_position_embeddings", "vocab_size")},
            "quantization_config": config.get("quantization_config"),
            "classes": dict(sorted(classes.items(), key=lambda kv: -kv[1]["params"]))}

if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1] if len(sys.argv) > 1 else "deepseek-ai/DeepSeek-V4.1-Flash-1214"), indent=1))
