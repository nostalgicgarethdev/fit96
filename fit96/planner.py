"""Memory planner: how many GB does a given quant recipe of DeepSeek-V4.1-Flash-1214 take?

All parameter counts come from fit96/data/dsv41-flash-1214.json, which fit96.inventory builds
from the real safetensors headers on Hugging Face. Bits-per-weight values are llama.cpp's
block sizes (ggml-common.h). Nothing here is a guess except values marked ASSUMPTION.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

DATA = Path(__file__).parent / "data" / "dsv41-flash-1214.json"
GB = 1e9

# llama.cpp GGML types -> bits per weight (block bytes * 8 / block elements)
BPW = {
    "f32": 32.0, "f16": 16.0, "bf16": 16.0,
    "q8_0": 8.5, "q6_k": 6.5625, "q5_k": 5.5, "q4_k": 4.5, "q4_0": 4.5, "mxfp4": 4.25,
    "iq4_xs": 4.25, "q3_k": 3.4375, "iq3_xxs": 3.0625, "q2_k": 2.625, "iq2_s": 2.5,
    "iq2_xs": 2.3125, "iq2_xxs": 2.0625, "iq1_m": 1.75, "iq1_s": 1.5625,
}

# planner class -> llama.cpp GGUF tensor-name regex (llama-quantize --tensor-type uses regex_search)
GGUF_PATTERN = {
    "routed_experts": r"ffn_(gate|up|down)_exps",
    "shared_experts": r"ffn_(gate|up|down)_shexp",
    "attention": r"attn_(q_a|q_b|kv|output_a|output_b)\.weight",
    "attention_aux": r"(indexer|compressor)",
    "engram_tables": r"per_layer_token_embd",
    "engram_proj": r"engram_kv",
}

def load_inventory(path: Path | str = DATA) -> dict:
    return json.loads(Path(path).read_text())

@dataclass
class Recipe:
    name: str = "fit96"
    experts_kept: int = 192                 # of 384 routed experts per layer (pruned by router usage)
    types: dict = field(default_factory=lambda: {
        "routed_experts": "iq2_xxs",
        "shared_experts": "q8_0",
        "attention": "q8_0",
        "attention_aux": "q8_0",
        "engram_tables": "q8_0",
        "engram_proj": "q8_0",
        "token_embd": "q8_0",
        "output": "q6_k",
        "router": "f32",                     # converter forces F32
        "small_f32": "f32",
    })
    # where each class lives. "disk" = mmap'd from NVMe, only touched rows paged in.
    on_disk: tuple = ("engram_tables",)
    include_mtp: bool = False
    include_vision: bool = False

@dataclass
class Machine:
    total_gb: float = 96.0
    os_reserve_gb: float = 8.0               # ASSUMPTION: macOS + apps; tune with --os-reserve
    compute_buffer_gb: float = 4.0           # ASSUMPTION: llama.cpp compute/scratch buffers
    engram_hot_gb: float = 2.0               # ASSUMPTION: page cache for hot Engram rows

def kv_bytes_per_token(cfg: dict, kv_bytes: float = 2.0) -> float:
    """Long-context KV per token, from the reference inference/model.py:
    only kv_source layers keep a compressed KV cache (seq/ratio x head_dim) and only
    layers that are both kv- and index-source keep an indexer key cache (seq/ratio x index_head_dim).
    Every other layer reads those shared caches. kv_bytes=2 means f16 cache."""
    ratios = cfg["compress_ratios"]
    total = 0.0
    for layer in cfg["kv_source_layer_ids"]:
        r = ratios[layer] or 1
        total += cfg["head_dim"] / r
        if layer in cfg["index_source_layer_ids"]:
            total += cfg["index_head_dim"] / r
    return total * kv_bytes

def kv_fixed_bytes(cfg: dict, kv_bytes: float = 2.0) -> float:
    """Sliding-window ring buffers: every layer keeps window x head_dim, independent of context."""
    return cfg["num_hidden_layers"] * cfg["sliding_window"] * cfg["head_dim"] * kv_bytes

def engram_bytes_per_token(cfg: dict, bpw: float) -> float:
    """Rows read from the Engram tables per token: layers x (ngram orders 2..max) x heads rows of head_dim."""
    rows = len(cfg["engram_layer_ids"]) * (cfg["engram_max_ngram_size"] - 1) * cfg["engram_n_heads"]
    return rows * cfg["engram_head_dim"] * bpw / 8

def class_params(inv: dict, recipe: Recipe) -> dict:
    cls = {k: v["params"] for k, v in inv["classes"].items() if k != "scales"}
    if not recipe.include_mtp:
        cls.pop("mtp", None)
    if not recipe.include_vision:
        cls.pop("vision", None)
    n = inv["config"]["n_routed_experts"]
    cls["routed_experts"] = cls["routed_experts"] * recipe.experts_kept // n
    return cls

def plan(recipe: Recipe | None = None, machine: Machine | None = None, ctx: int = 131072,
         kv_type: str = "f16", inv: dict | None = None) -> dict:
    recipe, machine, inv = recipe or Recipe(), machine or Machine(), inv or load_inventory()
    cfg = inv["config"]
    rows, ram, disk = [], 0.0, 0.0
    for c, p in class_params(inv, recipe).items():
        t = recipe.types.get(c, "q8_0")
        gb = p * BPW[t] / 8 / GB
        where = "disk" if c in recipe.on_disk else "ram"
        rows.append({"class": c, "params_b": round(p / 1e9, 3), "type": t, "gb": round(gb, 2), "where": where})
        if where == "ram":
            ram += gb
        else:
            disk += gb
    kvb = BPW[kv_type] / 8
    kv = (kv_bytes_per_token(cfg, kvb) * ctx + kv_fixed_bytes(cfg, kvb)) / GB
    hot = machine.engram_hot_gb if recipe.on_disk else 0.0
    resident = ram + kv + machine.compute_buffer_gb + hot
    usable = machine.total_gb - machine.os_reserve_gb
    return {
        "recipe": asdict(recipe), "machine": asdict(machine), "ctx": ctx, "kv_type": kv_type,
        "rows": sorted(rows, key=lambda r: -r["gb"]),
        "weights_ram_gb": round(ram, 2), "weights_disk_gb": round(disk, 2),
        "gguf_file_gb": round(ram + disk, 2),
        "kv_gb": round(kv, 2), "kv_bytes_per_token": kv_bytes_per_token(cfg, kvb),
        "compute_buffer_gb": machine.compute_buffer_gb, "engram_hot_gb": hot,
        "resident_gb": round(resident, 2), "resident_bytes": resident * GB, "usable_gb": usable,
        "headroom_gb": round(usable - resident, 2), "fits": resident <= usable,
        "engram_read_bytes_per_token": engram_bytes_per_token(cfg, BPW[recipe.types["engram_tables"]]),
        "active_params_b": round(active_params(inv, recipe) / 1e9, 2),
    }

def active_params(inv: dict, recipe: Recipe) -> float:
    cfg, c = inv["config"], inv["classes"]
    routed = c["routed_experts"]["params"] / cfg["n_routed_experts"] * cfg["num_experts_per_tok"]
    return routed + sum(c[k]["params"] for k in ("attention", "shared_experts", "router", "output",
                                                  "attention_aux", "engram_proj", "small_f32"))

EXPERT_TYPES = ["iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "q2_k", "iq3_xxs", "q3_k", "iq4_xs", "q4_k"]

def search(machine: Machine | None = None, ctx: int = 131072, min_bpw: float = 2.0,
           inv: dict | None = None, step: int = 32) -> list[dict]:
    """Every (experts kept, expert type) combo that fits, best first.
    Rule: never go below min_bpw on experts (sub-2-bit quality collapses), then keep as many
    experts as possible, then spend leftover memory on more expert bits."""
    inv = inv or load_inventory()
    n = inv["config"]["n_routed_experts"]
    out = []
    for kept in range(n, 0, -step):
        for t in EXPERT_TYPES:
            r = Recipe(experts_kept=kept)
            r.types = dict(r.types, routed_experts=t)
            p = plan(r, machine, ctx, inv=inv)
            if p["fits"]:
                out.append({"experts_kept": kept, "expert_type": t, "expert_bpw": BPW[t],
                            "resident_gb": p["resident_gb"], "headroom_gb": p["headroom_gb"],
                            "gguf_file_gb": p["gguf_file_gb"]})
    good = [o for o in out if o["expert_bpw"] >= min_bpw]
    rest = [o for o in out if o["expert_bpw"] < min_bpw]
    key = lambda o: (-o["experts_kept"], -o["expert_bpw"])
    return sorted(good, key=key) + sorted(rest, key=key)

def tensor_type_file(recipe: Recipe) -> str:
    """Lines for llama-quantize --tensor-type-file."""
    return "\n".join(f"{GGUF_PATTERN[c]}={recipe.types[c]}" for c in GGUF_PATTERN) + "\n"

def quantize_command(recipe: Recipe, src: str, dst: str, imatrix: str) -> str:
    return (f"llama-quantize --allow-requantize --imatrix {imatrix} --tensor-type-file recipe.txt "
            f"--token-embedding-type {recipe.types['token_embd']} --output-tensor-type {recipe.types['output']} "
            f"{src} {dst} {recipe.types['routed_experts'].upper()}")
