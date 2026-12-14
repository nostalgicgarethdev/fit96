"""fit96 command line. Examples:
  fit96 plan                      # default 96 GB recipe
  fit96 plan --experts 384 --expert-type iq2_xxs   # see why the unpruned model does not fit
  fit96 search --ram 96 --ctx 131072
  fit96 recipe --out recipe.txt   # tensor-type file + quantize command
"""
from __future__ import annotations
import argparse, json, sys
from .planner import Recipe, Machine, plan, search, tensor_type_file, quantize_command, BPW

def _recipe(a) -> Recipe:
    r = Recipe(experts_kept=a.experts)
    r.types = dict(r.types, routed_experts=a.expert_type, attention=a.attn_type, shared_experts=a.attn_type)
    if a.engram_in_ram:
        r.on_disk = ()
    return r

def _machine(a) -> Machine:
    return Machine(total_gb=a.ram, os_reserve_gb=a.os_reserve, compute_buffer_gb=a.compute_buffer)

def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fit96", description="Fit DeepSeek-V4.1-Flash-1214 into a RAM budget.")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "search", "recipe"):
        s = sub.add_parser(name)
        s.add_argument("--ram", type=float, default=96.0)
        s.add_argument("--os-reserve", type=float, default=8.0)
        s.add_argument("--compute-buffer", type=float, default=4.0)
        s.add_argument("--ctx", type=int, default=131072)
        s.add_argument("--experts", type=int, default=192)
        s.add_argument("--expert-type", default="iq2_xxs", choices=sorted(BPW))
        s.add_argument("--attn-type", default="q8_0", choices=sorted(BPW))
        s.add_argument("--engram-in-ram", action="store_true", help="count Engram tables as resident (they will not fit)")
        s.add_argument("--json", action="store_true")
        if name == "recipe":
            s.add_argument("--out", default="recipe.txt")
    a = p.parse_args(argv)
    if a.cmd == "search":
        res = search(_machine(a), a.ctx)
        if a.json:
            print(json.dumps(res, indent=1)); return 0
        print(f"{'kept':>5} {'experts':>8} {'bpw':>6} {'resident':>9} {'headroom':>9} {'gguf':>7}")
        for o in res[:15]:
            print(f"{o['experts_kept']:>5} {o['expert_type']:>8} {o['expert_bpw']:>6} {o['resident_gb']:>8}G {o['headroom_gb']:>8}G {o['gguf_file_gb']:>6}G")
        return 0
    r = _recipe(a)
    res = plan(r, _machine(a), a.ctx)
    if a.cmd == "recipe":
        open(a.out, "w").write(tensor_type_file(r))
        print(f"wrote {a.out}")
        print(quantize_command(r, "dsv41-flash-pruned.gguf", "dsv41-flash-fit96.gguf", "imatrix-pruned.gguf"))
        return 0 if res["fits"] else 1
    if a.json:
        print(json.dumps(res, indent=1)); return 0
    print(f"DeepSeek-V4.1-Flash-1214 | {r.experts_kept}/384 experts | ctx {a.ctx:,} | RAM {a.ram:g} GB")
    print(f"{'class':<16}{'params(B)':>11}{'type':>9}{'GB':>9}  where")
    for row in res["rows"]:
        print(f"{row['class']:<16}{row['params_b']:>11}{row['type']:>9}{row['gb']:>9}  {row['where']}")
    print(f"weights in RAM      {res['weights_ram_gb']:>8} GB")
    print(f"weights on SSD      {res['weights_disk_gb']:>8} GB  (mmap, ~{res['engram_read_bytes_per_token']/1024:.1f} KB read per token)")
    print(f"KV cache            {res['kv_gb']:>8} GB  ({res['kv_bytes_per_token']:.0f} B/token)")
    print(f"compute + hot pages {res['compute_buffer_gb'] + res['engram_hot_gb']:>8} GB")
    print(f"RESIDENT            {res['resident_gb']:>8} GB of {res['usable_gb']:g} usable -> headroom {res['headroom_gb']} GB")
    print("FITS" if res["fits"] else "DOES NOT FIT")
    return 0 if res["fits"] else 1

if __name__ == "__main__":
    sys.exit(main())
