"""Router-usage expert pruning for llama.cpp GGUFs (REAP-style "drop the experts nobody calls").

Reads per-expert call counts from a llama.cpp imatrix GGUF (blk.N.ffn_down_exps.weight.counts,
shape [n_expert]) and keeps the top-K experts in every MoE layer. It slices, byte-exact:
  blk.N.ffn_{gate,up,down}_exps.weight   (expert axis is outermost, works for any quant type)
  blk.N.ffn_gate_inp.weight              (router rows)
  blk.N.exp_probs_b*.bias                (router bias, incl. the vision bias)
and rewrites <arch>.expert_count. It also writes a matching pruned imatrix so llama-quantize
still lines up. Needs: pip install gguf numpy

  python -m fit96.prune --model in.gguf --imatrix imatrix.gguf --keep 192 \
      --out pruned.gguf --out-imatrix imatrix-pruned.gguf
"""
from __future__ import annotations
import argparse, re
import numpy as np

EXP_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
ROUTER_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_inp\.weight|exp_probs_b[\w]*\.bias)$")

def keep_map(imatrix_path: str, keep: int) -> dict[int, np.ndarray]:
    from gguf import GGUFReader
    r = GGUFReader(imatrix_path)
    out = {}
    for t in r.tensors:
        m = re.match(r"^blk\.(\d+)\.ffn_down_exps\.weight\.counts$", t.name)
        if m:
            counts = np.asarray(t.data, dtype=np.float64).reshape(-1)
            if keep > counts.size:
                raise ValueError(f"keep={keep} > n_expert={counts.size}")
            top = np.argsort(-counts, kind="stable")[:keep]
            out[int(m.group(1))] = np.sort(top)
    if not out:
        raise ValueError("no blk.N.ffn_down_exps.weight.counts in imatrix (old .dat format? re-run llama-imatrix)")
    return out

def _copy_kv(reader, writer, arch: str, overrides: dict):
    from gguf import GGUFValueType
    for field in reader.fields.values():
        if field.name.startswith("GGUF.") or field.name == "general.architecture":
            continue
        vtype = field.types[0]
        val = overrides.get(field.name, field.contents())
        if vtype == GGUFValueType.ARRAY:
            writer.add_key_value(field.name, val, vtype, sub_type=field.types[-1])
        else:
            writer.add_key_value(field.name, val, vtype)

def _arch(reader) -> str:
    f = reader.fields.get("general.architecture")
    return f.contents() if f else ""

def prune_model(src: str, dst: str, km: dict[int, np.ndarray]) -> int:
    from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType
    r = GGUFReader(src)
    arch = _arch(r)
    keep = len(next(iter(km.values())))
    w = GGUFWriter(dst, arch)
    _copy_kv(r, w, arch, {f"{arch}.expert_count": keep})
    n = 0
    for t in r.tensors:
        data = t.data
        m = EXP_RE.match(t.name) or ROUTER_RE.match(t.name)
        if m and int(m.group(1)) in km:
            data = np.ascontiguousarray(data[km[int(m.group(1))]])  # expert axis is axis 0 in numpy order
            n += 1
        qt = GGMLQuantizationType(t.tensor_type)
        if qt in (GGMLQuantizationType.F32, GGMLQuantizationType.F16):
            w.add_tensor(t.name, np.asarray(data))
        else:
            w.add_tensor(t.name, np.asarray(data), raw_dtype=qt)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return n

def prune_imatrix(src: str, dst: str, km: dict[int, np.ndarray]) -> int:
    from gguf import GGUFReader, GGUFWriter
    r = GGUFReader(src)
    w = GGUFWriter(dst, arch=None) if False else GGUFWriter(dst, "imatrix")
    # imatrix files carry general.type=imatrix and no architecture; drop the dummy one we just set
    w.kv_data[0].pop("general.architecture", None)
    _copy_kv(r, w, "", {})
    n = 0
    for t in r.tensors:
        data = np.asarray(t.data)
        m = re.match(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight\.(in_sum2|in_sum|counts)$", t.name)
        if m and int(m.group(1)) in km:
            data = np.ascontiguousarray(data[km[int(m.group(1))]]) if data.ndim > 1 else data
            n += 1
        w.add_tensor(t.name, data)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return n

def main(argv=None):
    p = argparse.ArgumentParser(prog="fit96-prune")
    p.add_argument("--model", required=True); p.add_argument("--imatrix", required=True)
    p.add_argument("--keep", type=int, default=192); p.add_argument("--out", required=True)
    p.add_argument("--out-imatrix")
    a = p.parse_args(argv)
    km = keep_map(a.imatrix, a.keep)
    print(f"keeping {a.keep} experts in {len(km)} layers")
    print(f"pruned {prune_model(a.model, a.out, km)} tensors -> {a.out}")
    if a.out_imatrix:
        print(f"pruned {prune_imatrix(a.imatrix, a.out_imatrix, km)} imatrix tensors -> {a.out_imatrix}")

if __name__ == "__main__":
    main()
