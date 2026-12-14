"""The Lean proof's constants must be the planner's constants."""
import re, shutil, subprocess
from fractions import Fraction
from pathlib import Path
import pytest
from fit96.planner import Recipe, Machine, plan, class_params, load_inventory, BPW, kv_bytes_per_token, kv_fixed_bytes

LEAN = Path(__file__).parent.parent / "proofs" / "Fit96" / "Recipe.lean"

def lean_defs():
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"^def (\w+)\s*:\s*Nat\s*:=\s*(\d+)", LEAN.read_text(), re.M)}

def test_constants_match_planner():
    d, inv, r, m = lean_defs(), load_inventory(), Recipe(), Machine()
    cp = class_params(inv, r)
    names = {"routedExpertsKept": "routed_experts", "attention": "attention", "sharedExperts": "shared_experts",
             "tokenEmbd": "token_embd", "output": "output", "engramProj": "engram_proj", "router": "router",
             "attentionAux": "attention_aux", "smallF32": "small_f32"}
    for lean, py in names.items():
        assert d[lean] == cp[py], lean
    assert set(names.values()) | set(r.on_disk) == set(cp), "every resident group must be in the Lean list"
    for t in ("iq2_xxs", "q6_k", "q8_0", "f32"):
        assert d[t] == int(BPW[t] * 16) and d[t] == BPW[t] * 16
    assert d["ctx"] == 131072
    assert d["kvBytesPerToken"] == kv_bytes_per_token(inv["config"], 2.0)
    assert d["kvWindowBytes"] == kv_fixed_bytes(inv["config"], 2.0)
    assert d["computeBufferBytes"] == m.compute_buffer_gb * 1e9
    assert d["engramHotBytes"] == m.engram_hot_gb * 1e9
    assert d["osReserveBytes"] == m.os_reserve_gb * 1e9

def test_lean_exact_total_equals_planner():
    exact = int(re.search(r"residentUnits groups fixedBytes = (\d+)", LEAN.read_text()).group(1))
    inv, r = load_inventory(), Recipe()
    w = sum(Fraction(p) * Fraction(BPW[r.types[c]]) / 8 for c, p in class_params(inv, r).items() if c not in r.on_disk)
    total = w + 3200 * 131072 + 5242880 + 4_000_000_000 + 2_000_000_000
    assert Fraction(exact, 128) == total
    assert round(float(total) / 1e9, 2) == plan()["resident_gb"]

@pytest.mark.skipif(shutil.which("lake") is None, reason="lake not installed")
def test_lean_builds_without_sorry():
    root = LEAN.parent.parent
    src = "".join(p.read_text() for p in root.rglob("*.lean") if ".lake" not in p.parts)
    assert "sorry" not in src and "native_decide" not in src and "admit" not in src
    subprocess.run(["lake", "build"], cwd=root, check=True)
