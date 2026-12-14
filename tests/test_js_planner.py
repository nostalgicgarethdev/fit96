"""The site's JS calculator must give the same totals as the Python planner."""
import json, shutil, subprocess, filecmp
from pathlib import Path
import pytest
from fit96.planner import Recipe, Machine, plan, DATA

ROOT = Path(__file__).parent.parent
CASES = [
    dict(experts=192, expert_type="iq2_xxs", attn_type="q8_0", ram=96, ctx=131072, kv_type="f16", engram_in_ram=False),
    dict(experts=384, expert_type="iq2_xxs", attn_type="q8_0", ram=96, ctx=131072, kv_type="f16", engram_in_ram=False),
    dict(experts=160, expert_type="iq2_s", attn_type="q6_k", ram=96, ctx=262144, kv_type="q8_0", engram_in_ram=False),
    dict(experts=256, expert_type="q3_k", attn_type="q8_0", ram=128, ctx=1048576, kv_type="f16", engram_in_ram=False),
    dict(experts=384, expert_type="mxfp4", attn_type="q8_0", ram=512, ctx=32768, kv_type="f16", engram_in_ram=True),
    dict(experts=96, expert_type="iq1_m", attn_type="q4_k", ram=64, ctx=65536, kv_type="f16", engram_in_ram=False),
]

def py(c):
    r = Recipe(experts_kept=c["experts"])
    r.types = dict(r.types, routed_experts=c["expert_type"], attention=c["attn_type"], shared_experts=c["attn_type"])
    if c["engram_in_ram"]:
        r.on_disk = ()
    return plan(r, Machine(total_gb=c["ram"]), c["ctx"], c["kv_type"])

def test_site_data_is_planner_data():
    assert filecmp.cmp(DATA, ROOT / "web" / "data.json", shallow=False)

@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_matches_python():
    out = json.loads(subprocess.run(["node", str(ROOT / "tests" / "js_check.mjs"), json.dumps(CASES)],
                                    capture_output=True, text=True, check=True).stdout)
    for c, j in zip(CASES, out):
        p = py(c)
        assert abs(j["resident_bytes"] - p["resident_bytes"]) < 1.0, c
        assert j["fits"] == p["fits"], c
        assert round(j["gguf_file_gb"], 2) == p["gguf_file_gb"], c
        assert round(j["kv_gb"], 2) == p["kv_gb"], c
