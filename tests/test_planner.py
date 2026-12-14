from fit96.planner import (Recipe, Machine, plan, search, load_inventory, kv_bytes_per_token,
                           tensor_type_file, BPW, active_params)
from fit96.cli import main

INV = load_inventory()

def test_inventory_matches_hf_param_count():
    # Hugging Face reports 763,205,315,794 params for this repo (safetensors metadata)
    assert sum(v["params"] for v in INV["classes"].values()) == 763_205_315_794
    assert INV["classes"]["routed_experts"]["params"] == 40 * 384 * 3 * 2304 * 5120
    assert INV["classes"]["engram_tables"]["params"] == (384006168 + 384016682) * 256

def test_kv_per_token_from_reference_code():
    # layers 2,8,14 compress 2:1, layer 20 1:1; latent 512, index key 128; f16
    assert kv_bytes_per_token(INV["config"], 2.0) == (3 * 0.5 + 1) * (512 + 128) * 2

def test_default_recipe_fits_96gb_with_headroom():
    p = plan()
    assert p["fits"] and p["resident_gb"] < 88 and p["headroom_gb"] > 0
    assert 69 < [r for r in p["rows"] if r["class"] == "routed_experts"][0]["gb"] < 71

def test_unpruned_does_not_fit():
    r = Recipe(experts_kept=384)
    assert not plan(r)["fits"]

def test_engram_in_ram_does_not_fit():
    r = Recipe(); r.on_disk = ()
    assert not plan(r)["fits"]

def test_more_ram_fits_more_experts():
    assert search(Machine(total_gb=128))[0]["experts_kept"] > search(Machine(total_gb=96))[0]["experts_kept"]

def test_search_respects_min_bpw_first():
    best = search()[0]
    assert best["expert_bpw"] >= 2.0 and best["experts_kept"] == 192

def test_bpw_monotonic():
    for a, b in [("iq1_s", "iq2_xxs"), ("iq2_xxs", "q2_k"), ("q4_k", "q8_0")]:
        assert BPW[a] < BPW[b]

def test_active_params_about_16b():
    assert 15e9 < active_params(INV, Recipe()) < 17e9

def test_tensor_type_file():
    txt = tensor_type_file(Recipe())
    assert "ffn_(gate|up|down)_exps=iq2_xxs" in txt and "per_layer_token_embd=q8_0" in txt
    assert " " not in txt.strip().replace("\n", "")

def test_cli_exit_codes(capsys):
    assert main(["plan"]) == 0
    assert main(["plan", "--experts", "384"]) == 1
