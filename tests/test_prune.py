import numpy as np, pytest
gguf = pytest.importorskip("gguf")
from gguf import GGUFWriter, GGUFReader, GGMLQuantizationType
from fit96.prune import keep_map, prune_model, prune_imatrix

N_EXP, COLS, ROWS = 8, 32, 4

def _model(path):
    w = GGUFWriter(str(path), "deepseek41")
    w.add_uint32("deepseek41.expert_count", N_EXP)
    w.add_uint32("deepseek41.expert_used_count", 2)
    for i in range(2):
        for p in ("gate", "up"):
            arr = np.stack([np.full((ROWS, COLS), e, dtype=np.float32) for e in range(N_EXP)])
            w.add_tensor(f"blk.{i}.ffn_{p}_exps.weight", arr)
        # quantized Q8_0 down experts, raw bytes: 34 bytes per 32-value block
        q = np.stack([np.full((ROWS, 34), e, dtype=np.uint8) for e in range(N_EXP)])
        w.add_tensor(f"blk.{i}.ffn_down_exps.weight", q, raw_dtype=GGMLQuantizationType.Q8_0)
        w.add_tensor(f"blk.{i}.ffn_gate_inp.weight", np.arange(N_EXP * COLS, dtype=np.float32).reshape(N_EXP, COLS))
        w.add_tensor(f"blk.{i}.exp_probs_b.bias", np.arange(N_EXP, dtype=np.float32))
        w.add_tensor(f"blk.{i}.attn_kv.weight", np.ones((ROWS, COLS), dtype=np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def _imatrix(path):
    w = GGUFWriter(str(path), "imatrix")
    w.kv_data[0].pop("general.architecture", None)
    w.add_string("general.type", "imatrix")
    counts = np.array([5, 100, 1, 50, 0, 70, 3, 9], dtype=np.float32)
    for i in range(2):
        for p in ("gate", "up", "down"):
            w.add_tensor(f"blk.{i}.ffn_{p}_exps.weight.in_sum2", np.ones((N_EXP, COLS), dtype=np.float32))
            w.add_tensor(f"blk.{i}.ffn_{p}_exps.weight.counts", counts.reshape(N_EXP, 1))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

def test_prune_roundtrip(tmp_path):
    m, im = tmp_path / "m.gguf", tmp_path / "im.gguf"
    _model(m); _imatrix(im)
    km = keep_map(str(im), 3)
    assert list(km[0]) == [1, 3, 5]          # top-3 by counts: 100, 70, 50
    prune_model(str(m), str(tmp_path / "p.gguf"), km)
    r = GGUFReader(str(tmp_path / "p.gguf"))
    assert r.fields["deepseek41.expert_count"].contents() == 3
    t = {x.name: x for x in r.tensors}
    g = np.asarray(t["blk.0.ffn_gate_exps.weight"].data)
    assert g.shape[0] == 3 and [g[i, 0, 0] for i in range(3)] == [1, 3, 5]
    q = np.asarray(t["blk.1.ffn_down_exps.weight"].data)
    assert q.shape[0] == 3 and q[2].flat[0] == 5
    assert list(np.asarray(t["blk.0.exp_probs_b.bias"].data)) == [1, 3, 5]
    assert np.asarray(t["blk.0.ffn_gate_inp.weight"].data).shape == (3, COLS)
    assert np.asarray(t["blk.0.attn_kv.weight"].data).shape == (ROWS, COLS)
    prune_imatrix(str(im), str(tmp_path / "pi.gguf"), km)
    ri = {x.name: x for x in GGUFReader(str(tmp_path / "pi.gguf")).tensors}
    assert np.asarray(ri["blk.0.ffn_down_exps.weight.counts"].data).size == 3


def test_prune_mxfp4_experts_and_vision_bias(tmp_path):
    """The converter writes experts as MXFP4 (17-byte blocks of 32); the router also has a _vl bias."""
    m, im = tmp_path / "m.gguf", tmp_path / "im.gguf"
    w = GGUFWriter(str(m), "deepseek41")
    w.add_uint32("deepseek41.expert_count", N_EXP)
    for p in ("gate", "up", "down"):
        q = np.stack([np.full((ROWS, 17 * 2), e, dtype=np.uint8) for e in range(N_EXP)])  # 64 values per row
        w.add_tensor(f"blk.0.ffn_{p}_exps.weight", q, raw_dtype=GGMLQuantizationType.MXFP4)
    w.add_tensor("blk.0.ffn_gate_inp.weight", np.arange(N_EXP * COLS, dtype=np.float32).reshape(N_EXP, COLS))
    w.add_tensor("blk.0.exp_probs_b.bias", np.arange(N_EXP, dtype=np.float32))
    w.add_tensor("blk.0.exp_probs_b_vl.bias", np.arange(N_EXP, dtype=np.float32) * 10)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    iw = GGUFWriter(str(im), "imatrix"); iw.kv_data[0].pop("general.architecture", None)
    iw.add_string("general.type", "imatrix")
    iw.add_tensor("blk.0.ffn_down_exps.weight.counts", np.array([5, 100, 1, 50, 0, 70, 3, 9], dtype=np.float32).reshape(N_EXP, 1))
    iw.write_header_to_file(); iw.write_kv_data_to_file(); iw.write_tensors_to_file(); iw.close()
    km = keep_map(str(im), 4)
    prune_model(str(m), str(tmp_path / "p.gguf"), km)
    r = GGUFReader(str(tmp_path / "p.gguf"))
    assert r.fields["deepseek41.expert_count"].contents() == 4
    t = {x.name: x for x in r.tensors}
    for p in ("gate", "up", "down"):
        x = t[f"blk.0.ffn_{p}_exps.weight"]
        assert x.tensor_type == GGMLQuantizationType.MXFP4
        d = np.asarray(x.data)
        assert d.shape[0] == 4 and [int(d[i, 0, 0]) for i in range(4)] == [1, 3, 5, 7]
    assert list(np.asarray(t["blk.0.exp_probs_b_vl.bias"].data)) == [10, 30, 50, 70]
    assert list(np.asarray(t["blk.0.exp_probs_b.bias"].data)) == [1, 3, 5, 7]
