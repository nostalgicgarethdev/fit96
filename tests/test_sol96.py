import json, threading, pytest
from sol96.rpc import Rpc, RpcError
from sol96.tools import review_anchor_program, scaffold_anchor_program, run_tool
from sol96.agent import ask, run_calls
from sol96.mock_server import serve

class FakeRpc(Rpc):
    def __init__(self): self.url = "fake"; self.calls = []
    def call(self, method, params=None):
        self.calls.append(method)
        if method == "getBalance": return {"value": 2_500_000_000}
        if method == "getSignaturesForAddress": return [{"signature": "s", "slot": 1, "blockTime": 0, "err": None}]
        if method == "getEpochInfo": return {"absoluteSlot": 10, "epoch": 2, "blockHeight": 9}
        if method == "getVersion": return {"solana-core": "x"}
        raise AssertionError(method)

ADDR = "vines1vzrYbzLMRdu58ou5XTby4qAqVRLmqo36NKPTg"

def test_write_methods_refused():
    with pytest.raises(RpcError):
        Rpc("mainnet").call("sendTransaction", ["AAAA"])

def test_bad_address_rejected():
    with pytest.raises(ValueError):
        run_tool(FakeRpc(), "get_balance", {"address": "not-an-address"})

def test_parallel_calls_errors_stay_local():
    calls = [{"id": "1", "function": {"name": "get_balance", "arguments": json.dumps({"address": ADDR})}},
             {"id": "2", "function": {"name": "nope", "arguments": "{}"}}]
    out = run_calls(FakeRpc(), calls)
    assert json.loads(out[0]["content"])["result"]["sol"] == 2.5
    assert json.loads(out[1]["content"])["ok"] is False

def test_agent_loop_with_mock_model():
    srv = serve(0); port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    rpc = FakeRpc()
    ans = ask(f"what does {ADDR} hold?", f"http://127.0.0.1:{port}/v1", rpc=rpc, verbose=False)
    srv.shutdown()
    assert "2.5000 SOL" in ans and "slot 10" in ans
    assert rpc.calls.count("getBalance") == 1

def test_scaffold_is_clean_under_review(tmp_path, monkeypatch):
    monkeypatch.setenv("SOL96_WORKDIR", str(tmp_path))
    r = scaffold_anchor_program("counter", str(tmp_path))
    assert "programs/counter/src/lib.rs" in r["files"]
    assert review_anchor_program(r["path"])["count"] == 0

def test_review_catches_footguns(tmp_path):
    src = tmp_path / "bad.rs"
    src.write_text('''#[derive(Accounts)]
pub struct Bad<'info> {
    #[account(mut)]
    pub vault: Account<'info, Vault>,
    pub anyone: AccountInfo<'info>,
}
fn f(v: &mut Vault, x: u64) { v.amount += x; let y = g().unwrap(); }
''')
    issues = " ".join(f["issue"] for f in review_anchor_program(str(src))["findings"])
    for needle in ("CHECK", "unchecked arithmetic", "unwrap", "no Signer", "has_one"):
        assert needle in issues


def test_scaffold_refuses_to_leave_the_work_dir(tmp_path, monkeypatch):
    import pytest
    monkeypatch.setenv("SOL96_WORKDIR", str(tmp_path))
    for bad in ("../escape", "/tmp/elsewhere-fit96", str(tmp_path.parent)):
        with pytest.raises(ValueError):
            scaffold_anchor_program("counter", bad)
    assert not (tmp_path.parent / "escape").exists()
    assert scaffold_anchor_program("counter", "sub")["path"].startswith(str(tmp_path))


def test_rpc_refuses_every_write_method():
    import pytest
    from sol96.rpc import Rpc, RpcError
    for m in ("sendTransaction", "simulateTransaction", "requestAirdrop", "sendRawTransaction", "signTransaction"):
        with pytest.raises(RpcError):
            Rpc("http://127.0.0.1:9").call(m, [])
