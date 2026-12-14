"""Agent loop against any OpenAI-compatible server (llama-server, mlx_lm.server, vLLM...).
Tool calls in one model turn run in parallel, which is what V4.1-Flash-1214 is tuned for."""
from __future__ import annotations
import json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from .rpc import Rpc
from .tools import SCHEMAS, run_tool

SYSTEM = ("You are sol96, a Solana engineer running fully local. You can read mainnet/devnet through tools, "
          "scaffold Anchor programs and review Rust code. You cannot sign or send transactions and must never ask "
          "for private keys or seed phrases. When several independent lookups are needed, call the tools in parallel "
          "in a single turn. Answer in plain English and cite the numbers the tools returned.")

def chat(base_url: str, payload: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + os.environ.get("SOL96_API_KEY", "local")})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def run_calls(rpc: Rpc, calls: list[dict], workers: int = 8) -> list[dict]:
    def one(c):
        t0 = time.time()
        try:
            args = json.loads(c["function"].get("arguments") or "{}")
            out = {"ok": True, "result": run_tool(rpc, c["function"]["name"], args)}
        except Exception as e:  # tool errors go back to the model, not up the stack
            out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        out["ms"] = int((time.time() - t0) * 1000)
        return {"role": "tool", "tool_call_id": c["id"], "content": json.dumps(out)[:20000]}
    with ThreadPoolExecutor(max(1, min(workers, len(calls)))) as ex:
        return list(ex.map(one, calls))

def ask(question: str, base_url: str = "http://127.0.0.1:8080/v1", model: str = "dsv41-flash-fit96",
        rpc: Rpc | None = None, max_turns: int = 8, verbose: bool = True) -> str:
    rpc = rpc or Rpc()
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    for _ in range(max_turns):
        resp = chat(base_url, {"model": model, "messages": msgs, "tools": SCHEMAS, "tool_choice": "auto",
                               "parallel_tool_calls": True, "temperature": 1.0, "top_p": 1.0})
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        msgs.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
        if not calls:
            return msg.get("content") or ""
        if verbose:
            print(f"[sol96] {len(calls)} tool call(s) in parallel: " + ", ".join(c['function']['name'] for c in calls))
        msgs.extend(run_calls(rpc, calls))
    return "(stopped: too many tool turns)"
