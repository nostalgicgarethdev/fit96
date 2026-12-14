"""A stand-in OpenAI-compatible server for testing the agent without the 96 GB model.
Turn 1: emits parallel tool calls for any base58 address in the prompt. Turn 2: summarises tool output."""
from __future__ import annotations
import json, re, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

B58 = re.compile(r"\b[1-9A-HJ-NP-Za-km-z]{32,44}\b")

def respond(messages: list[dict]) -> dict:
    tool_msgs = [m for m in messages if m["role"] == "tool"]
    if not tool_msgs:
        user = next(m["content"] for m in messages if m["role"] == "user")
        calls = [{"id": "c0", "type": "function", "function": {"name": "get_cluster_status", "arguments": "{}"}}]
        for i, a in enumerate(B58.findall(user)[:3]):
            calls += [{"id": f"b{i}", "type": "function", "function": {"name": "get_balance", "arguments": json.dumps({"address": a})}},
                      {"id": f"t{i}", "type": "function", "function": {"name": "get_recent_transactions", "arguments": json.dumps({"address": a, "limit": 3})}}]
        return {"role": "assistant", "content": None, "tool_calls": calls}
    lines = []
    for m in tool_msgs:
        d = json.loads(m["content"])
        r = d.get("result", {})
        if "sol" in r:
            lines.append(f"{r['address']} holds {r['sol']:.4f} SOL.")
        elif "slot" in r and "epoch" in r:
            lines.append(f"RPC is at slot {r['slot']} (epoch {r['epoch']}).")
        elif "transactions" in r:
            lines.append(f"{r['address']} has {len(r['transactions'])} recent txs shown.")
        elif not d.get("ok"):
            lines.append("tool error: " + d.get("error", ""))
    return {"role": "assistant", "content": "[mock model] " + " ".join(lines)}

class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        out = json.dumps({"id": "mock", "object": "chat.completion", "model": body.get("model"),
                          "choices": [{"index": 0, "message": respond(body["messages"]), "finish_reason": "stop"}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
    def log_message(self, *a):
        pass

def serve(port: int = 8089) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", port), H)

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8089
    print(f"mock OpenAI server on http://127.0.0.1:{port}/v1"); serve(port).serve_forever()
