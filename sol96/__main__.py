"""sol96 CLI.
  python -m sol96 ask "What does vines1vzrYbzLMRdu58ou5XTby4qAqVRLmqo36NKPTg hold?"
  python -m sol96 tool get_balance address=vines1vzrYbzLMRdu58ou5XTby4qAqVRLmqo36NKPTg
  python -m sol96 tools
Env: SOL96_BASE_URL (default http://127.0.0.1:8080/v1), SOL96_MODEL, SOL96_RPC (mainnet|devnet|URL)."""
import argparse, json, os, sys
from .rpc import Rpc
from .tools import SCHEMAS, run_tool
from .agent import ask

def main(argv=None):
    p = argparse.ArgumentParser(prog="sol96")
    p.add_argument("--rpc", default=os.environ.get("SOL96_RPC", "mainnet"))
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask"); a.add_argument("question")
    a.add_argument("--base-url", default=os.environ.get("SOL96_BASE_URL", "http://127.0.0.1:8080/v1"))
    a.add_argument("--model", default=os.environ.get("SOL96_MODEL", "dsv41-flash-fit96"))
    t = sub.add_parser("tool"); t.add_argument("name"); t.add_argument("kv", nargs="*", help="key=value")
    sub.add_parser("tools")
    ns = p.parse_args(argv)
    rpc = Rpc(ns.rpc)
    if ns.cmd == "tools":
        for s in SCHEMAS:
            print(f"{s['function']['name']:<26} {s['function']['description']}")
    elif ns.cmd == "tool":
        args = {}
        for kv in ns.kv:
            k, v = kv.split("=", 1)
            args[k] = int(v) if v.isdigit() else v
        print(json.dumps(run_tool(rpc, ns.name, args), indent=1))
    else:
        print(ask(ns.question, ns.base_url, ns.model, rpc))

if __name__ == "__main__":
    sys.exit(main())
