"""Tiny read-only Solana JSON-RPC client (stdlib only). Write methods are refused outright."""
from __future__ import annotations
import json, os, urllib.request

CLUSTERS = {
    "mainnet": "https://api.mainnet-beta.solana.com",
    "devnet": "https://api.devnet.solana.com",
    "testnet": "https://api.testnet.solana.com",
}
READ_ONLY = {
    "getBalance", "getAccountInfo", "getMultipleAccounts", "getTokenAccountsByOwner", "getTokenAccountBalance",
    "getTokenSupply", "getTokenLargestAccounts", "getSignaturesForAddress", "getTransaction", "getProgramAccounts",
    "getSlot", "getBlockHeight", "getEpochInfo", "getVersion", "getHealth", "getLatestBlockhash",
    "getMinimumBalanceForRentExemption", "getRecentPrioritizationFees",
}
SPL_TOKEN = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
TOKEN_2022 = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"

class RpcError(RuntimeError):
    pass

class Rpc:
    def __init__(self, cluster: str | None = None, timeout: float = 30.0):
        c = cluster or os.environ.get("SOL96_RPC", "mainnet")
        self.url = CLUSTERS.get(c, c)
        self.timeout = timeout

    def call(self, method: str, params: list | None = None):
        if method not in READ_ONLY:
            raise RpcError(f"{method} is not on the read-only allowlist; sol96 never signs or sends transactions")
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or []}).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json", "User-Agent": "sol96"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.load(r)
        if "error" in out:
            raise RpcError(out["error"].get("message", str(out["error"])))
        return out["result"]
