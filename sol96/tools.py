"""Tools the model can call. Chain reads are read-only; scaffolding only writes to a local folder."""
from __future__ import annotations
import os, re
from pathlib import Path
from .rpc import Rpc, SPL_TOKEN, TOKEN_2022

LAMPORTS = 1_000_000_000
B58 = re.compile(r"^[1-9A-HJ-NP-Za-km-z]{32,44}$")

def _addr(a: str) -> str:
    if not B58.match(a or ""):
        raise ValueError(f"not a base58 Solana address: {a!r}")
    return a

def get_balance(rpc: Rpc, address: str) -> dict:
    lam = rpc.call("getBalance", [_addr(address), {"commitment": "confirmed"}])["value"]
    return {"address": address, "lamports": lam, "sol": lam / LAMPORTS}

def get_token_accounts(rpc: Rpc, owner: str, limit: int = 25) -> dict:
    out = []
    for prog in (SPL_TOKEN, TOKEN_2022):
        res = rpc.call("getTokenAccountsByOwner", [_addr(owner), {"programId": prog}, {"encoding": "jsonParsed"}])
        for acc in res["value"]:
            info = acc["account"]["data"]["parsed"]["info"]
            amt = info["tokenAmount"]
            if float(amt.get("uiAmount") or 0) > 0:
                out.append({"account": acc["pubkey"], "mint": info["mint"], "amount": amt["uiAmountString"],
                            "program": "token-2022" if prog == TOKEN_2022 else "spl-token"})
    out.sort(key=lambda x: -float(x["amount"]))
    return {"owner": owner, "count": len(out), "accounts": out[:limit]}

def get_recent_transactions(rpc: Rpc, address: str, limit: int = 10) -> dict:
    sigs = rpc.call("getSignaturesForAddress", [_addr(address), {"limit": max(1, min(limit, 50))}])
    return {"address": address, "transactions": [
        {"signature": s["signature"], "slot": s["slot"], "block_time": s.get("blockTime"),
         "ok": s.get("err") is None, "memo": s.get("memo")} for s in sigs]}

def get_transaction(rpc: Rpc, signature: str) -> dict:
    tx = rpc.call("getTransaction", [signature, {"encoding": "jsonParsed", "maxSupportedTransactionVersion": 0}])
    if not tx:
        return {"signature": signature, "found": False}
    meta, msg = tx["meta"], tx["transaction"]["message"]
    return {"signature": signature, "found": True, "slot": tx["slot"], "fee_lamports": meta["fee"],
            "ok": meta.get("err") is None, "compute_units": meta.get("computeUnitsConsumed"),
            "programs": sorted({i.get("programId") for i in msg["instructions"]}),
            "log_tail": (meta.get("logMessages") or [])[-8:]}

def get_account_info(rpc: Rpc, address: str) -> dict:
    v = rpc.call("getAccountInfo", [_addr(address), {"encoding": "jsonParsed"}])["value"]
    if v is None:
        return {"address": address, "exists": False}
    data = v["data"]
    parsed = data.get("parsed") if isinstance(data, dict) else None
    return {"address": address, "exists": True, "owner": v["owner"], "lamports": v["lamports"],
            "executable": v["executable"], "space": v.get("space"),
            "parsed": parsed if parsed else None}

def get_program_accounts(rpc: Rpc, program_id: str, data_size: int | None = None,
                         memcmp_offset: int | None = None, memcmp_bytes: str | None = None, limit: int = 20) -> dict:
    """Public RPCs reject unfiltered scans of big programs, so a filter is required."""
    filters = []
    if data_size is not None:
        filters.append({"dataSize": int(data_size)})
    if memcmp_offset is not None and memcmp_bytes:
        filters.append({"memcmp": {"offset": int(memcmp_offset), "bytes": memcmp_bytes}})
    if not filters:
        raise ValueError("give data_size and/or memcmp_offset+memcmp_bytes (base58) to keep the scan small")
    res = rpc.call("getProgramAccounts", [_addr(program_id), {"encoding": "base64", "filters": filters,
                                                              "dataSlice": {"offset": 0, "length": 0}}])
    return {"program": program_id, "matched": len(res),
            "accounts": [{"pubkey": a["pubkey"], "lamports": a["account"]["lamports"]} for a in res[:limit]]}

def get_cluster_status(rpc: Rpc) -> dict:
    e = rpc.call("getEpochInfo")
    return {"rpc": rpc.url, "version": rpc.call("getVersion").get("solana-core"),
            "slot": e["absoluteSlot"], "epoch": e["epoch"], "block_height": e["blockHeight"]}

ANCHOR_LIB = '''use anchor_lang::prelude::*;

declare_id!("11111111111111111111111111111111"); // replaced by "anchor keys sync"

#[program]
pub mod {mod} {{
    use super::*;

    pub fn initialize(ctx: Context<Initialize>) -> Result<()> {{
        let state = &mut ctx.accounts.state;
        state.authority = ctx.accounts.authority.key();
        state.count = 0;
        state.bump = ctx.bumps.state;
        Ok(())
    }}

    pub fn increment(ctx: Context<Increment>) -> Result<()> {{
        let state = &mut ctx.accounts.state;
        state.count = state.count.checked_add(1).ok_or(ErrorCode::Overflow)?;
        Ok(())
    }}
}}

#[derive(Accounts)]
pub struct Initialize<'info> {{
    #[account(init, payer = authority, space = 8 + State::INIT_SPACE, seeds = [b"state", authority.key().as_ref()], bump)]
    pub state: Account<'info, State>,
    #[account(mut)]
    pub authority: Signer<'info>,
    pub system_program: Program<'info, System>,
}}

#[derive(Accounts)]
pub struct Increment<'info> {{
    #[account(mut, seeds = [b"state", authority.key().as_ref()], bump = state.bump, has_one = authority)]
    pub state: Account<'info, State>,
    pub authority: Signer<'info>,
}}

#[account]
#[derive(InitSpace)]
pub struct State {{
    pub authority: Pubkey,
    pub count: u64,
    pub bump: u8,
}}

#[error_code]
pub enum ErrorCode {{
    #[msg("counter overflow")]
    Overflow,
}}
'''

def scaffold_anchor_program(name: str, out_dir: str = "./programs-out") -> dict:
    """Write a minimal, checked Anchor program (PDA + has_one + checked math). Local files only."""
    if not re.match(r"^[a-z][a-z0-9_]{1,40}$", name):
        raise ValueError("name must be snake_case")
    base = Path(os.environ.get("SOL96_WORKDIR") or Path.cwd()).resolve()
    root = (base / out_dir / name).resolve()
    if base != root and base not in root.parents:
        raise ValueError(f"out_dir must stay inside {base} (set SOL96_WORKDIR to change it)")
    prog = root / "programs" / name / "src"
    prog.mkdir(parents=True, exist_ok=True)
    (prog / "lib.rs").write_text(ANCHOR_LIB.format(mod=name))
    (root / "programs" / name / "Cargo.toml").write_text(
        f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n\n[lib]\ncrate-type = ["cdylib", "lib"]\n\n'
        '[features]\ndefault = []\nidl-build = ["anchor-lang/idl-build"]\n\n[dependencies]\nanchor-lang = "0.31.1"\n')
    (root / "Anchor.toml").write_text(
        f'[toolchain]\n\n[programs.localnet]\n{name} = "11111111111111111111111111111111"\n\n'
        '[provider]\ncluster = "localnet"\nwallet = "~/.config/solana/id.json"\n')
    (root / "Cargo.toml").write_text('[workspace]\nmembers = ["programs/*"]\nresolver = "2"\n')
    files = [str(p.relative_to(root)) for p in sorted(root.rglob("*")) if p.is_file()]
    return {"path": str(root), "files": files, "next": "cd into it, run: anchor keys sync && anchor build && anchor test"}

REVIEW_RULES = [
    (r"AccountInfo<'info>", r"///\s*CHECK", "AccountInfo without a /// CHECK: comment explaining why it is safe"),
    (r"UncheckedAccount<'info>", r"///\s*CHECK", "UncheckedAccount without a /// CHECK: comment"),
]
LINE_RULES = [
    (r"init_if_needed", "init_if_needed: make sure re-initialisation cannot reset state (reinit attack)"),
    (r"\.unwrap\(\)", "unwrap() in program code aborts with an opaque error; return a typed error"),
    (r"[\w\]\)]\s*(\+|-|\*)=\s*[\w(]", "unchecked arithmetic; use checked_add / checked_sub / checked_mul"),
    (r"invoke_signed\(", "invoke_signed: confirm the seeds match a PDA this program owns and the target program id is checked"),
    (r"invoke\(", "raw invoke: verify the callee program id, or use a typed CPI context"),
    (r"close\s*=", "close = ...: fine in Anchor, but make sure no other instruction can revive the account in the same tx"),
    (r"remaining_accounts", "remaining_accounts are unchecked: validate owner, key and signer yourself"),
]

def review_anchor_program(path: str) -> dict:
    """Fast static review of Anchor / Rust source for common Solana footguns. Not a full audit."""
    p = Path(path)
    files = [p] if p.is_file() else sorted(p.rglob("*.rs"))
    findings = []
    for f in files:
        lines = f.read_text(errors="replace").splitlines()
        for i, line in enumerate(lines):
            for pat, need, msg in REVIEW_RULES:
                if re.search(pat, line) and not any(re.search(need, l) for l in lines[max(0, i - 3):i]):
                    findings.append({"file": str(f), "line": i + 1, "issue": msg, "code": line.strip()})
            for pat, msg in LINE_RULES:
                if msg and re.search(pat, line) and not line.strip().startswith("//"):
                    findings.append({"file": str(f), "line": i + 1, "issue": msg, "code": line.strip()})
        src = "\n".join(lines)
        if "#[derive(Accounts)]" in src and "Signer<'info>" not in src:
            findings.append({"file": str(f), "line": 0, "issue": "no Signer in any Accounts struct: who authorises state changes?", "code": ""})
        for m in re.finditer(r"#\[account\(mut[^\]]*\)\]\s*pub (\w+): Account<'info, (\w+)>", src):
            block = m.group(0)
            if not any(k in block for k in ("has_one", "constraint", "seeds")):
                ln = src[:m.start()].count("\n") + 1
                findings.append({"file": str(f), "line": ln, "issue": f"mutable account '{m.group(1)}' has no has_one / constraint / seeds check", "code": block.splitlines()[0]})
    return {"files": len(files), "findings": findings, "count": len(findings)}

def _schema(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}

S = {"type": "string"}; I = {"type": "integer"}
SCHEMAS = [
    _schema("get_balance", "SOL balance of an address.", {"address": S}, ["address"]),
    _schema("get_token_accounts", "Non-zero SPL and Token-2022 balances an owner holds.", {"owner": S, "limit": I}, ["owner"]),
    _schema("get_recent_transactions", "Latest transaction signatures for an address.", {"address": S, "limit": I}, ["address"]),
    _schema("get_transaction", "Decode one transaction: fee, success, compute units, programs, log tail.", {"signature": S}, ["signature"]),
    _schema("get_account_info", "Owner, lamports, executable flag and parsed data for an account.", {"address": S}, ["address"]),
    _schema("get_program_accounts", "Accounts owned by a program, filtered by data size and/or memcmp.",
            {"program_id": S, "data_size": I, "memcmp_offset": I, "memcmp_bytes": S, "limit": I}, ["program_id"]),
    _schema("get_cluster_status", "Current slot, epoch and node version of the RPC.", {}, []),
    _schema("scaffold_anchor_program", "Write a minimal secure Anchor program to a local folder.", {"name": S, "out_dir": S}, ["name"]),
    _schema("review_anchor_program", "Static review of a local Anchor/Rust file or folder for common bugs.", {"path": S}, ["path"]),
]
CHAIN = {"get_balance": get_balance, "get_token_accounts": get_token_accounts, "get_recent_transactions": get_recent_transactions,
         "get_transaction": get_transaction, "get_account_info": get_account_info,
         "get_program_accounts": get_program_accounts, "get_cluster_status": get_cluster_status}
LOCAL = {"scaffold_anchor_program": scaffold_anchor_program, "review_anchor_program": review_anchor_program}

def run_tool(rpc: Rpc, name: str, args: dict):
    if name in CHAIN:
        return CHAIN[name](rpc, **args)
    if name in LOCAL:
        return LOCAL[name](**args)
    raise ValueError(f"unknown tool {name}")
