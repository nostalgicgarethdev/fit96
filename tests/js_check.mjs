// node tests/js_check.mjs '<json cases>' -> prints JSON results from web/planner.js
import { readFileSync } from "node:fs";
import { plan, defaultRecipe, defaultMachine } from "../web/planner.js";
const inv = JSON.parse(readFileSync(new URL("../web/data.json", import.meta.url)));
const cases = JSON.parse(process.argv[2]);
const out = cases.map(c => {
  const r = defaultRecipe(); r.experts_kept = c.experts; r.types.routed_experts = c.expert_type;
  r.types.attention = c.attn_type; r.types.shared_experts = c.attn_type; if (c.engram_in_ram) r.on_disk = [];
  const m = defaultMachine(); m.total_gb = c.ram;
  const p = plan(inv, r, m, c.ctx, c.kv_type);
  return { resident_bytes: p.resident_bytes, fits: p.fits, gguf_file_gb: p.gguf_file_gb, kv_gb: p.kv_gb };
});
console.log(JSON.stringify(out));
