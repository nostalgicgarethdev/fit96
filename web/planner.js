// Port of fit96/planner.py. Same constants, same formulas. tests/test_js_planner.py checks they agree.
export const GB = 1e9;
export const BPW = {
  f32: 32.0, f16: 16.0, bf16: 16.0,
  q8_0: 8.5, q6_k: 6.5625, q5_k: 5.5, q4_k: 4.5, q4_0: 4.5, mxfp4: 4.25,
  iq4_xs: 4.25, q3_k: 3.4375, iq3_xxs: 3.0625, q2_k: 2.625, iq2_s: 2.5,
  iq2_xs: 2.3125, iq2_xxs: 2.0625, iq1_m: 1.75, iq1_s: 1.5625,
};
export function defaultRecipe() {
  return {
    experts_kept: 192,
    types: { routed_experts: "iq2_xxs", shared_experts: "q8_0", attention: "q8_0", attention_aux: "q8_0",
      engram_tables: "q8_0", engram_proj: "q8_0", token_embd: "q8_0", output: "q6_k", router: "f32", small_f32: "f32" },
    on_disk: ["engram_tables"], include_mtp: false, include_vision: false,
  };
}
export function defaultMachine() {
  return { total_gb: 96.0, os_reserve_gb: 8.0, compute_buffer_gb: 4.0, engram_hot_gb: 2.0 };
}
export function kvBytesPerToken(cfg, kvBytes = 2.0) {
  let total = 0.0;
  for (const layer of cfg.kv_source_layer_ids) {
    const r = cfg.compress_ratios[layer] || 1;
    total += cfg.head_dim / r;
    if (cfg.index_source_layer_ids.includes(layer)) total += cfg.index_head_dim / r;
  }
  return total * kvBytes;
}
export function kvFixedBytes(cfg, kvBytes = 2.0) {
  return cfg.num_hidden_layers * cfg.sliding_window * cfg.head_dim * kvBytes;
}
export function engramBytesPerToken(cfg, bpw) {
  const rows = cfg.engram_layer_ids.length * (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads;
  return rows * cfg.engram_head_dim * bpw / 8;
}
export function classParams(inv, recipe) {
  const cls = {};
  for (const [k, v] of Object.entries(inv.classes)) if (k !== "scales") cls[k] = v.params;
  if (!recipe.include_mtp) delete cls.mtp;
  if (!recipe.include_vision) delete cls.vision;
  const n = inv.config.n_routed_experts;
  // Python: params * kept // n  (exact integer floor; values are < 2^53 so Number math is exact here)
  cls.routed_experts = Math.floor(cls.routed_experts * recipe.experts_kept / n);
  return cls;
}
export function plan(inv, recipe = defaultRecipe(), machine = defaultMachine(), ctx = 131072, kvType = "f16") {
  const cfg = inv.config;
  const rows = []; let ram = 0, disk = 0;
  for (const [c, p] of Object.entries(classParams(inv, recipe))) {
    const t = recipe.types[c] || "q8_0";
    const gb = p * BPW[t] / 8 / GB;
    const where = recipe.on_disk.includes(c) ? "disk" : "ram";
    rows.push({ class: c, params_b: p / 1e9, type: t, gb, where });
    if (where === "ram") ram += gb; else disk += gb;
  }
  const kvb = BPW[kvType] / 8;
  const kv = (kvBytesPerToken(cfg, kvb) * ctx + kvFixedBytes(cfg, kvb)) / GB;
  const hot = recipe.on_disk.length ? machine.engram_hot_gb : 0.0;
  const resident = ram + kv + machine.compute_buffer_gb + hot;
  const usable = machine.total_gb - machine.os_reserve_gb;
  return {
    rows: rows.sort((a, b) => b.gb - a.gb), weights_ram_gb: ram, weights_disk_gb: disk, gguf_file_gb: ram + disk,
    kv_gb: kv, kv_bytes_per_token: kvBytesPerToken(cfg, kvb), compute_buffer_gb: machine.compute_buffer_gb,
    engram_hot_gb: hot, resident_gb: resident, resident_bytes: resident * GB, usable_gb: usable,
    headroom_gb: usable - resident, fits: resident <= usable,
    engram_read_bytes_per_token: engramBytesPerToken(cfg, BPW[recipe.types.engram_tables]),
  };
}
