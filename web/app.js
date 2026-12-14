import { plan, defaultRecipe, defaultMachine, BPW } from "./planner.js";

// ---------- loader ----------
const loader = document.getElementById("loader");
const hideLoader = () => setTimeout(() => loader.classList.add("done"), 650);
if (document.readyState === "complete") hideLoader(); else addEventListener("load", hideLoader);

// ---------- tabs ----------
const tabs = [...document.querySelectorAll(".tabs button")];
function show(id) {
  if (!document.getElementById(id)) id = "overview";
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("on", p.id === id));
  tabs.forEach(t => { const on = t.dataset.tab === id; t.classList.toggle("on", on); t.setAttribute("aria-selected", on);
    if (on) t.scrollIntoView({ block: "nearest", inline: "center", behavior: "smooth" }); });
  if (location.hash !== "#" + id) history.replaceState(null, "", "#" + id);
  scrollTo({ top: 0, behavior: "instant" in window ? "instant" : "auto" });
}
document.addEventListener("click", e => {
  const el = e.target.closest("[data-tab]");
  if (el) { e.preventDefault(); show(el.dataset.tab); }
});
addEventListener("hashchange", () => show(location.hash.slice(1)));
show(location.hash.slice(1) || "overview");

// ---------- custom cursor (fine pointers only) ----------
if (matchMedia("(pointer:fine)").matches) {
  document.body.classList.add("fine");
  const ring = document.getElementById("cursor"), dot = document.getElementById("cursor-dot");
  let x = innerWidth / 2, y = innerHeight / 2, rx = x, ry = y;
  addEventListener("pointermove", e => { x = e.clientX; y = e.clientY; dot.style.transform = "translate(" + x + "px," + y + "px)"; });
  (function loop() { rx += (x - rx) * 0.2; ry += (y - ry) * 0.2; ring.style.transform = "translate(" + rx + "px," + ry + "px)"; requestAnimationFrame(loop); })();
  document.addEventListener("pointerover", e => ring.classList.toggle("hover", !!e.target.closest("a,button,select,input,label")));
}

// ---------- pointer-reactive moving dots ----------
const cv = document.getElementById("dots"), ctx = cv.getContext("2d");
let W = 0, H = 0, dpr = 1, pts = [], mx = -1e4, my = -1e4;
const GAP = 26;
function resize() {
  dpr = Math.min(devicePixelRatio || 1, 2); W = innerWidth; H = innerHeight;
  cv.width = W * dpr; cv.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  pts = [];
  for (let y = GAP / 2; y < H + GAP; y += GAP) for (let x = GAP / 2; x < W + GAP; x += GAP) pts.push({ x, y, ox: 0, oy: 0, ph: Math.random() * 6.28 });
}
addEventListener("resize", resize); resize();
addEventListener("pointermove", e => { mx = e.clientX; my = e.clientY; });
addEventListener("pointerleave", () => { mx = my = -1e4; });
addEventListener("touchmove", e => { const t = e.touches[0]; if (t) { mx = t.clientX; my = t.clientY; } }, { passive: true });
const still = matchMedia("(prefers-reduced-motion:reduce)").matches;
function frame(t) {
  ctx.clearRect(0, 0, W, H);
  const time = t / 1000;
  for (const p of pts) {
    const driftX = still ? 0 : Math.sin(time * 0.6 + p.ph + p.y * 0.01) * 2.2;
    const driftY = still ? 0 : Math.cos(time * 0.5 + p.ph + p.x * 0.01) * 2.2;
    const dx = p.x - mx, dy = p.y - my, d2 = dx * dx + dy * dy, R = 120;
    let tx = 0, ty = 0, near = 0;
    if (d2 < R * R) { const d = Math.sqrt(d2) || 1, f = (1 - d / R); near = f; tx = dx / d * f * 18; ty = dy / d * f * 18; }
    p.ox += (tx - p.ox) * 0.12; p.oy += (ty - p.oy) * 0.12;
    ctx.fillStyle = near > 0.02 ? "rgba(31,110,87," + (0.35 + near * 0.5) + ")" : "rgba(21,22,26,0.17)";
    ctx.beginPath(); ctx.arc(p.x + driftX + p.ox, p.y + driftY + p.oy, 1.25 + near * 1.3, 0, 6.283); ctx.fill();
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// ---------- calculator ----------
const $ = id => document.getElementById(id);
const inv = await (await fetch("data.json")).json();
const EXPERT_TYPES = ["iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "q2_k", "iq3_xxs", "q3_k", "iq4_xs", "mxfp4", "q4_k"];
const DENSE_TYPES = ["q4_k", "q5_k", "q6_k", "q8_0", "bf16"];
const opt = (sel, list, v) => { sel.innerHTML = list.map(t => '<option value="' + t + '"' + (t === v ? " selected" : "") + ">" + t.toUpperCase() + " · " + BPW[t] + " bpw</option>").join(""); };
opt($("etype"), EXPERT_TYPES, "iq2_xxs"); opt($("atype"), DENSE_TYPES, "q8_0");
const COLORS = { routed_experts: "#15161A", attention: "#2F9E7E", shared_experts: "#5FB89C", kv: "#B9A36A", overhead: "#C9C4B8", other: "#8C8A82" };
const NAMES = { routed_experts: "Routed experts", attention: "Attention", shared_experts: "Shared expert", engram_tables: "Engram tables",
  token_embd: "Embedding", output: "Output head", engram_proj: "Engram projection", router: "Router", small_f32: "Norms and mixers", attention_aux: "Indexer and compressor" };
const f2 = x => x.toFixed(2);
function render() {
  const r = defaultRecipe(), m = defaultMachine();
  r.experts_kept = +$("experts").value; r.types.routed_experts = $("etype").value;
  r.types.attention = r.types.shared_experts = $("atype").value;
  if ($("engram-ram").checked) r.on_disk = [];
  m.total_gb = +$("ram").value;
  const p = plan(inv, r, m, +$("ctx").value, $("kv").value);
  $("o-ram").textContent = m.total_gb + " GB"; $("o-exp").textContent = r.experts_kept + " / 384";
  const v = $("verdict"); v.className = "verdict" + (p.fits ? "" : " no");
  v.innerHTML = (p.fits ? "Fits. " : "Does not fit. ") + f2(p.resident_gb) + " GB resident" +
    "<small>" + f2(p.usable_gb) + " GB usable after the OS reserve · " + (p.fits ? f2(p.headroom_gb) + " GB to spare" : f2(-p.headroom_gb) + " GB over") +
    " · " + f2(p.weights_disk_gb) + " GB stays on SSD · GGUF " + f2(p.gguf_file_gb) + " GB</small>";
  const ram = p.rows.filter(x => x.where === "ram");
  const seg = {
    routed_experts: ram.filter(x => x.class === "routed_experts").reduce((a, x) => a + x.gb, 0),
    attention: ram.filter(x => x.class === "attention").reduce((a, x) => a + x.gb, 0),
    shared_experts: ram.filter(x => x.class === "shared_experts").reduce((a, x) => a + x.gb, 0),
    other: ram.filter(x => !["routed_experts", "attention", "shared_experts"].includes(x.class)).reduce((a, x) => a + x.gb, 0),
    kv: p.kv_gb, overhead: p.compute_buffer_gb + p.engram_hot_gb,
  };
  const scale = Math.max(m.total_gb, p.resident_gb + m.os_reserve_gb);
  $("bar").innerHTML = Object.entries(seg).map(([k, gb]) => '<span title="' + k + '" style="width:' + (gb / scale * 100) + "%;background:" + COLORS[k] + '"></span>').join("") +
    '<i style="left:' + (p.usable_gb / scale * 100) + '%" title="usable limit"></i>';
  const LBL = { routed_experts: "Routed experts", attention: "Attention", shared_experts: "Shared expert", other: "Other weights", kv: "KV cache", overhead: "Buffers and hot pages" };
  $("legend").innerHTML = Object.entries(seg).map(([k, gb]) => '<span><em style="background:' + COLORS[k] + '"></em>' + LBL[k] + " " + f2(gb) + " GB</span>").join("") + "<span>Line marks the usable limit</span>";
  $("rows").querySelector("tbody").innerHTML = p.rows.map(x => '<tr class="' + x.where + '"><td>' + (NAMES[x.class] || x.class) + "</td><td>" + x.params_b.toFixed(2) + "B</td><td>" + x.type.toUpperCase() + "</td><td>" + f2(x.gb) + "</td><td>" + (x.where === "disk" ? "SSD" : "RAM") + "</td></tr>").join("") +
    "<tr><td>KV cache</td><td>" + Math.round(p.kv_bytes_per_token) + " B/tok</td><td>" + $("kv").value.toUpperCase() + "</td><td>" + f2(p.kv_gb) + "</td><td>RAM</td></tr>";
}
$("calc").addEventListener("input", render);
$("reset").addEventListener("click", () => { $("ram").value = 96; $("experts").value = 192; $("etype").value = "iq2_xxs"; $("atype").value = "q8_0"; $("ctx").value = "131072"; $("kv").value = "f16"; $("engram-ram").checked = false; render(); });
render();
