import { plan, defaultRecipe, defaultMachine, BPW } from "./planner.js";

// ---------- loader: wordmark and a hairline, gone after the first paint settles ----------
const loader = document.getElementById("loader");
const hideLoader = () => setTimeout(() => loader.classList.add("done"), 500);
if (document.readyState === "complete") hideLoader(); else addEventListener("load", hideLoader);

// ---------- tabs ----------
const tabs = [...document.querySelectorAll(".tabs button")];
function show(id) {
  if (!document.getElementById(id)) id = "overview";
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("on", p.id === id));
  tabs.forEach(t => {
    const on = t.dataset.tab === id;
    t.classList.toggle("on", on); t.setAttribute("aria-selected", on);
    if (on) t.scrollIntoView({ block: "nearest", inline: "center", behavior: "smooth" });
  });
  if (location.hash !== "#" + id) history.replaceState(null, "", "#" + id);
  scrollTo({ top: 0, behavior: "instant" in window ? "instant" : "auto" });
}
document.addEventListener("click", e => {
  const el = e.target.closest("[data-tab]");
  if (el) { e.preventDefault(); show(el.dataset.tab); }
});
addEventListener("hashchange", () => show(location.hash.slice(1)));
show(location.hash.slice(1) || "overview");

// ---------- pointer ring: thin, lagging a little, system cursor untouched ----------
if (matchMedia("(pointer:fine)").matches && !matchMedia("(prefers-reduced-motion:reduce)").matches) {
  document.body.classList.add("fine");
  const ring = document.getElementById("cursor");
  let x = -50, y = -50, rx = x, ry = y;
  addEventListener("pointermove", e => { x = e.clientX; y = e.clientY; });
  (function loop() { rx += (x - rx) * 0.25; ry += (y - ry) * 0.25; ring.style.transform = "translate(" + rx + "px," + ry + "px)"; requestAnimationFrame(loop); })();
  document.addEventListener("pointerover", e => ring.classList.toggle("hover", !!e.target.closest("a,button,select,input,label")));
}

// ---------- calculator ----------
const $ = id => document.getElementById(id);
const inv = await (await fetch("data.json")).json();
const EXPERT_TYPES = ["iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "q2_k", "iq3_xxs", "q3_k", "iq4_xs", "mxfp4", "q4_k"];
const DENSE_TYPES = ["q4_k", "q5_k", "q6_k", "q8_0", "bf16"];
const opt = (sel, list, v) => { sel.innerHTML = list.map(t => '<option value="' + t + '"' + (t === v ? " selected" : "") + ">" + t.toUpperCase() + " \u00b7 " + BPW[t] + " bits</option>").join(""); };
opt($("etype"), EXPERT_TYPES, "iq2_xxs"); opt($("atype"), DENSE_TYPES, "q8_0");
const COLORS = { routed_experts: "#6D28D9", attention: "#8B5CF6", shared_experts: "#A78BFA", other: "#C4B5FD", kv: "#DDD6FE", overhead: "#EDE9FE" };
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
  v.innerHTML = (p.fits ? "Fits: " : "Does not fit: ") + f2(p.resident_gb) + " GB resident" +
    "<small>" + f2(p.usable_gb) + " GB usable after the OS reserve \u00b7 " + (p.fits ? f2(p.headroom_gb) + " GB to spare" : f2(-p.headroom_gb) + " GB over") +
    " \u00b7 " + f2(p.weights_disk_gb) + " GB stays on the SSD \u00b7 file size " + f2(p.gguf_file_gb) + " GB</small>";
  const ram = p.rows.filter(x => x.where === "ram");
  const sum = names => ram.filter(x => names.includes(x.class)).reduce((a, x) => a + x.gb, 0);
  const main = ["routed_experts", "attention", "shared_experts"];
  const seg = {
    routed_experts: sum(["routed_experts"]), attention: sum(["attention"]), shared_experts: sum(["shared_experts"]),
    other: ram.filter(x => !main.includes(x.class)).reduce((a, x) => a + x.gb, 0),
    kv: p.kv_gb, overhead: p.compute_buffer_gb + p.engram_hot_gb,
  };
  const scale = Math.max(m.total_gb, p.resident_gb + m.os_reserve_gb);
  $("bar").innerHTML = Object.entries(seg).map(([k, gb]) => '<span title="' + k + '" style="width:' + (gb / scale * 100) + "%;background:" + COLORS[k] + '"></span>').join("") +
    '<i style="left:' + (p.usable_gb / scale * 100) + '%" title="usable limit"></i>';
  const LBL = { routed_experts: "Routed experts", attention: "Attention", shared_experts: "Shared expert", other: "Other weights", kv: "KV cache", overhead: "Buffers and hot pages" };
  $("legend").innerHTML = Object.entries(seg).map(([k, gb]) => '<span><em style="background:' + COLORS[k] + '"></em>' + LBL[k] + " " + f2(gb) + "</span>").join("") + "<span>Vertical line: usable limit</span>";
  const t = $("rows");
  t.querySelector("tbody").innerHTML = p.rows.map(x => '<tr class="' + x.where + '"><td>' + (NAMES[x.class] || x.class) + "</td><td>" + x.params_b.toFixed(2) + "B</td><td>" + x.type.toUpperCase() + "</td><td>" + f2(x.gb) + "</td><td>" + (x.where === "disk" ? "SSD" : "RAM") + "</td></tr>").join("") +
    "<tr><td>KV cache</td><td>" + Math.round(p.kv_bytes_per_token) + " B/token</td><td>" + $("kv").value.toUpperCase() + "</td><td>" + f2(p.kv_gb) + "</td><td>RAM</td></tr>" +
    "<tr><td>Compute buffers and hot pages</td><td></td><td></td><td>" + f2(p.compute_buffer_gb + p.engram_hot_gb) + "</td><td>RAM</td></tr>";
  t.querySelector("tfoot").innerHTML = "<tr><td>Resident</td><td></td><td></td><td>" + f2(p.resident_gb) + "</td><td></td></tr>";
}
$("calc").addEventListener("input", render);
$("reset").addEventListener("click", () => { $("ram").value = 96; $("experts").value = 192; $("etype").value = "iq2_xxs"; $("atype").value = "q8_0"; $("ctx").value = "131072"; $("kv").value = "f16"; $("engram-ram").checked = false; render(); });
render();

// ---------- copy the contract address ----------
document.addEventListener("click", async e => {
  const b = e.target.closest("[data-copy]");
  if (!b) return;
  const text = b.dataset.copy;
  let ok = false;
  try { await navigator.clipboard.writeText(text); ok = true; } catch (_) {
    const t = document.createElement("textarea"); t.value = text; t.setAttribute("readonly", "");
    t.style.position = "fixed"; t.style.opacity = "0"; document.body.appendChild(t); t.select();
    try { ok = document.execCommand("copy"); } catch (_) {}
    t.remove();
  }
  const was = b.dataset.label || b.textContent; b.dataset.label = was;
  b.textContent = ok ? "Copied" : "Select and copy";
  clearTimeout(b._t); b._t = setTimeout(() => { b.textContent = was; }, 1600);
});

// ---------- keep the CA strip in view on first load (the browser jumps to the #overview fragment) ----------
// The fragment jump can land after the load event, so re-check for a short while, unless the visitor has scrolled or clicked.
{
  let touched = false;
  const mark = () => { touched = true; };
  for (const ev of ["wheel", "touchstart", "pointerdown", "keydown"]) addEventListener(ev, mark, { passive: true, once: true });
  const toTop = () => {
    if (touched) return;
    if (!location.hash || location.hash === "#overview") scrollTo({ top: 0, behavior: "instant" in window ? "instant" : "auto" });
  };
  addEventListener("load", () => { toTop(); requestAnimationFrame(toTop); for (const ms of [50, 150, 300, 600, 1000]) setTimeout(toTop, ms); });
}
