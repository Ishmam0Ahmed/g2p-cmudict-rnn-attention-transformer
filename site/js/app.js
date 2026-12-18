import { SIZES, SIZE_LABELS, MODELS, WER, PER, PHONE_EXAMPLES } from "./results.js";

const $ = id => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";

// ---------- Prediction data ----------
let DATA = null;
let decode = null;
let wordIndex = null;

async function loadData() {
  const res = await fetch("site/data/predictions.json");
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  DATA = await res.json();
  const map = new Map(DATA.phones);
  decode = s => [...s].map(c => map.get(c));
  wordIndex = new Map(DATA.words.map((w, i) => [w, i]));
}

function refsOf(i) {
  return DATA.refs[i].split("|").map(decode);
}

function predOf(i, modelIdx, sizeIdx) {
  const raw = DATA.preds[i][modelIdx * DATA.sizes.length + sizeIdx];
  const refs = refsOf(i);
  if (/^\d$/.test(raw)) return { phones: refs[Number(raw)], correct: true, refIdx: Number(raw) };
  return { phones: decode(raw), correct: false };
}

// Edit-distance alignment: returns which predicted phonemes differ from the closest reference.
function align(hyp, ref) {
  const n = hyp.length, m = ref.length;
  const d = Array.from({ length: n + 1 }, (_, i) => Array.from({ length: m + 1 }, (_, j) => (i === 0 ? j : j === 0 ? i : 0)));
  for (let i = 1; i <= n; i++)
    for (let j = 1; j <= m; j++)
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (hyp[i - 1] === ref[j - 1] ? 0 : 1));
  const wrong = new Array(n).fill(false);
  const missingAfter = new Array(n + 1).fill(0);
  let i = n, j = m;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0 && d[i][j] === d[i - 1][j - 1] + (hyp[i - 1] === ref[j - 1] ? 0 : 1)) {
      if (hyp[i - 1] !== ref[j - 1]) wrong[i - 1] = true;
      i--; j--;
    } else if (i > 0 && d[i][j] === d[i - 1][j] + 1) {
      wrong[i - 1] = true; i--;
    } else {
      missingAfter[i]++; j--;
    }
  }
  return { wrong, missingAfter, distance: d[n][m] };
}

function chip(phone, cls = "") {
  const s = document.createElement("span");
  s.className = `ph ${cls}`;
  const base = phone.replace(/\d$/, "");
  const stress = phone.match(/\d$/)?.[0];
  s.textContent = phone;
  const stressText = stress === "1" ? ", primary stress" : stress === "2" ? ", secondary stress" : stress === "0" ? ", unstressed" : "";
  s.title = `${phone}: as in “${PHONE_EXAMPLES[base] ?? "?"}”${stressText}`;
  return s;
}

// ---------- Pronouncer ----------
const input = $("word");
const suggest = $("suggest");
const sizeSlider = $("size");
const sizeOut = $("size-out");
const out = $("pron");
let current = null;

function renderWord() {
  const sizeIdx = Number(sizeSlider.value);
  sizeOut.textContent = `${SIZE_LABELS[sizeIdx]} training words`;
  $("size-summary").textContent = `At this size, the best model gets ${(100 - Math.min(...MODELS.map(m => WER[m.key][sizeIdx]))).toFixed(1)}% of the 12,493 test words exactly right.`;
  if (!DATA || current == null) return;
  const i = current;
  const refs = refsOf(i);
  out.innerHTML = "";

  const head = document.createElement("div");
  head.className = "ref";
  const h = document.createElement("h3");
  h.textContent = DATA.words[i];
  const tag = document.createElement("span");
  tag.className = "tag";
  tag.textContent = DATA.related[i] ? "A related form (like a plural) was in training" : "Neither this word nor a close relative was in training";
  head.append(h, tag);
  const refLine = document.createElement("div");
  refLine.className = "ref-line";
  const lab = document.createElement("span");
  lab.className = "row-label";
  lab.textContent = refs.length > 1 ? "Dictionary (any of these counts)" : "Dictionary";
  refLine.appendChild(lab);
  refs.forEach((r, k) => {
    const g = document.createElement("span");
    g.className = "phones";
    r.forEach(p => g.appendChild(chip(p)));
    refLine.appendChild(g);
    if (k < refs.length - 1) { const o = document.createElement("span"); o.className = "or"; o.textContent = "or"; refLine.appendChild(o); }
  });
  head.appendChild(refLine);
  out.appendChild(head);

  const list = document.createElement("ul");
  list.className = "preds";
  MODELS.forEach((m, mi) => {
    const p = predOf(i, mi, sizeIdx);
    const li = document.createElement("li");
    li.className = p.correct ? "ok" : "bad";
    const name = document.createElement("span");
    name.className = "row-label";
    name.innerHTML = `<i class="key ${m.attn ? "solid" : "dashed"}" style="--c:${m.hue}"></i>${m.label}`;
    const g = document.createElement("span");
    g.className = "phones";
    let closest = refs[0], best = Infinity;
    for (const r of refs) { const a = align(p.phones, r); if (a.distance < best) { best = a.distance; closest = r; } }
    const a = p.correct ? null : align(p.phones, closest);
    p.phones.forEach((ph, k) => {
      if (a?.missingAfter[k]) g.appendChild(Object.assign(document.createElement("span"), { className: "gap", title: "A phoneme is missing here" }));
      g.appendChild(chip(ph, a?.wrong[k] ? "wrong" : ""));
    });
    if (a?.missingAfter[p.phones.length]) g.appendChild(Object.assign(document.createElement("span"), { className: "gap", title: "A phoneme is missing here" }));
    const verdict = document.createElement("span");
    verdict.className = "verdict";
    verdict.innerHTML = p.correct
      ? `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8.5l3 3 7-7"/></svg>Correct`
      : `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>${best} phoneme${best === 1 ? "" : "s"} off`;
    li.append(name, g, verdict);
    list.appendChild(li);
  });
  out.appendChild(list);
}

function pick(word) {
  const i = wordIndex.get(word.toLowerCase());
  if (i == null) return false;
  current = i;
  input.value = DATA.words[i];
  suggest.hidden = true;
  renderWord();
  const u = new URL(location.href);
  u.hash = encodeURIComponent(DATA.words[i]);
  history.replaceState(null, "", u);
  return true;
}

function showSuggestions() {
  if (!DATA) return;
  const q = input.value.trim().toLowerCase();
  suggest.innerHTML = "";
  if (!q) { suggest.hidden = true; return; }
  const hits = [];
  for (const w of DATA.words) { if (w.startsWith(q)) { hits.push(w); if (hits.length >= 8) break; } }
  if (!hits.length) {
    const li = document.createElement("li");
    li.className = "none";
    li.textContent = "Not in the test set. Only the 12,493 held-out words have predictions.";
    suggest.appendChild(li);
  }
  for (const w of hits) {
    const li = document.createElement("li");
    li.role = "option";
    li.textContent = w;
    li.addEventListener("mousedown", e => { e.preventDefault(); pick(w); });
    suggest.appendChild(li);
  }
  suggest.hidden = false;
}

input.addEventListener("input", showSuggestions);
input.addEventListener("blur", () => setTimeout(() => (suggest.hidden = true), 100));
$("word-form").addEventListener("submit", e => {
  e.preventDefault();
  if (!DATA) return;
  if (!pick(input.value.trim())) {
    const first = suggest.querySelector("li[role=option]");
    if (first) pick(first.textContent);
    else showSuggestions();
  }
});
$("random").addEventListener("click", () => { if (DATA) pick(DATA.words[Math.floor(Math.random() * DATA.words.length)]); });
sizeSlider.addEventListener("input", renderWord);

// ---------- Learning curves ----------
let measure = "wer";
const curve = $("curve");
const tip = $("tip");

function drawCurves() {
  const data = measure === "wer" ? WER : PER;
  const W = 760, H = 380, L = 52, R = 20, T = 16, B = 44;
  curve.innerHTML = "";
  curve.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const lx = v => Math.log10(v);
  const x = v => L + ((lx(v) - lx(SIZES[0])) / (lx(SIZES.at(-1)) - lx(SIZES[0]))) * (W - L - R);
  const max = measure === "wer" ? 90 : 40;
  const y = v => T + (1 - v / max) * (H - T - B);
  const mk = (n, a, p = curve) => { const e = document.createElementNS(NS, n); for (const k in a) e.setAttribute(k, a[k]); p.appendChild(e); return e; };

  for (let v = 0; v <= max; v += measure === "wer" ? 15 : 10) {
    mk("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid" });
    mk("text", { x: L - 8, y: y(v) + 4, class: "axis", "text-anchor": "end" }).textContent = `${v}%`;
  }
  SIZES.forEach((s, k) => mk("text", { x: x(s), y: H - B + 20, class: "axis", "text-anchor": "middle" }).textContent = SIZE_LABELS[k]);
  mk("text", { x: (L + W - R) / 2, y: H - 6, class: "axis", "text-anchor": "middle" }).textContent = "Training words (log scale)";

  for (const m of MODELS) {
    const pts = data[m.key].map((v, k) => `${x(SIZES[k])},${y(v)}`).join(" ");
    mk("polyline", { points: pts, fill: "none", stroke: m.hue, "stroke-width": 2, "stroke-dasharray": m.attn ? "" : "6 4", "stroke-linejoin": "round" });
    data[m.key].forEach((v, k) => mk("circle", { cx: x(SIZES[k]), cy: y(v), r: 4, fill: m.hue, stroke: "#fff", "stroke-width": 2 }));
  }

  // Crosshair + tooltip
  const cross = mk("line", { x1: 0, x2: 0, y1: T, y2: H - B, class: "cross", visibility: "hidden" });
  const hit = mk("rect", { x: L, y: T, width: W - L - R, height: H - T - B, fill: "transparent" });
  const move = e => {
    const pt = curve.createSVGPoint();
    pt.x = e.clientX; pt.y = e.clientY;
    const p = pt.matrixTransform(curve.getScreenCTM().inverse());
    let k = 0, bestD = Infinity;
    SIZES.forEach((s, i) => { const dd = Math.abs(x(s) - p.x); if (dd < bestD) { bestD = dd; k = i; } });
    cross.setAttribute("x1", x(SIZES[k])); cross.setAttribute("x2", x(SIZES[k])); cross.setAttribute("visibility", "visible");
    const rows = [...MODELS].sort((a, b) => data[a.key][k] - data[b.key][k]);
    tip.innerHTML = `<strong>${SIZE_LABELS[k]} training words</strong>${rows.map(m => `<div><span><i class="key ${m.attn ? "solid" : "dashed"}" style="--c:${m.hue}"></i>${m.label}</span><b>${data[m.key][k].toFixed(2)}%</b></div>`).join("")}`;
    tip.hidden = false;
    const r = tip.getBoundingClientRect();
    let tx = e.clientX + 16, ty = e.clientY + 16;
    if (tx + r.width > innerWidth - 8) tx = e.clientX - r.width - 16;
    if (ty + r.height > innerHeight - 8) ty = e.clientY - r.height - 16;
    tip.style.transform = `translate(${tx}px, ${ty}px)`;
  };
  hit.addEventListener("pointermove", move);
  hit.addEventListener("pointerleave", () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); });
}

document.querySelectorAll("[data-measure]").forEach(b => b.addEventListener("click", () => {
  measure = b.dataset.measure;
  document.querySelectorAll("[data-measure]").forEach(x => x.setAttribute("aria-pressed", x === b));
  drawCurves();
}));

// Legend
const legend = $("legend");
for (const m of MODELS) {
  const s = document.createElement("span");
  s.innerHTML = `<i class="key ${m.attn ? "solid" : "dashed"}" style="--c:${m.hue}"></i>${m.label}`;
  legend.appendChild(s);
}

drawCurves();
renderWord();
out.innerHTML = '<p class="loading">Loading 437,000 predictions…</p>';
loadData()
  .then(() => {
    const fromHash = decodeURIComponent(location.hash.slice(1));
    if (!(fromHash && pick(fromHash))) pick("european");
  })
  .catch(() => { out.innerHTML = '<p class="loading">The predictions could not be loaded. Reload the page to try again.</p>'; });
