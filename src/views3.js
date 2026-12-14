// Phase 3 views: the prediction forming layer by layer (logit lens), every layer's updates at a
// glance, and one coordinate of the residual stream followed through the whole model.

import { colour } from "./view.js";

const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, text) => {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const pct = (p) => (p >= 0.1 ? `${(100 * p).toFixed(0)}%` : p >= 0.001 ? `${(100 * p).toFixed(1)}%` : `${(100 * p).toFixed(3)}%`);
const tip = () => document.getElementById("tip");
function hoverTip(node, text) {
  node.addEventListener("mousemove", (e) => {
    const t = tip();
    t.textContent = text;
    t.style.left = `${e.clientX + 14}px`;
    t.style.top = `${e.clientY + 14}px`;
    t.classList.remove("hidden");
  });
  node.addEventListener("mouseleave", () => tip().classList.add("hidden"));
}

export const LENS_ROWS = ["Embedding", ...Array.from({ length: 12 }, (_, i) => `After layer ${i + 1}`)];

/** The 13 residual-stream checkpoints the lens reads: the embedding sum, then each layer's output. */
export const lensVectors = (trace) => [trace.x0, ...trace.layers.map((l) => l.residOut)];

/**
 * @param {object} o
 * @param {Array<{top:{id,p}[], targets:{id,p,rank}[]}>} o.results  13 rows
 * @param {{id:number, label:string, kind:string}[]} o.targets
 * @param {(id:number)=>string} o.piece
 * @param {number} o.curRow  row to highlight (-1 for none)
 */
export function lensView({ results, targets, piece, curRow, onTrack }) {
  const box = document.createElement("div");
  box.className = "lens";

  // Chart: probability of each target after each layer.
  const W = 660, H = 190, L = 44, R = 12, T = 12, B = 34;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "lens-chart" });
  const x = (i) => L + (i * (W - L - R)) / 12;
  // Scale the axis to the largest tracked probability, so small ones stay visible.
  const peak = Math.max(...results.flatMap((r) => r.targets.map((t) => t.p)));
  const top = [0.05, 0.1, 0.25, 0.5, 1].find((v) => v >= peak * 1.05) ?? 1;
  const y = (p) => T + (1 - p / top) * (H - T - B);
  for (let k = 0; k <= 4; k++) {
    const g = (top * k) / 4;
    svg.append(el("line", { x1: L, x2: W - R, y1: y(g), y2: y(g), class: "gridline" }));
    svg.append(el("text", { x: L - 6, y: y(g) + 4, "text-anchor": "end", class: "axis" }, `${+(g * 100).toFixed(1)}%`));
  }
  LENS_ROWS.forEach((_, i) => svg.append(el("text", { x: x(i), y: H - 14, "text-anchor": "middle", class: "axis" }, i === 0 ? "Emb" : `L${i}`)));
  svg.append(el("text", { x: (L + W - R) / 2, y: H - 1, "text-anchor": "middle", class: "axis" }, "reading the stream after each layer"));
  if (curRow >= 0) svg.append(el("rect", { x: x(curRow) - 10, y: T, width: 20, height: H - T - B, class: "lens-cur" }));
  const colours = ["#5ad1c4", "#f0c36b", "#a98cf0"];
  targets.forEach((tg, j) => {
    const pts = results.map((r, i) => `${x(i)},${y(r.targets[j].p)}`).join(" ");
    svg.append(el("polyline", { points: pts, fill: "none", stroke: colours[j], "stroke-width": 2.5 }));
    results.forEach((r, i) => {
      const c = el("circle", { cx: x(i), cy: y(r.targets[j].p), r: 4, fill: colours[j] });
      hoverTip(c, `${LENS_ROWS[i]}: “${tg.label}” ${pct(r.targets[j].p)} · rank ${r.targets[j].rank.toLocaleString()}`);
      svg.append(c);
    });
  });
  const legend = document.createElement("div");
  legend.className = "lens-legend";
  targets.forEach((tg, j) => {
    const s = document.createElement("span");
    s.innerHTML = `<i style="background:${colours[j]}"></i>`;
    s.append(`“${tg.label}” · ${tg.kind}`);
    legend.append(s);
  });
  box.append(svg, legend);

  // Table: top guesses after each layer.
  const table = document.createElement("table");
  table.className = "lens-table";
  const head = document.createElement("tr");
  head.innerHTML = `<th>Read after</th><th colspan="5">Top 5 guesses at that point</th>${targets.map((t) => `<th class="tgt"></th>`).join("")}`;
  targets.forEach((t, j) => (head.querySelectorAll("th.tgt")[j].textContent = `“${t.label}” rank`));
  table.append(head);
  results.forEach((r, i) => {
    const tr = document.createElement("tr");
    if (i === curRow) tr.className = "cur";
    const th = document.createElement("th");
    th.textContent = LENS_ROWS[i];
    tr.append(th);
    for (const g of r.top) {
      const td = document.createElement("td");
      td.className = "g";
      if (targets.some((t) => t.id === g.id)) td.classList.add("hit");
      td.innerHTML = `<span class="w"></span><span class="p">${pct(g.p)}</span>`;
      td.querySelector(".w").textContent = piece(g.id);
      if (onTrack) {
        td.classList.add("click");
        td.title = "Track this token through the layers";
        td.onclick = () => onTrack(g.id);
      }
      tr.append(td);
    }
    r.targets.forEach((t) => {
      const td = document.createElement("td");
      td.className = "rank";
      td.textContent = `#${t.rank.toLocaleString()}`;
      tr.append(td);
    });
    table.append(tr);
  });
  box.append(table);
  return box;
}

/**
 * Every layer's attention and feed-forward update for every token, as one grid.
 * Colour is the size (length) of the update on a log scale.
 */
export function overviewView({ traces, labels, cur, onJump }) {
  const n = traces.length;
  const rows = [];
  for (let l = 0; l < 12; l++) rows.push({ l, kind: "attn" }, { l, kind: "mlp" });
  const norm = (v) => Math.sqrt(v.reduce((s, x) => s + x * x, 0));
  const vals = rows.map((r) => traces.map((tr) => norm(r.kind === "attn" ? tr.layers[r.l].attnOut : tr.layers[r.l].mlpOut)));
  // Scale from the 5th to the 95th percentile of log size, ignoring token 1 (see the note).
  const logs = vals.flatMap((row) => row.slice(n > 1 ? 1 : 0)).map(Math.log10).sort((a, b) => a - b);
  const lo = logs[Math.floor(logs.length * 0.05)] ?? 0;
  const hi = logs[Math.floor(logs.length * 0.95)] ?? 1;
  const cellW = Math.max(26, Math.min(64, Math.floor(820 / n)));
  const cellH = 15;
  const left = 70, top = 4;
  const W = left + n * cellW + 4, H = top + rows.length * cellH + 60;
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, class: "overview" });
  rows.forEach((r, ri) => {
    const yy = top + ri * cellH;
    if (r.kind === "attn") svg.append(el("text", { x: left - 6, y: yy + cellH + 3, "text-anchor": "end", class: "axis" }, `Layer ${r.l + 1}`));
    svg.append(el("text", { x: left - 6, y: yy + 11, "text-anchor": "end", class: "axis small" }, ""));
    for (let t = 0; t < n; t++) {
      const v = vals[ri][t];
      const s = Math.max(0, Math.min(1, (Math.log10(v) - lo) / (hi - lo || 1)));
      const rect = el("rect", {
        x: left + t * cellW, y: yy, width: cellW - 2, height: cellH - 2, rx: 2,
        fill: colour(r.kind === "attn" ? s : -s, 1), class: "ocell",
      });
      hoverTip(rect, `${labels[t]} · layer ${r.l + 1} ${r.kind === "attn" ? "attention" : "feed-forward"} update · length ${v.toFixed(1)}`);
      rect.addEventListener("click", () => onJump(t, r.l, r.kind));
      svg.append(rect);
    }
  });
  if (cur.token >= 0) {
    svg.append(el("rect", { x: left + cur.token * cellW - 1, y: top - 2, width: cellW, height: rows.length * cellH + 2, class: "ocur" }));
    if (cur.layer >= 0) {
      const ri = cur.layer * 2 + (cur.kind === "mlp" ? 1 : 0);
      svg.append(el("rect", { x: left - 1, y: top + ri * cellH - 1, width: n * cellW, height: cellH, class: "ocur" }));
    }
  }
  labels.forEach((lab, t) => {
    const tx = el("text", { x: left + t * cellW + (cellW - 2) / 2, y: top + rows.length * cellH + 12, "text-anchor": "end", class: "axis tok", transform: `rotate(-40 ${left + t * cellW + (cellW - 2) / 2} ${top + rows.length * cellH + 12})` }, lab);
    svg.append(tx);
  });
  const wrap = document.createElement("div");
  wrap.className = "overview-wrap";
  wrap.append(svg);
  const key = document.createElement("div");
  key.className = "lens-legend";
  key.innerHTML = `<span><i style="background:${colour(0.8, 1)}"></i>attention update (upper row of each layer)</span><span><i style="background:${colour(-0.8, 1)}"></i>feed-forward update (lower row)</span><span>brighter = bigger change</span>`;
  const box = document.createElement("div");
  box.append(wrap, key);
  return box;
}

/**
 * Follow one of the 768 residual-stream coordinates through the model: its value at each of the
 * 25 checkpoints (embedding, then after each layer's attention and feed-forward), for every token.
 */
export function inspectorView({ traces, labels, token, dim }) {
  const series = traces.map((tr) => {
    const v = [tr.x0[dim]];
    for (const L of tr.layers) v.push(L.residMid[dim], L.residOut[dim]);
    return v;
  });
  const all = series.flat();
  let lo = Math.min(0, ...all), hi = Math.max(0, ...all);
  if (hi - lo < 1e-6) hi = lo + 1;
  const W = 760, H = 240, L = 54, R = 12, T = 10, B = 40;
  const x = (i) => L + (i * (W - L - R)) / 24;
  const y = (v) => T + ((hi - v) / (hi - lo)) * (H - T - B);
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "insp-chart" });
  for (let k = 0; k <= 4; k++) {
    const v = lo + ((hi - lo) * k) / 4;
    svg.append(el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "gridline" }));
    svg.append(el("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end", class: "axis" }, v.toFixed(Math.abs(hi - lo) > 20 ? 0 : 2)));
  }
  svg.append(el("line", { x1: L, x2: W - R, y1: y(0), y2: y(0), class: "zeroline" }));
  for (let l = 0; l <= 12; l++) svg.append(el("text", { x: x(2 * l), y: H - 22, "text-anchor": "middle", class: "axis" }, l === 0 ? "Emb" : `L${l}`));
  svg.append(el("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle", class: "axis" }, "embedding, then after each layer's attention (half step) and feed-forward (whole step)"));
  series.forEach((s, t) => {
    if (t === token) return;
    svg.append(el("polyline", { points: s.map((v, i) => `${x(i)},${y(v)}`).join(" "), class: "insp-other" }));
  });
  const mine = series[token];
  svg.append(el("polyline", { points: mine.map((v, i) => `${x(i)},${y(v)}`).join(" "), class: "insp-mine" }));
  mine.forEach((v, i) => {
    const c = el("circle", { cx: x(i), cy: y(v), r: 3.5, class: "insp-dot" });
    const where = i === 0 ? "embedding" : `layer ${Math.ceil(i / 2)} after ${i % 2 ? "attention" : "feed-forward"}`;
    hoverTip(c, `“${labels[token]}”, coordinate ${dim}, ${where}: ${v.toFixed(3)}`);
    svg.append(c);
  });
  const box = document.createElement("div");
  box.append(svg);
  const note = document.createElement("p");
  note.className = "muted small";
  note.textContent = `Bold: “${labels[token]}”. Faint: the other ${traces.length - 1} tokens. Each step up or down is what that attention or feed-forward update added to coordinate ${dim}.`;
  box.append(note);
  return box;
}

/** The coordinates with the largest absolute values in a vector. */
export function largestDims(v, k = 6) {
  return [...v.keys()].sort((a, b) => Math.abs(v[b]) - Math.abs(v[a])).slice(0, k);
}
