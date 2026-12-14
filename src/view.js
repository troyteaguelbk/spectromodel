// Drawing helpers: vectors as heat grids, attention as a head × token grid, probability bars.

const tip = () => document.getElementById("tip");

/** Diverging colour: violet for negative, dark for zero, cyan for positive. */
export function colour(x, scale) {
  const t = Math.max(-1, Math.min(1, x / scale));
  const a = Math.abs(t) ** 0.7;
  const base = [18, 22, 30];
  const pos = [90, 209, 196];
  const neg = [169, 140, 240];
  const c = t >= 0 ? pos : neg;
  return `rgb(${base.map((b, i) => Math.round(b + (c[i] - b) * a)).join(",")})`;
}

/** A robust scale: the 99th percentile of |x|, so one outlier doesn't wash out the rest. */
export function scaleOf(v) {
  const a = Float32Array.from(v, Math.abs).sort();
  return a[Math.min(a.length - 1, Math.floor(a.length * 0.99))] || 1;
}

const fmt = (x) => (Math.abs(x) >= 100 ? x.toFixed(0) : Math.abs(x) >= 10 ? x.toFixed(1) : x.toFixed(3));

function hover(canvas, cols, rows, cellW, cellH, describe) {
  canvas.addEventListener("mousemove", (e) => {
    const r = canvas.getBoundingClientRect();
    const c = Math.floor(((e.clientX - r.left) / r.width) * cols);
    const row = Math.floor(((e.clientY - r.top) / r.height) * rows);
    const text = c >= 0 && c < cols && row >= 0 && row < rows ? describe(row, c) : null;
    const t = tip();
    if (!text) return t.classList.add("hidden");
    t.textContent = text;
    t.style.left = `${e.clientX + 14}px`;
    t.style.top = `${e.clientY + 14}px`;
    t.classList.remove("hidden");
  });
  canvas.addEventListener("mouseleave", () => tip().classList.add("hidden"));
}

/**
 * One vector as a grid of cells. Head-split vectors (768 = 12 × 64) get one row per head.
 * @returns {HTMLElement}
 */
export function vectorGrid(name, v, { heads = 0, scale, onPick, mark } = {}) {
  const n = v.length;
  const cols = heads ? n / heads : n === 3072 ? 64 : 32;
  const rows = Math.ceil(n / cols);
  const cell = heads ? 7 : n === 3072 ? 6 : 9;
  const s = scale ?? scaleOf(v);
  const canvas = document.createElement("canvas");
  canvas.width = cols * cell;
  canvas.height = rows * cell;
  canvas.className = "grid";
  const g = canvas.getContext("2d");
  for (let i = 0; i < n; i++) {
    g.fillStyle = colour(v[i], s);
    g.fillRect((i % cols) * cell, Math.floor(i / cols) * cell, cell - 1, cell - 1);
  }
  if (mark !== undefined && mark >= 0 && mark < n) {
    g.strokeStyle = "#f0c36b";
    g.lineWidth = 2;
    g.strokeRect((mark % cols) * cell - 1, Math.floor(mark / cols) * cell - 1, cell + 1, cell + 1);
  }
  if (onPick) {
    canvas.addEventListener("click", (e) => {
      const r = canvas.getBoundingClientRect();
      const c = Math.floor(((e.clientX - r.left) / r.width) * cols);
      const row = Math.floor(((e.clientY - r.top) / r.height) * rows);
      const i = row * cols + c;
      if (i >= 0 && i < n) onPick(i);
    });
    canvas.title = "Click a cell to follow that number through the model";
  }
  hover(canvas, cols, rows, cell, cell, (r, c) => {
    const i = r * cols + c;
    if (i >= n) return null;
    return heads ? `head ${r + 1}, dim ${c} (index ${i}): ${fmt(v[i])}` : `index ${i}: ${fmt(v[i])}`;
  });
  let min = Infinity, max = -Infinity, sq = 0;
  for (const x of v) {
    if (x < min) min = x;
    if (x > max) max = x;
    sq += x * x;
  }
  const box = document.createElement("figure");
  box.className = "vec";
  box.innerHTML = `<figcaption><b></b><span class="muted">${n.toLocaleString()} numbers${heads ? ` · ${heads} heads × ${n / heads}` : ""} · length ${fmt(Math.sqrt(sq))} · min ${fmt(min)} · max ${fmt(max)}</span></figcaption>`;
  box.querySelector("b").textContent = name;
  box.prepend(canvas);
  return box;
}

/** Attention: one row per head, one column per earlier token (including this one). */
export function attentionGrid(att, labels) {
  const heads = att.length;
  const n = att[0].length;
  const cell = Math.max(14, Math.min(42, Math.floor(640 / n)));
  const canvas = document.createElement("canvas");
  canvas.width = n * cell;
  canvas.height = heads * 18;
  canvas.className = "grid att";
  const g = canvas.getContext("2d");
  for (let h = 0; h < heads; h++)
    for (let t = 0; t < n; t++) {
      g.fillStyle = colour(att[h][t], 1);
      g.fillRect(t * cell, h * 18, cell - 1, 17);
    }
  hover(canvas, n, heads, cell, 18, (h, t) => `head ${h + 1} → “${labels[t]}”: ${(100 * att[h][t]).toFixed(1)}%`);
  const wrap = document.createElement("div");
  wrap.className = "attwrap";
  const heads$ = document.createElement("div");
  heads$.className = "attheads";
  heads$.innerHTML = Array.from({ length: heads }, (_, h) => `<span>H${h + 1}</span>`).join("");
  const right = document.createElement("div");
  right.append(canvas);
  const lab = document.createElement("div");
  lab.className = "attlabels";
  lab.style.width = `${n * cell}px`;
  labels.forEach((l) => {
    const s = document.createElement("span");
    s.style.width = `${cell}px`;
    s.textContent = l;
    s.title = l;
    lab.append(s);
  });
  right.append(lab);
  wrap.append(heads$, right);

  // Each head's favourite token, in words.
  const fav = document.createElement("ul");
  fav.className = "attfav";
  for (let h = 0; h < heads; h++) {
    let best = 0;
    for (let t = 1; t < n; t++) if (att[h][t] > att[h][best]) best = t;
    const li = document.createElement("li");
    li.innerHTML = `<b>H${h + 1}</b> `;
    li.append(`${labels[best]} ${(100 * att[h][best]).toFixed(0)}%`);
    fav.append(li);
  }
  const box = document.createElement("div");
  box.append(wrap, Object.assign(document.createElement("div"), { className: "label", textContent: "Where each head looks most" }), fav);
  return box;
}

/** Ranked bars: [{ label, value, display, mark }] */
export function bars(items) {
  const ol = document.createElement("ol");
  ol.className = "preds";
  const max = Math.max(...items.map((x) => x.value));
  for (const it of items) {
    const li = document.createElement("li");
    if (it.mark) li.classList.add(it.mark);
    li.innerHTML = `<span class="tok"></span><span class="barw"><span class="barf"></span></span><span class="pct"></span>`;
    li.querySelector(".tok").textContent = it.label;
    li.querySelector(".barf").style.width = `${Math.max(0, (100 * it.value) / max)}%`;
    li.querySelector(".pct").textContent = it.display;
    if (it.note) li.querySelector(".tok").title = it.note;
    ol.append(li);
  }
  return ol;
}
