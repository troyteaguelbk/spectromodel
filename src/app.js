// spectromodel: type a prompt, then step through GPT-2 by operation, layer or token.
//
// Every token is run once with a full trace (all intermediate vectors), so stepping backward and
// forward replays what was computed. Stepping past the last prediction picks a new token (the top
// choice, or a random draw at the chosen temperature) and runs it.

import { Tokenizer } from "./tokenizer.js";
import { softmax, topK } from "./gpt2.js";
import { STAGES, STAGES_PER_TOKEN, STAGE_PICK, ANCHORS, N_LAYER, LAYER_OPS, move, blockOf, layerStart, stageVectors } from "./stages.js";
import { vectorGrid, attentionGrid, bars } from "./view.js";
import { lensView, lensVectors, overviewView, inspectorView, largestDims } from "./views3.js";
import { Tour } from "./tour.js";
import { openGlossary, wireTerms } from "./glossary.js";

const $ = (id) => document.getElementById(id);
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

let tokenizer;
let ids = []; // tokens run so far, in order
let traces = []; // traces[t]: every vector token t produced
let logits = []; // logits[t]: scores for the token after t
let promptLength = 0;
let at = { token: 0, stage: 0 };
let busy = false;
let playing = null;
let generation = 0; // bumps on every Run, so stale lens results are ignored
const waiting = new Map(); // rid → resolve
let nextRid = 1;
let activeView = "lens";
let selectedDim = null; // coordinate followed in "Follow one number"
const lensCache = new Map(); // `${generation}:${token}:targets` → 13 lens rows
const tracked = new Map(); // token index → extra token id to track in the lens

// ── worker plumbing ─────────────────────────────────────────────────────────────────────────
worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "progress") {
    $("bar-fill").style.width = `${(100 * m.loaded) / m.total}%`;
    $("load-text").textContent = `${(m.loaded / 1e6).toFixed(0)} of ${(m.total / 1e6).toFixed(0)} MB`;
    return;
  }
  if (m.type === "ready") {
    $("loading").classList.add("hidden");
    $("app").classList.remove("hidden");
    run();
  }
  if (m.type === "error") {
    $("load-text").textContent = `Error: ${m.message}`;
    $("status").textContent = `Error: ${m.message}`;
  }
  const done = waiting.get(m.rid);
  if (done) {
    waiting.delete(m.rid);
    done(m);
  }
};
const call = (msg) =>
  new Promise((resolve) => {
    const rid = nextRid++;
    waiting.set(rid, resolve);
    worker.postMessage({ ...msg, rid });
  });

async function runToken(id) {
  const m = await call({ type: "step", id, trace: true });
  ids.push(id);
  traces.push(m.trace);
  logits.push(m.logits);
  return m;
}

// ── helpers ─────────────────────────────────────────────────────────────────────────────────
const show = (s) => s.replace(/ /g, "·").replace(/\n/g, "↵").replace(/\t/g, "⇥");
const piece = (id) => show(tokenizer.piece(id));
const temperature = () => Number($("temp").value);
const pct = (x) => (x >= 0.001 ? `${(100 * x).toFixed(1)}%` : x >= 1e-6 ? `${(100 * x).toFixed(4)}%` : "under 0.0001%");

function choose(t) {
  if ($("mode").value === "top") return topK(logits[t], 1)[0];
  const p = softmax(logits[t], temperature());
  let r = Math.random();
  for (let i = 0; i < p.length; i++) if ((r -= p[i]) <= 0) return i;
  return p.length - 1;
}

async function lock(fn) {
  if (busy) return;
  busy = true;
  document.body.classList.add("busy");
  try {
    await fn();
  } finally {
    busy = false;
    document.body.classList.remove("busy");
  }
}

// ── running ─────────────────────────────────────────────────────────────────────────────────
function run() {
  stop();
  return lock(async () => {
    const want = tokenizer.encode($("prompt").value);
    if (!want.length) return;
    if (want.length > 900) {
      $("status").textContent = "That prompt is too long for this demo (900 tokens at most).";
      return;
    }
    await call({ type: "reset" });
    generation++;
    lensCache.clear();
    tracked.clear();
    selectedDim = null;
    ids = [];
    traces = [];
    logits = [];
    let ms = 0;
    for (const id of want) {
      ms += (await runToken(id)).ms;
      $("status").textContent = `Running token ${ids.length} of ${want.length}…`;
    }
    promptLength = ids.length;
    $("status").textContent = `${want.length} tokens · ${(ms / want.length).toFixed(0)} ms per token`;
    at = { token: ids.length - 1, stage: STAGE_PICK };
    render();
  });
}

async function go(by, dir) {
  if (busy) return;
  const next = move(at, by, dir, ids.length);
  if (next.generate) {
    if (ids.length >= 1024) return;
    await lock(async () => {
      const id = choose(ids.length - 1);
      const m = await runToken(id);
      $("status").textContent = `Added “${piece(id)}” · ${m.ms.toFixed(0)} ms`;
    });
    delete next.generate;
  }
  at = next;
  render();
}

function jump(token, stage) {
  at = { token, stage };
  return render();
}

// ── playback ────────────────────────────────────────────────────────────────────────────────
const BASE_MS = { op: 450, layer: 900, token: 1600 };
function play() {
  if (playing) return stop();
  $("play").textContent = "⏸ Pause";
  const tick = async () => {
    if (!playing) return;
    const by = $("by").value;
    const next = move(at, by, 1, ids.length);
    if (next.generate && ids.length - promptLength >= 24) return stop();
    await go(by, 1);
    if (playing) playing = setTimeout(tick, BASE_MS[by] / Number($("speed").value));
  };
  playing = setTimeout(tick, 0);
}
function stop() {
  clearTimeout(playing);
  playing = null;
  $("play").textContent = "▶ Play";
}

// ── rendering ───────────────────────────────────────────────────────────────────────────────
function renderTokens() {
  const box = $("tokens");
  box.replaceChildren(
    ...ids.map((id, i) => {
      const chip = document.createElement("button");
      chip.className = "chip" + (i >= promptLength ? " gen" : "") + (i === at.token ? " cur" : "");
      chip.innerHTML = `<b></b><i>${id}</i>`;
      chip.querySelector("b").textContent = piece(id);
      chip.title = `Token ${i + 1}: follow it from its embedding`;
      chip.onclick = () => jump(i, 0);
      return chip;
    }),
  );
}

function renderTrack() {
  const box = $("track");
  const curBlock = blockOf(at.stage);
  const blocks = [];
  for (let b = 0; b <= N_LAYER + 1; b++) {
    const el = document.createElement("div");
    el.className = "block" + (b === curBlock ? " cur" : b < curBlock ? " done" : "");
    const name = b === 0 ? "Embed" : b === N_LAYER + 1 ? "Output" : `L${b}`;
    const head = document.createElement("button");
    head.className = "bname";
    head.textContent = name;
    head.title = b === 0 ? "Embeddings" : b === N_LAYER + 1 ? "Final norm, scores, pick" : `Layer ${b}`;
    head.onclick = () => jump(at.token, b === 0 ? 0 : b === N_LAYER + 1 ? ANCHORS[ANCHORS.length - 1] : layerStart(b - 1));
    el.append(head);
    const ticks = document.createElement("div");
    ticks.className = "ticks";
    const stages = b === 0 ? [0] : b === N_LAYER + 1 ? [STAGES_PER_TOKEN - 3, STAGES_PER_TOKEN - 2, STAGE_PICK] : LAYER_OPS.map((_, i) => layerStart(b - 1) + i);
    for (const s of stages) {
      const t = document.createElement("button");
      t.className = "tick" + (s === at.stage ? " cur" : "") + (STAGES[s].op === "attn" ? " attn" : "");
      t.title = STAGES[s].title;
      t.onclick = () => jump(at.token, s);
      ticks.append(t);
    }
    el.append(ticks);
    blocks.push(el);
  }
  box.replaceChildren(...blocks);
}

function renderStage() {
  const s = STAGES[at.stage];
  const t = at.token;
  const tr = traces[t];
  const where =
    s.kind === "embed" ? "Embedding" : s.kind === "layer" ? `Layer ${s.layer + 1} of ${N_LAYER} · step ${LAYER_OPS.findIndex((o) => o.op === s.op) + 1} of ${LAYER_OPS.length}` : "Output";
  $("where").innerHTML = `Token ${t + 1} of ${ids.length} · <span class="tokname"></span> · ${where}`;
  $("where").querySelector(".tokname").textContent = `“${piece(ids[t])}”`;
  $("stage-title").textContent = s.title;
  $("stage-explain").textContent = s.explain;
  const body = $("stage-body");
  body.replaceChildren();

  if (s.kind === "layer" && s.op === "attn") {
    const labels = ids.slice(0, t + 1).map(piece);
    const att = tr.layers[s.layer].att;
    body.append(attentionGrid(att, labels));
    const onFirst = att.filter((row) => t > 0 && row[0] > 0.5).length;
    if (onFirst >= 6) {
      const p = document.createElement("p");
      p.className = "pick-note";
      p.textContent = `${onFirst} of 12 heads put most of their weight on the first token. That's normal for GPT-2: a head with nothing useful to look for parks its attention there, as a kind of "no-op" (often called an attention sink).`;
      body.append(p);
    }
    return;
  }
  if (s.kind === "logits") {
    const L = logits[t];
    const top = topK(L, 10);
    body.append(
      bars(top.map((id) => ({ label: piece(id), value: L[id] - L[top[9]] + 1e-6, display: L[id].toFixed(2) }))),
      Object.assign(document.createElement("p"), {
        className: "muted small",
        textContent: "The 10 highest of 50,257 scores. Bars are scaled to the gap above the 10th score.",
      }),
    );
    return;
  }
  if (s.kind === "pick") {
    const p = softmax(logits[t], temperature());
    const top = topK(p, 10);
    const given = t + 1 < promptLength ? ids[t + 1] : null;
    const chosen = t + 1 < ids.length ? ids[t + 1] : null;
    const items = top.map((id) => ({
      label: piece(id),
      value: p[id],
      display: `${(100 * p[id]).toFixed(p[id] < 0.001 ? 3 : 1)}%`,
      mark: id === chosen ? (given !== null ? "given" : "chosen") : undefined,
    }));
    if (chosen !== null && !top.includes(chosen))
      items.push({ label: piece(chosen), value: p[chosen], display: `${(100 * p[chosen]).toFixed(3)}%`, mark: given !== null ? "given" : "chosen" });
    body.append(bars(items));
    const note = document.createElement("p");
    note.className = "pick-note";
    if (given !== null) {
      const rank = [...p].filter((x) => x > p[given]).length + 1;
      note.textContent = `The prompt continues with “${piece(given)}”, which the model ranked #${rank.toLocaleString()} (${pct(p[given])}). It's fed in as the next input regardless of the guess.`;
    } else if (chosen !== null) {
      note.textContent = `“${piece(chosen)}” was chosen and becomes the next input. Step forward to follow it.`;
    } else {
      note.textContent = `Step forward to choose the next token (${$("mode").value === "top" ? "the top choice" : `a random draw at temperature ${temperature().toFixed(1)}`}) and run it through the model.`;
    }
    body.append(note);
    return;
  }
  const vecs = stageVectors(tr, at.stage);
  const grid = document.createElement("div");
  grid.className = "vecs";
  // Vectors that are added together share a colour scale so the sum reads honestly.
  const shared = s.op === "add1" || s.op === "add2" || s.op === "gelu" || s.kind === "embed" ? Math.max(...vecs.map((x) => quick(x.v))) : undefined;
  for (const x of vecs) {
    const pickable = x.v.length === 768;
    grid.append(vectorGrid(x.name, x.v, { heads: x.heads, scale: shared, mark: pickable ? selectedDim ?? undefined : undefined, onPick: pickable ? (i) => followDim(i) : undefined }));
  }
  const hint = document.createElement("p");
  hint.className = "muted small";
  hint.textContent = "Hover a cell for its value. Click a cell in a 768-number grid to follow that coordinate through the whole model (below).";
  body.append(hint);
  body.append(grid);
}

function quick(v) {
  const a = Float32Array.from(v, Math.abs).sort();
  return a[Math.floor(a.length * 0.99)] || 1;
}

function render() {
  renderTokens();
  renderTrack();
  renderStage();
  renderView();
  return render3D();
}

// ── 3D ──────────────────────────────────────────────────────────────────────────────────────
let scene3d = null;
let loading3d = null;
let show3d = localStorage.getItem("spectromodel.3d") !== "off";
let mode3d = localStorage.getItem("spectromodel.3dmode") === "board" ? "board" : "model";

async function render3D() {
  $("toggle-3d").textContent = show3d ? "Hide 3D" : "Show 3D";
  $("three").classList.toggle("hidden", !show3d);
  $("note-model").classList.toggle("hidden", !show3d || mode3d !== "model");
  $("note-board").classList.toggle("hidden", !show3d || mode3d !== "board");
  $("mode-model").classList.toggle("on", mode3d === "model");
  $("mode-board").classList.toggle("on", mode3d === "board");
  document.querySelectorAll(".three-controls .seg, #reset-view").forEach((e) => e.classList.toggle("hidden", !show3d));
  document.querySelectorAll(".board-only").forEach((e) => e.classList.toggle("hidden", !show3d || mode3d !== "board"));
  if (!show3d || !traces.length) return;
  if (!scene3d) {
    loading3d ??= import("./scene3d.js").then(({ Scene3D }) => {
      try {
        scene3d = new Scene3D($("three"), { onJump: (t, st) => jump(t, st) });
        scene3d.follow = $("follow").checked;
        scene3d.setMode(mode3d);
      } catch (err) {
        $("three").textContent = `3D isn't available in this browser (${err.message}).`;
      }
    });
    await loading3d;
    if (!scene3d) return;
  }
  const labels = ids.map(piece);
  scene3d.setRun({ generation, ids, labels, traces, promptLength });
  scene3d.setCursor({ token: at.token, stage: at.stage, traces, labels, logits, piece, topK, softmax, by: $("by").value });
  scene3d.start();
}

$("toggle-3d").onclick = () => {
  show3d = !show3d;
  localStorage.setItem("spectromodel.3d", show3d ? "on" : "off");
  render3D();
};
$("follow").onchange = () => {
  if (scene3d) {
    scene3d.follow = $("follow").checked;
    scene3d.resetView();
  }
};
$("reset-view").onclick = () => scene3d?.resetView();
function setMode3d(m) {
  mode3d = m;
  localStorage.setItem("spectromodel.3dmode", m);
  scene3d?.setMode(m);
  render3D();
}
$("mode-model").onclick = () => setMode3d("model");
$("mode-board").onclick = () => setMode3d("board");


// ── phase 3 views ───────────────────────────────────────────────────────────────────────────
const VIEW_TEXT = {
  lens:
    "What would GPT-2 predict if it stopped early? Each row reads the residual stream after that layer through the final norm and the output scores, as if it were the last layer (a technique called the logit lens). The lines track the final answer, and the real next token when it differs, through the layers.",
  overview:
    "How much each layer changed each token. Every column is a token; every layer has two rows, for its attention update and its feed-forward update. Brighter means a bigger change. Click a cell to jump there.",
  inspect:
    "The residual stream has 768 coordinates. Pick one and follow it from the embedding to the last layer: each rise or fall is an update written by one attention or feed-forward step. A few coordinates in GPT-2 carry unusually large values; the largest ones for this token are listed below.",
};

function followDim(i) {
  selectedDim = i;
  activeView = "inspect";
  render();
  document.querySelector(".views").scrollIntoView({ behavior: "smooth", block: "start" });
}

function curBlockRow() {
  const s = STAGES[at.stage];
  return s.kind === "embed" ? 0 : s.kind === "layer" ? s.layer + 1 : 12;
}

async function renderView() {
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.view === activeView));
  $("view-explain").textContent = VIEW_TEXT[activeView];
  const body = $("view-body");
  const t = at.token;
  const labels = ids.map(piece);
  if (activeView === "overview") {
    const s = STAGES[at.stage];
    const kind = s.kind === "layer" && LAYER_OPS.findIndex((o) => o.op === s.op) <= 5 ? "attn" : "mlp";
    body.replaceChildren(
      overviewView({
        traces, labels,
        cur: { token: t, layer: s.kind === "layer" ? s.layer : -1, kind },
        onJump: (tok, l, k) => jump(tok, layerStart(l) + (k === "attn" ? 4 : 9)),
      }),
    );
    const note = document.createElement("p");
    note.className = "muted small";
    note.textContent = "In the first token's column, the feed-forward rows are usually the brightest and the attention rows the darkest: the first token can only attend to itself, and GPT-2 writes very large values into it, which helps it serve as the attention sink. The colour scale ignores that column so the rest stays readable.";
    body.append(note);
    return;
  }
  if (activeView === "inspect") {
    const final = traces[t].layers[11].residOut;
    if (selectedDim === null) selectedDim = largestDims(final, 1)[0];
    const pick = document.createElement("div");
    pick.className = "row dimpick";
    pick.innerHTML = `<label class="opt">Coordinate <input id="dim" type="number" min="0" max="767" value="${selectedDim}"></label><span class="muted small">Largest for “</span>`;
    pick.querySelector(".muted").textContent = `Largest for “${labels[t]}” after layer 12:`;
    for (const d of largestDims(final, 6)) {
      const b = document.createElement("button");
      b.className = "dimchip" + (d === selectedDim ? " cur" : "");
      b.textContent = `${d} (${final[d].toFixed(0)})`;
      b.onclick = () => followDim(d);
      pick.append(b);
    }
    pick.querySelector("#dim").onchange = (e) => {
      const d = Math.max(0, Math.min(767, Math.round(Number(e.target.value) || 0)));
      followDim(d);
    };
    body.replaceChildren(pick, inspectorView({ traces, labels, token: t, dim: selectedDim }));
    return;
  }
  // Logit lens, computed in the worker and cached per token.
  const key = `${generation}:${t}`;
  const top1 = topK(logits[t], 1)[0];
  const targets = [{ id: top1, label: piece(top1), kind: "final prediction" }];
  if (t + 1 < ids.length && ids[t + 1] !== top1) targets.push({ id: ids[t + 1], label: piece(ids[t + 1]), kind: t + 1 < promptLength ? "next in prompt" : "chosen" });
  const extra = tracked.get(t);
  if (extra !== undefined && !targets.some((x) => x.id === extra)) targets.push({ id: extra, label: piece(extra), kind: "tracked" });
  const want = `${key}:${targets.map((x) => x.id).join(",")}`;
  let results = lensCache.get(want);
  if (!results) {
    body.replaceChildren(Object.assign(document.createElement("p"), { className: "muted", textContent: `Reading the stream after every layer for “${labels[t]}”…` }));
    const gen = generation;
    const m = await call({ type: "lens", vectors: lensVectors(traces[t]), targets: targets.map((x) => x.id), k: 5 });
    if (gen !== generation || m.type !== "lensed") return;
    results = m.results;
    lensCache.set(want, results);
    if (at.token !== t || activeView !== "lens") return; // moved on meanwhile; the cache keeps it
  }
  body.replaceChildren(
    lensView({
      results, targets, piece, curRow: curBlockRow(),
      onTrack: (id) => {
        tracked.set(t, id);
        renderView();
      },
    }),
  );
  // The earliest layer from which the final answer stays on top.
  let first = results.length - 1;
  while (first > 0 && results[first - 1].targets[0].rank === 1) first--;
  const note = document.createElement("p");
  note.className = "pick-note";
  note.textContent =
    first === 12
      ? `“${targets[0].label}” only becomes the top guess at the very last layer.`
      : first === 0
        ? `“${targets[0].label}” is the top guess straight from the embedding, before any layer has run, and stays there.`
        : `“${targets[0].label}” becomes the top guess after layer ${first} and stays there to the end.`;
  const how = document.createElement("p");
  how.className = "muted small";
  how.textContent = "Click any guess in the table to track it as a line too.";
  body.append(note, how);
}

document.querySelectorAll(".tab").forEach((b) => {
  b.onclick = () => {
    activeView = b.dataset.view;
    renderView();
  };
});

// ── controls ────────────────────────────────────────────────────────────────────────────────
$("run").onclick = run;
$("prompt").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    run();
  }
});
$("back").onclick = () => (stop(), go($("by").value, -1));
$("fwd").onclick = () => (stop(), go($("by").value, 1));
$("first").onclick = () => (stop(), jump(0, 0));
$("last").onclick = () => (stop(), jump(ids.length - 1, STAGE_PICK));
$("play").onclick = play;
$("temp").oninput = () => {
  $("temp-val").textContent = temperature().toFixed(1);
  if (STAGES[at.stage].kind === "pick") renderStage();
};
$("mode").onchange = () => {
  $("temp-wrap").classList.toggle("dim", $("mode").value === "top");
  if (STAGES[at.stage].kind === "pick") renderStage();
};
$("temp-wrap").classList.add("dim");

document.addEventListener("keydown", (e) => {
  if (e.target instanceof Element && e.target.closest("textarea, input, select")) return;
  if (!ids.length) return;
  const by = e.shiftKey ? "layer" : $("by").value;
  if (e.key === "ArrowRight") (stop(), go(by, 1));
  else if (e.key === "ArrowLeft") (stop(), go(by, -1));
  else if (e.key === " ") (e.preventDefault(), play());
  else if (e.key === "Home") (stop(), jump(0, 0));
  else if (e.key === "End") (stop(), jump(ids.length - 1, STAGE_PICK));
  else if (e.key === "Escape" && scene3d && mode3d === "model") scene3d.up();
  else return;
  e.preventDefault();
});

// ── tour and glossary ───────────────────────────────────────────────────────────────────────
const tour = new Tour({
  runPrompt: async (text) => {
    $("prompt").value = text;
    await run();
  },
  hasExample: (text) => $("prompt").value === text && promptLength > 0 && tokenizer.decode(ids.slice(0, promptLength)) === text,
  jump: async (t, st) => {
    stop();
    await jump(Math.min(t, ids.length - 1), st);
  },
  setBy: (v) => ($("by").value = v),
  setView: async (v) => {
    activeView = v;
    await renderView();
  },
  show3d: async () => {
    if (!show3d) {
      show3d = true;
      localStorage.setItem("spectromodel.3d", "on");
    }
    if (mode3d !== "model") {
      mode3d = "model";
      localStorage.setItem("spectromodel.3dmode", "model");
      scene3d?.setMode("model");
    }
    await render3D();
  },
  level3d: (layer, split = false) => scene3d?.openAt(layer, split),
  track: (t, id) => tracked.set(t, id),
  facts: () => {
    const t = Math.min(4, ids.length - 1);
    const p = softmax(logits[t], 1);
    const top = topK(p, 5).map((id) => ({ w: piece(id), p: `${(100 * p[id]).toFixed(1)}%` }));
    const att = traces[t]?.layers[9]?.att ?? [];
    const heads10 = [];
    att.forEach((row, h) => {
      let best = 0;
      for (let j = 1; j < row.length; j++) if (row[j] > row[best]) best = j;
      if (best !== 0 && row[best] > 0.3) heads10.push({ head: h + 1, word: piece(ids[best]), p: `${Math.round(100 * row[best])}%` });
    });
    return { top, heads10 };
  },
  layerStart,
  attnStage: (l) => layerStart(l) + 2,
  pick: STAGE_PICK,
  encode: (text) => tokenizer.encode(text),
});

$("tour-btn").onclick = () => {
  $("welcome").classList.add("hidden");
  tour.start(0);
};
$("glossary-btn").onclick = () => openGlossary();
$("welcome-go").onclick = () => {
  $("welcome").classList.add("hidden");
  tour.start(0);
};
$("welcome-x").onclick = () => {
  $("welcome").classList.add("hidden");
  localStorage.setItem("spectromodel.toured", "1");
};
if (!localStorage.getItem("spectromodel.toured")) $("welcome").classList.remove("hidden");

// ── start ───────────────────────────────────────────────────────────────────────────────────
const [vocab, merges] = await Promise.all([
  fetch(new URL("../model/vocab.json", import.meta.url)).then((r) => r.json()),
  fetch(new URL("../model/merges.txt", import.meta.url)).then((r) => r.text()),
]);
tokenizer = new Tokenizer(vocab, merges);
worker.postMessage({ type: "load" });
