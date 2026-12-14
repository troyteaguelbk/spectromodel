// Phase 1 interface: type a prompt, see its tokens, see and extend the next-token prediction.
import { Tokenizer } from "./tokenizer.js";
import { softmax, topK } from "./gpt2.js";

const $ = (id) => document.getElementById(id);
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

let tokenizer;
let ids = []; // tokens the model has consumed, in order
let lastLogits = null;
let busy = false;
let pending = null; // resolver for the step in flight

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "progress") {
    $("bar-fill").style.width = `${(100 * m.loaded) / m.total}%`;
    $("load-text").textContent = `${(m.loaded / 1e6).toFixed(0)} of ${(m.total / 1e6).toFixed(0)} MB`;
  } else if (m.type === "ready") {
    $("loading").classList.add("hidden");
    $("app").classList.remove("hidden");
    run();
  } else if (m.type === "stepped" || m.type === "reset") {
    pending?.(m);
  } else if (m.type === "error") {
    $("load-text").textContent = `Error: ${m.message}`;
    $("status").textContent = `Error: ${m.message}`;
    busy = false;
  }
};

const call = (msg) =>
  new Promise((resolve) => {
    pending = resolve;
    worker.postMessage(msg);
  });

async function step(id) {
  const m = await call({ type: "step", id });
  ids.push(id);
  lastLogits = m.logits;
  return m;
}

const show = (s) => s.replace(/ /g, "·").replace(/\n/g, "↵").replace(/\t/g, "⇥");

function renderTokens(newFrom = Infinity) {
  const box = $("tokens");
  box.replaceChildren(
    ...ids.map((id, i) => {
      const chip = document.createElement("span");
      chip.className = "chip" + (i >= newFrom ? " gen" : "");
      chip.innerHTML = `<b></b><i>${id}</i>`;
      chip.querySelector("b").textContent = show(tokenizer.piece(id));
      return chip;
    }),
  );
}

function renderPreds() {
  if (!lastLogits) return;
  const T = Number($("temp").value);
  const p = softmax(lastLogits, T);
  const top = topK(p, 10);
  const max = p[top[0]];
  $("preds").replaceChildren(
    ...top.map((id) => {
      const li = document.createElement("li");
      li.innerHTML = `<span class="tok"></span><span class="barw"><span class="barf"></span></span><span class="pct"></span>`;
      li.querySelector(".tok").textContent = show(tokenizer.piece(id));
      li.querySelector(".barf").style.width = `${(100 * p[id]) / max}%`;
      li.querySelector(".pct").textContent = `${(100 * p[id]).toFixed(p[id] < 0.001 ? 3 : 1)}%`;
      return li;
    }),
  );
}

async function guard(fn) {
  if (busy) return;
  busy = true;
  document.querySelectorAll("button").forEach((b) => (b.disabled = true));
  try {
    await fn();
  } finally {
    busy = false;
    document.querySelectorAll("button").forEach((b) => (b.disabled = false));
  }
}

function run() {
  return guard(async () => {
    const text = $("prompt").value;
    const want = tokenizer.encode(text);
    if (!want.length) return;
    if (want.length > 1000) {
      $("status").textContent = "That prompt is longer than GPT-2's 1,024-token window.";
      return;
    }
    await call({ type: "reset" });
    ids = [];
    let ms = 0;
    for (const id of want) {
      const m = await step(id);
      ms += m.ms;
      $("status").textContent = `Running token ${ids.length} of ${want.length}…`;
    }
    $("status").textContent = `${want.length} tokens · ${(ms / want.length).toFixed(0)} ms per token`;
    renderTokens();
    renderPreds();
    promptLength = ids.length;
  });
}

let promptLength = 0;

function pick(sample) {
  const T = Number($("temp").value);
  if (!sample) return topK(lastLogits, 1)[0];
  const p = softmax(lastLogits, T);
  let r = Math.random();
  for (let i = 0; i < p.length; i++) {
    r -= p[i];
    if (r <= 0) return i;
  }
  return p.length - 1;
}

function extend(n, sample) {
  return guard(async () => {
    for (let i = 0; i < n; i++) {
      if (ids.length >= 1024) break;
      const m = await step(pick(sample));
      $("status").textContent = `Added "${show(tokenizer.piece(m.id))}" · ${m.ms.toFixed(0)} ms`;
      $("prompt").value = tokenizer.decode(ids);
      renderTokens(promptLength);
      renderPreds();
    }
  });
}

$("run").onclick = run;
$("prompt").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) run();
});
$("add-top").onclick = () => extend(1, false);
$("add-sample").onclick = () => extend(1, true);
$("add-5").onclick = () => extend(5, false);
$("temp").oninput = () => {
  $("temp-val").textContent = Number($("temp").value).toFixed(1);
  renderPreds();
};

const [vocab, merges] = await Promise.all([
  fetch(new URL("../model/vocab.json", import.meta.url)).then((r) => r.json()),
  fetch(new URL("../model/merges.txt", import.meta.url)).then((r) => r.text()),
]);
tokenizer = new Tokenizer(vocab, merges);
worker.postMessage({ type: "load" });
