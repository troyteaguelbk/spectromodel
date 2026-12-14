// Runs the model off the page's main thread so the interface stays responsive.
//
// Every request carries an id (rid) that its reply echoes.
//   { type: "load" }                       → progress…, ready
//   { type: "reset" }                      → reset
//   { type: "step", id, trace }            → stepped { id, pos, logits, ms, trace? }
//   { type: "lens", vectors, targets, k }  → lensed { results: [{ top, targets }] }
// Errors come back as { type: "error", message }.

import { GPT2 } from "./gpt2.js";

const CACHE = "spectromodel-weights-v1";
let model = null;
let state = null;

async function getPart(base, file, onBytes) {
  const url = new URL(file, base).href;
  let cache = null;
  try {
    cache = await caches.open(CACHE);
    const hit = await cache.match(url);
    if (hit) {
      const buf = await hit.arrayBuffer();
      onBytes(buf.byteLength);
      return buf;
    }
  } catch {
    cache = null; // Cache Storage needs a secure context; plain fetch still works.
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${file}: HTTP ${res.status}`);
  const reader = res.body.getReader();
  const chunks = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    n += value.byteLength;
    onBytes(value.byteLength);
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const c of chunks) {
    out.set(c, o);
    o += c.byteLength;
  }
  if (cache) await cache.put(url, new Response(out.slice().buffer));
  return out.buffer;
}

self.onmessage = async (e) => {
  const msg = e.data;
  const rid = msg.rid;
  try {
    if (msg.type === "load") {
      const base = new URL("../model/", import.meta.url);
      const manifest = await (await fetch(new URL("manifest.json", base))).json();
      const total = manifest.parts.reduce((s, p) => s + p.bytes, 0);
      let loaded = 0;
      const bump = (b) => {
        loaded += b;
        self.postMessage({ type: "progress", loaded, total });
      };
      model = await GPT2.load(manifest, (f) => getPart(base, f, bump));
      state = model.newState();
      self.postMessage({ type: "ready", rid, config: model.cfg });
    } else if (msg.type === "reset") {
      state = model.newState();
      self.postMessage({ type: "reset", rid });
    } else if (msg.type === "step") {
      const t0 = performance.now();
      const { logits, trace } = model.step(state, msg.id, { trace: !!msg.trace });
      const ms = performance.now() - t0;
      self.postMessage({ type: "stepped", rid, id: msg.id, pos: state.pos - 1, logits, ms, trace }, [logits.buffer]);
    } else if (msg.type === "lens") {
      const results = msg.vectors.map((x) => model.lensRead(x, { k: msg.k ?? 5, targets: msg.targets ?? [] }));
      self.postMessage({ type: "lensed", rid, results });
    }
  } catch (err) {
    self.postMessage({ type: "error", rid, message: String(err?.message ?? err) });
  }
};
