// Checks the JavaScript engine against Hugging Face transformers (tests/reference.py).
// Run: npm test
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { GPT2, topK } from "../src/gpt2.js";
import { Tokenizer } from "../src/tokenizer.js";

const root = new URL("../", import.meta.url);
const read = (p) => readFileSync(new URL(p, root));
const manifest = JSON.parse(read("model/manifest.json"));
const ref = JSON.parse(read("tests/reference/reference.json"));
const tokenizer = new Tokenizer(JSON.parse(read("model/vocab.json")), read("model/merges.txt").toString("utf8"));
const model = await GPT2.load(manifest, async (f) => {
  const b = read(`model/${f}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
});

const close = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)), `${what}: ${a} vs ${b}`);

test("tokenizer matches GPT-2's", () => {
  for (const c of ref.tokenizer) {
    // The reference tokenizer treats <|endoftext|> as a special token; this one encodes text only.
    if (c.text === "<|endoftext|>") continue;
    assert.deepEqual(tokenizer.encode(c.text), c.ids, JSON.stringify(c.text));
    assert.equal(tokenizer.decode(c.ids), c.text);
  }
});

for (const [name, p] of Object.entries(ref.prompts)) {
  test(`forward pass matches: ${name}`, () => {
    assert.deepEqual(tokenizer.encode(p.text), p.ids);
    const state = model.newState();
    let out;
    const t0 = performance.now();
    for (const id of p.ids) out = model.step(state, id, { trace: true });
    const ms = (performance.now() - t0) / p.ids.length;
    const tr = out.trace;
    const h = p.half;

    // Residual stream at the last position: embedding, then after each layer.
    const resid = [tr.x0, ...tr.layers.map((l) => l.residOut)];
    for (let i = 0; i < 12; i++) {
      const v = resid[i];
      const norm = Math.hypot(...v);
      close(norm, h.resid[i].norm, 1e-4, `${name} resid ${i} norm`);
      h.resid[i].first.forEach((x, j) => close(v[j], x, 2e-3, `${name} resid ${i}[${j}]`));
    }
    close(Math.hypot(...tr.final), h.resid[12].norm, 1e-4, `${name} final norm`);
    h.att_l0_h0.forEach((a, t) => close(tr.layers[0].att[0][t], a, 1e-4, `${name} att L0H0[${t}]`));
    h.att_l11_h5.forEach((a, t) => close(tr.layers[11].att[5][t], a, 1e-4, `${name} att L11H5[${t}]`));

    // Top-10 next tokens and their scores.
    const top = topK(out.logits, 10);
    assert.deepEqual(top.slice(0, 5), h.top.slice(0, 5).map((x) => x.id), `${name} top-5 order`);
    h.top.forEach((x) => close(out.logits[x.id], x.logit, 1e-4, `${name} logit ${x.id}`));

    // Every one of the 50,257 scores, when the reference file is present.
    const bin = `tests/reference/${name}-half.bin`;
    if (existsSync(new URL(bin, root))) {
      const b = read(bin);
      const full = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
      let worst = 0;
      for (let i = 0; i < full.length; i++) worst = Math.max(worst, Math.abs(full[i] - out.logits[i]));
      assert.ok(worst < 2e-3, `${name}: largest logit difference ${worst}`);
      console.log(`  ${name}: ${p.ids.length} tokens, ${ms.toFixed(0)} ms/token, largest logit difference ${worst.toExponential(1)}`);
    }

    // Greedy continuation, reusing the cache.
    const gen = [];
    let next = top[0];
    for (let i = 0; i < p.greedy8.length; i++) {
      gen.push(next);
      next = topK(model.step(state, next).logits, 1)[0];
    }
    assert.deepEqual(gen, p.greedy8, `${name} greedy continuation`);
  });
}

test("trace is self-consistent", () => {
  const state = model.newState();
  let tr;
  for (const id of tokenizer.encode("One two three four")) tr = model.step(state, id, { trace: true }).trace;
  const sum = (a, b) => a.map((x, i) => x + b[i]);
  for (const L of tr.layers) {
    sum(L.residIn, L.attnOut).forEach((x, i) => close(L.residMid[i], x, 1e-6, "residMid = residIn + attnOut"));
    sum(L.residMid, L.mlpOut).forEach((x, i) => close(L.residOut[i], x, 1e-6, "residOut = residMid + mlpOut"));
    for (const row of L.att) {
      assert.equal(row.length, 4);
      close(row.reduce((a, b) => a + b, 0), 1, 1e-5, "attention row sums to 1");
    }
  }
  tr.layers.slice(1).forEach((L, l) => assert.deepEqual(L.residIn, tr.layers[l].residOut));
});

test("logit lens on the last layer equals the real prediction", () => {
  const state = model.newState();
  let out;
  for (const id of tokenizer.encode("The capital of France is")) out = model.step(state, id, { trace: true });
  const last = out.trace.layers[11].residOut;
  const top1 = topK(out.logits, 1)[0];
  const r = model.lensRead(last, { k: 3, targets: [top1] });
  assert.equal(r.top[0].id, top1);
  assert.equal(r.targets[0].rank, 1);
  const early = model.lensRead(out.trace.layers[0].residOut, { targets: [top1] });
  assert.ok(early.targets[0].rank >= 1);
});
