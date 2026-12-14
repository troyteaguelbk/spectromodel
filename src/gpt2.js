// GPT-2 small, written out step by step so every intermediate value can be shown.
//
// One call to step() runs one token through the model and appends its keys and values to the
// cache, exactly like real generation. With { trace: true } it also returns every vector the
// token produced on the way: embeddings, each layer's normalized input, queries, keys, values,
// attention weights per head, the MLP's hidden layer, and the residual stream after each half
// of each layer.
//
// Weights stay as float16 (half the download, half the memory) and are widened through a
// 65,536-entry lookup table as they are used. All arithmetic is float32.

const F16 = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const f = h & 0x3ff;
    if (e === 0) t[h] = s * f * 2 ** -24;
    else if (e === 31) t[h] = f ? NaN : s * Infinity;
    else t[h] = s * (1 + f / 1024) * 2 ** (e - 15);
  }
  return t;
})();

export class GPT2 {
  /**
   * @param {object} manifest  model/manifest.json
   * @param {(file: string) => Promise<ArrayBuffer>} getPart
   * @param {(loadedBytes: number, totalBytes: number) => void} [onProgress]
   */
  static async load(manifest, getPart, onProgress) {
    const total = manifest.parts.reduce((n, p) => n + p.bytes, 0);
    const blob = new Uint8Array(total);
    let at = 0;
    for (const part of manifest.parts) {
      const buf = new Uint8Array(await getPart(part.file));
      if (buf.byteLength !== part.bytes) throw new Error(`${part.file}: expected ${part.bytes} bytes, got ${buf.byteLength}`);
      blob.set(buf, at);
      at += buf.byteLength;
      onProgress?.(at, total);
    }
    return new GPT2(manifest, new Uint16Array(blob.buffer));
  }

  constructor(manifest, halfs) {
    this.manifest = manifest;
    this.cfg = manifest.config;
    this.w = halfs;
    this.t = new Map(manifest.tensors.map((x) => [x.name, x]));
    const c = this.cfg;
    this.d = c.n_embd;
    this.nHead = c.n_head;
    this.dHead = c.n_embd / c.n_head;
    this.nLayer = c.n_layer;
    this.vocab = c.vocab_size;
    this.eps = c.layer_norm_epsilon;
    this.dFF = 4 * c.n_embd;
    // Small vectors (biases and norm gains) are widened once.
    this.f32 = new Map();
    for (const x of manifest.tensors) {
      if (x.shape.length === 1) this.f32.set(x.name, this.widen(x));
    }
  }

  widen(x) {
    const out = new Float32Array(x.size);
    for (let i = 0; i < x.size; i++) out[i] = F16[this.w[x.offset + i]];
    return out;
  }

  vec(name) {
    return this.f32.get(name);
  }

  /** A row of a 2-D tensor, widened (e.g. one token's embedding). */
  row(name, r) {
    const x = this.t.get(name);
    const n = x.shape[1];
    const out = new Float32Array(n);
    const base = x.offset + r * n;
    for (let i = 0; i < n; i++) out[i] = F16[this.w[base + i]];
    return out;
  }

  /** y = x · W + b for a Conv1D weight W of shape [in, out]. */
  linear(x, wName, bName) {
    const W = this.t.get(wName);
    const [nIn, nOut] = W.shape;
    const y = new Float32Array(this.vec(bName));
    const w = this.w;
    for (let i = 0; i < nIn; i++) {
      const xi = x[i];
      if (xi === 0) continue;
      const base = W.offset + i * nOut;
      for (let j = 0; j < nOut; j++) y[j] += xi * F16[w[base + j]];
    }
    return y;
  }

  layerNorm(x, gName, bName) {
    const g = this.vec(gName);
    const b = this.vec(bName);
    const n = x.length;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += x[i];
    mean /= n;
    let v = 0;
    for (let i = 0; i < n; i++) v += (x[i] - mean) ** 2;
    v /= n;
    const inv = 1 / Math.sqrt(v + this.eps);
    const y = new Float32Array(n);
    for (let i = 0; i < n; i++) y[i] = (x[i] - mean) * inv * g[i] + b[i];
    return y;
  }

  /** Scores for every vocabulary entry: dot product with each token embedding (tied head). */
  unembed(h) {
    const E = this.t.get("wte.weight");
    const d = this.d;
    const logits = new Float32Array(this.vocab);
    const w = this.w;
    for (let v = 0; v < this.vocab; v++) {
      const base = E.offset + v * d;
      let s = 0;
      for (let i = 0; i < d; i++) s += h[i] * F16[w[base + i]];
      logits[v] = s;
    }
    return logits;
  }

  /** What the model would predict if the residual stream x were the final layer's output. */
  lens(x) {
    return this.unembed(this.layerNorm(x, "ln_f.weight", "ln_f.bias"));
  }

  /**
   * Logit lens: read a residual-stream vector as if it were the final layer's output.
   * Returns the top-k tokens with probabilities, and the probability and rank of each target.
   */
  lensRead(x, { k = 5, targets = [] } = {}) {
    const z = this.lens(x);
    const p = softmax(z);
    const top = topK(p, k).map((id) => ({ id, p: p[id] }));
    const t = targets.map((id) => {
      let rank = 1;
      for (let i = 0; i < z.length; i++) if (z[i] > z[id]) rank++;
      return { id, p: p[id], rank };
    });
    return { top, targets: t };
  }

  newState() {
    const n = this.cfg.n_positions;
    return {
      pos: 0,
      tokens: [],
      k: Array.from({ length: this.nLayer }, () => new Float32Array(n * this.d)),
      v: Array.from({ length: this.nLayer }, () => new Float32Array(n * this.d)),
    };
  }

  /**
   * Run one token at the next position.
   * @returns {{ logits: Float32Array, trace?: object }}
   */
  step(state, token, { trace = false } = {}) {
    const { d, nHead, dHead } = this;
    const pos = state.pos;
    if (pos >= this.cfg.n_positions) throw new Error("context is full (1,024 tokens)");
    const tok = this.row("wte.weight", token);
    const posv = this.row("wpe.weight", pos);
    let x = new Float32Array(d);
    for (let i = 0; i < d; i++) x[i] = tok[i] + posv[i];
    const T = trace ? { token, pos, tokEmb: tok, posEmb: posv, x0: x.slice(), layers: [] } : null;
    const scale = 1 / Math.sqrt(dHead);
    const n = pos + 1;

    for (let l = 0; l < this.nLayer; l++) {
      const p = `h.${l}.`;
      const residIn = x;
      const ln1 = this.layerNorm(x, p + "ln_1.weight", p + "ln_1.bias");
      const qkv = this.linear(ln1, p + "attn.c_attn.weight", p + "attn.c_attn.bias");
      const q = qkv.subarray(0, d);
      const k = qkv.subarray(d, 2 * d);
      const v = qkv.subarray(2 * d, 3 * d);
      const K = state.k[l];
      const V = state.v[l];
      K.set(k, pos * d);
      V.set(v, pos * d);

      const z = new Float32Array(d);
      const att = trace ? [] : null;
      for (let h = 0; h < nHead; h++) {
        const o = h * dHead;
        const s = new Float32Array(n);
        let max = -Infinity;
        for (let t = 0; t < n; t++) {
          let dot = 0;
          const kb = t * d + o;
          for (let i = 0; i < dHead; i++) dot += q[o + i] * K[kb + i];
          s[t] = dot * scale;
          if (s[t] > max) max = s[t];
        }
        let sum = 0;
        for (let t = 0; t < n; t++) {
          s[t] = Math.exp(s[t] - max);
          sum += s[t];
        }
        for (let t = 0; t < n; t++) {
          s[t] /= sum;
          const vb = t * d + o;
          const a = s[t];
          for (let i = 0; i < dHead; i++) z[o + i] += a * V[vb + i];
        }
        if (att) att.push(s);
      }
      const attnOut = this.linear(z, p + "attn.c_proj.weight", p + "attn.c_proj.bias");
      const residMid = new Float32Array(d);
      for (let i = 0; i < d; i++) residMid[i] = residIn[i] + attnOut[i];

      const ln2 = this.layerNorm(residMid, p + "ln_2.weight", p + "ln_2.bias");
      const pre = this.linear(ln2, p + "mlp.c_fc.weight", p + "mlp.c_fc.bias");
      const act = new Float32Array(pre.length);
      for (let i = 0; i < pre.length; i++) {
        const u = pre[i];
        act[i] = 0.5 * u * (1 + Math.tanh(0.7978845608028654 * (u + 0.044715 * u * u * u)));
      }
      const mlpOut = this.linear(act, p + "mlp.c_proj.weight", p + "mlp.c_proj.bias");
      const residOut = new Float32Array(d);
      for (let i = 0; i < d; i++) residOut[i] = residMid[i] + mlpOut[i];

      if (T) {
        T.layers.push({
          residIn, ln1, q: q.slice(), k: k.slice(), v: v.slice(), att, z, attnOut, residMid,
          ln2, mlpPre: pre, mlpAct: act, mlpOut, residOut,
        });
      }
      x = residOut;
    }

    const final = this.layerNorm(x, "ln_f.weight", "ln_f.bias");
    const logits = this.unembed(final);
    state.pos++;
    state.tokens.push(token);
    if (T) {
      T.final = final;
      T.residFinal = x;
    }
    return { logits, trace: T ?? undefined };
  }
}

/** Probabilities at a temperature (T = 1 is the model's own distribution). */
export function softmax(logits, temperature = 1) {
  let max = -Infinity;
  for (const z of logits) if (z > max) max = z;
  const p = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    p[i] = Math.exp((logits[i] - max) / temperature);
    sum += p[i];
  }
  for (let i = 0; i < p.length; i++) p[i] /= sum;
  return p;
}

/** Indices of the k largest values, largest first. */
export function topK(values, k = 10) {
  const best = [];
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (best.length < k) {
      best.push(i);
      best.sort((a, b) => values[b] - values[a]);
    } else if (v > values[best[k - 1]]) {
      best[k - 1] = i;
      best.sort((a, b) => values[b] - values[a]);
    }
  }
  return best;
}
