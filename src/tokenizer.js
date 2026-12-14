// GPT-2 byte-level BPE tokenizer.
//
// Text is split into pre-tokens by GPT-2's regex. Each pre-token's UTF-8 bytes are mapped to
// printable characters (bytesToUnicode), then adjacent pieces are merged in merge-rank order
// until no listed pair remains. Each final piece is looked up in the vocabulary.

const PATTERN = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

function bytesToUnicode() {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const map = new Map();
  bs.forEach((b, i) => map.set(b, String.fromCharCode(cs[i])));
  return map;
}

export class Tokenizer {
  /** @param {Record<string, number>} vocab  @param {string} mergesText */
  constructor(vocab, mergesText) {
    this.encoder = new Map(Object.entries(vocab));
    this.decoder = new Map([...this.encoder].map(([k, v]) => [v, k]));
    this.byteEncoder = bytesToUnicode();
    this.byteDecoder = new Map([...this.byteEncoder].map(([k, v]) => [v, k]));
    this.ranks = new Map();
    const lines = mergesText.split("\n");
    let rank = 0;
    for (const line of lines) {
      if (!line || line.startsWith("#version")) continue;
      this.ranks.set(line, rank++);
    }
    this.cache = new Map();
    this.utf8 = new TextEncoder();
    this.utf8dec = new TextDecoder("utf-8", { fatal: false });
    this.eot = this.encoder.get("<|endoftext|>");
  }

  bpe(piece) {
    const hit = this.cache.get(piece);
    if (hit) return hit;
    let word = [...piece];
    while (word.length > 1) {
      let best = -1;
      let bestRank = Infinity;
      for (let i = 0; i < word.length - 1; i++) {
        const r = this.ranks.get(word[i] + " " + word[i + 1]);
        if (r !== undefined && r < bestRank) {
          bestRank = r;
          best = i;
        }
      }
      if (best < 0) break;
      const a = word[best];
      const b = word[best + 1];
      const merged = [];
      for (let i = 0; i < word.length; ) {
        if (i < word.length - 1 && word[i] === a && word[i + 1] === b) {
          merged.push(a + b);
          i += 2;
        } else {
          merged.push(word[i]);
          i += 1;
        }
      }
      word = merged;
    }
    this.cache.set(piece, word);
    return word;
  }

  /** @returns {number[]} */
  encode(text) {
    const ids = [];
    for (const m of text.matchAll(PATTERN)) {
      const bytes = this.utf8.encode(m[0]);
      let mapped = "";
      for (const b of bytes) mapped += this.byteEncoder.get(b);
      for (const p of this.bpe(mapped)) ids.push(this.encoder.get(p));
    }
    return ids;
  }

  /** The raw bytes of one token (a token can be part of a multi-byte character). */
  tokenBytes(id) {
    const s = this.decoder.get(id);
    if (s === undefined) return new Uint8Array();
    return Uint8Array.from([...s].map((c) => this.byteDecoder.get(c)));
  }

  /** Text for one token on its own; partial UTF-8 shows as U+FFFD. */
  piece(id) {
    if (id === this.eot) return "<|endoftext|>";
    return this.utf8dec.decode(this.tokenBytes(id));
  }

  decode(ids) {
    const parts = ids.map((id) => this.tokenBytes(id));
    const all = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
    let o = 0;
    for (const p of parts) {
      all.set(p, o);
      o += p.length;
    }
    return this.utf8dec.decode(all);
  }
}
