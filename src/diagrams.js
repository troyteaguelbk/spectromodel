// Small explanatory diagrams (inline SVG) shared by the tour and the glossary.
// Palette: cyan = positive / the stream, violet = attention, gold = the token being followed.

const C = { bg: "#12161e", line: "#2a303c", text: "#c5cad4", muted: "#8b93a3", cyan: "#5ad1c4", violet: "#a98cf0", gold: "#f0c36b" };
const svg = (w, h, body) => `<svg viewBox="0 0 ${w} ${h}" class="diag" role="img" xmlns="http://www.w3.org/2000/svg" font-family="Inter, system-ui, sans-serif">${body}</svg>`;
const t = (x, y, s, { size = 11, fill = C.text, anchor = "middle", weight = 400, mono = false } = {}) =>
  `<text x="${x}" y="${y}" font-size="${size}" fill="${fill}" text-anchor="${anchor}" font-weight="${weight}"${mono ? ' font-family="IBM Plex Mono, ui-monospace, monospace"' : ""}>${s}</text>`;
const box = (x, y, w, h, { fill = C.bg, stroke = C.line, r = 5 } = {}) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill}" stroke="${stroke}"/>`;
const arrow = (x1, y1, x2, y2, c = C.muted) =>
  `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c}" stroke-width="1.5" marker-end="url(#ah)"/>`;
const defs = `<defs><marker id="ah" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 Z" fill="${C.muted}"/></marker></defs>`;
const cells = (x, y, n, w, h, seed, { hue = "mix" } = {}) => {
  let s = "";
  let a = seed;
  for (let i = 0; i < n; i++) {
    a = (a * 9301 + 49297) % 233280;
    const r = a / 233280 - 0.5;
    const col = hue === "gold" ? C.gold : r > 0 ? C.cyan : C.violet;
    s += `<rect x="${x + i * w}" y="${y}" width="${w - 1}" height="${h}" fill="${col}" opacity="${(0.15 + Math.abs(r) * 1.6).toFixed(2)}"/>`;
  }
  return s;
};

export const DIAGRAMS = {
  pipeline: () =>
    svg(
      520, 110,
      defs +
        box(4, 38, 92, 34) + t(50, 59, "The capital of", { size: 10 }) +
        arrow(98, 55, 118, 55) +
        box(120, 38, 64, 34) + t(152, 59, "tokens") +
        arrow(186, 55, 206, 55) +
        box(208, 38, 70, 34, { stroke: C.cyan }) + t(243, 59, "embedding") +
        arrow(280, 55, 300, 55) +
        box(302, 28, 104, 54, { stroke: C.violet }) + t(354, 51, "12 layers", { weight: 600 }) + t(354, 67, "attention + FFN", { size: 9, fill: C.muted }) +
        arrow(408, 55, 428, 55) +
        box(430, 38, 86, 34, { stroke: C.gold }) + t(473, 59, "next token", { fill: C.gold }) +
        t(260, 102, "one token at a time, the same pipeline every time", { size: 10, fill: C.muted }),
    ),

  tokens: () => {
    const toks = [["The", 464], ["·capital", 3139], ["·of", 286], ["·France", 4881], ["·is", 318]];
    let x = 6, s = "";
    for (const [w, id] of toks) {
      const wd = 12 + w.length * 8.2;
      s += box(x, 14, wd, 40, { stroke: "#2f3a4d" }) + t(x + wd / 2, 33, w, { mono: true }) + t(x + wd / 2, 48, id, { size: 9, fill: C.muted, mono: true });
      x += wd + 6;
    }
    return svg(x + 4, 74, s + t((x + 4) / 2, 70, "· marks a leading space; it is part of the token", { size: 9.5, fill: C.muted }));
  },

  embedding: () =>
    svg(
      520, 130,
      defs +
        t(70, 14, "embedding table", { size: 10, fill: C.muted }) +
        box(10, 20, 120, 92) +
        [0, 1, 2, 3, 4, 5].map((r) => `<rect x="14" y="${25 + r * 14}" width="112" height="10" fill="${r === 3 ? C.gold : "#1f2633"}" opacity="${r === 3 ? 0.5 : 1}"/>`).join("") +
        t(70, 125, "row 318 = “ is”", { size: 9.5, fill: C.gold, mono: true }) +
        arrow(134, 66, 170, 66) +
        cells(174, 40, 20, 8, 14, 3) + t(254, 34, "token vector (768)", { size: 10, fill: C.muted }) +
        t(338, 51, "+", { size: 16 }) +
        cells(174, 76, 20, 8, 14, 11) + t(254, 104, "position 5 vector (768)", { size: 10, fill: C.muted }) +
        arrow(350, 66, 380, 66) +
        cells(384, 58, 16, 8, 16, 21) + t(448, 52, "residual stream", { size: 10, fill: C.cyan }),
    ),

  stream: () => {
    let s = defs + `<line x1="10" y1="60" x2="510" y2="60" stroke="${C.cyan}" stroke-width="4" opacity=".7"/>`;
    for (let i = 0; i < 6; i++) {
      const x = 40 + i * 78;
      s += box(x, 14, 56, 26, { stroke: C.violet }) + t(x + 28, 31, i < 5 ? `layer ${i < 4 ? i + 1 : "…"}` : "layer 12", { size: 10 });
      s += `<path d="M${x + 10} 40 C ${x + 10} 52, ${x + 6} 56, ${x + 4} 60" stroke="${C.muted}" fill="none"/>`;
      s += `<path d="M${x + 46} 40 C ${x + 46} 52, ${x + 50} 56, ${x + 52} 60" stroke="${C.gold}" fill="none" marker-end="url(#ah)"/>`;
      s += t(x + 52, 76, "+", { size: 13, fill: C.gold });
    }
    return svg(520, 96, s + t(260, 92, "each layer reads the stream and adds its update: nothing is overwritten", { size: 10, fill: C.muted }));
  },

  layer: () =>
    svg(
      520, 120,
      defs +
        `<line x1="6" y1="78" x2="514" y2="78" stroke="${C.cyan}" stroke-width="4" opacity=".7"/>` +
        box(40, 20, 64, 30) + t(72, 39, "norm") + arrow(104, 35, 122, 35) +
        box(124, 20, 92, 30, { stroke: C.violet }) + t(170, 39, "attention", { fill: C.violet }) +
        `<path d="M216 35 C 236 35, 240 62, 246 76" stroke="${C.gold}" fill="none" marker-end="url(#ah)"/>` + t(254, 72, "+", { size: 14, fill: C.gold }) +
        box(282, 20, 64, 30) + t(314, 39, "norm") + arrow(346, 35, 364, 35) +
        box(366, 20, 104, 30, { stroke: C.cyan }) + t(418, 39, "feed-forward", { fill: C.cyan }) +
        `<path d="M470 35 C 490 35, 494 62, 498 76" stroke="${C.gold}" fill="none" marker-end="url(#ah)"/>` + t(506, 72, "+", { size: 14, fill: C.gold }) +
        `<path d="M30 78 C 30 52, 36 40, 40 36" stroke="${C.muted}" fill="none"/>` +
        `<path d="M270 78 C 270 52, 276 40, 282 36" stroke="${C.muted}" fill="none"/>` +
        t(140, 104, "tokens share information", { size: 10, fill: C.violet }) +
        t(410, 104, "each token on its own", { size: 10, fill: C.cyan }),
    ),

  attention: () => {
    const words = ["The", "·capital", "·of", "·France", "·is"];
    const w = [0.62, 0.05, 0.03, 0.22, 0.08];
    let s = defs + t(60, 14, "query of “ is”", { size: 10, fill: C.gold }) + cells(14, 20, 12, 8, 12, 5, { hue: "gold" });
    words.forEach((wd, i) => {
      const y = 46 + i * 15;
      s += t(150, y + 10, wd, { size: 10, mono: true, anchor: "end" }) + cells(156, y, 8, 8, 11, 30 + i);
      s += `<rect x="${250}" y="${y}" width="${w[i] * 150}" height="11" fill="${C.violet}" opacity=".85"/>` + t(254 + w[i] * 150, y + 10, `${Math.round(w[i] * 100)}%`, { size: 9.5, anchor: "start", fill: C.muted });
    });
    s += t(188, 40, "keys", { size: 10, fill: C.muted }) + t(320, 40, "weights (softmax)", { size: 10, fill: C.violet });
    s += arrow(110, 26, 150, 46);
    s += arrow(440, 80, 470, 80) + cells(472, 74, 5, 8, 12, 77) + t(492, 104, "weighted mix", { size: 9.5, fill: C.muted });
    return svg(520, 130, s + t(260, 126, "match the query with every key, softmax into weights, mix the values", { size: 9.5, fill: C.muted }));
  },

  heads: () => {
    let s = "";
    for (let h = 0; h < 12; h++) {
      const x = 10 + (h % 6) * 84, y = 10 + Math.floor(h / 6) * 50;
      s += box(x, y, 76, 40, { stroke: C.violet }) + t(x + 38, y + 14, `head ${h + 1}`, { size: 9.5, fill: C.muted });
      s += cells(x + 6, y + 20, 5, 13, 12, 101 + h * 7);
    }
    return svg(520, 124, s + t(260, 120, "12 heads look at the same tokens with different questions, in parallel", { size: 10, fill: C.muted }));
  },

  ffn: () =>
    svg(
      520, 120,
      defs +
        cells(20, 50, 6, 9, 16, 9) + t(47, 84, "768", { size: 10, fill: C.muted }) +
        arrow(80, 58, 110, 58) +
        cells(114, 40, 22, 7, 36, 44) + t(190, 92, "3,072 patterns", { size: 10, fill: C.muted }) +
        arrow(270, 58, 296, 58) +
        `<path d="M300 80 L 330 79 C 345 78, 350 70, 360 52 L 380 28" stroke="${C.cyan}" stroke-width="2" fill="none"/>` + t(340, 98, "GELU", { size: 10, fill: C.cyan }) +
        arrow(386, 58, 412, 58) +
        cells(416, 50, 6, 9, 16, 61) + t(443, 84, "768", { size: 10, fill: C.muted }) +
        t(260, 114, "expand, switch most patterns off, contract back into an update", { size: 10, fill: C.muted }),
    ),

  lens: () => {
    const rows = [["L1–9", "now", 0.6], ["L10", "France", 0.62], ["L11", "France", 0.24], ["L12", "the", 0.085]];
    let s = "";
    rows.forEach(([l, w, p], i) => {
      const y = 12 + i * 22;
      s += t(40, y + 12, l, { size: 10, fill: C.muted, anchor: "end" }) + `<rect x="48" y="${y}" width="${p * 260}" height="15" fill="${i === 3 ? C.gold : C.violet}" opacity=".8"/>` + t(54 + p * 260, y + 12, `“ ${w}”`, { size: 10, anchor: "start", mono: true });
    });
    return svg(520, 110, s + t(260, 106, "read the stream after each layer as if it were the last: the guess changes as it climbs", { size: 9.5, fill: C.muted }));
  },

  softmax: () => {
    const z = [3.1, 2.6, 2.5, 2.3, 1.9];
    const words = ["the", "now", "a", "Paris", "France"];
    const sm = (T) => {
      const e = z.map((v) => Math.exp(v / T));
      const s = e.reduce((a, b) => a + b, 0);
      return e.map((v) => v / s);
    };
    let s = "";
    [[0.5, "T = 0.5 (sharper)"], [1, "T = 1"], [2, "T = 2 (flatter)"]].forEach(([T, lab], k) => {
      const x = 10 + k * 172;
      s += t(x + 76, 14, lab, { size: 10, fill: C.muted });
      sm(T).forEach((p, i) => {
        const h = p * 120;
        s += `<rect x="${x + 6 + i * 30}" y="${98 - h}" width="22" height="${h}" fill="${i === 0 ? C.gold : C.cyan}" opacity=".85"/>` + t(x + 17 + i * 30, 110, words[i], { size: 8.5, fill: C.muted });
      });
    });
    return svg(520, 118, s);
  },

  loop: () =>
    svg(
      520, 100,
      defs +
        box(10, 30, 150, 34) + t(85, 51, "The capital of France is", { size: 9.5, mono: true }) +
        arrow(162, 47, 196, 47) +
        box(198, 30, 90, 34, { stroke: C.violet }) + t(243, 51, "GPT-2") +
        arrow(290, 47, 324, 47) +
        box(326, 30, 70, 34, { stroke: C.gold }) + t(361, 51, "“ the”", { fill: C.gold, mono: true }) +
        `<path d="M361 66 C 361 92, 85 92, 85 68" stroke="${C.gold}" fill="none" marker-end="url(#ah)"/>` +
        t(230, 96, "the chosen token is appended and the whole thing runs again", { size: 9.5, fill: C.muted }),
    ),
};
