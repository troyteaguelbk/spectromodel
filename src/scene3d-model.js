// Model view: one token flowing through the network, left to right.
//
// Closed: the input token fans into the embedding sheet, passes through 12 layer sheets, and
// leaves the output head as the predicted token, with glowing fibres between every pair of
// sheets. Each sheet shows the token's 768-number residual stream at that point.
//
// Open: one layer expands in place into its 11 operations: stream in, norm, Q·K·V (12 heads),
// attention over the earlier tokens, mix, projection, add, norm, the 3,072-wide feed-forward
// layer, GELU, contraction, add. The residual connections arc over the top. The other layers
// slide aside and shrink, and stay clickable.

import * as THREE from "three";
import { STAGES, LAYER_OPS, layerStart } from "./stages.js";
import { vectorTexture, textSprite, disposeTree } from "./three-util.js";

const LAYER_HUE = (i) => new THREE.Color().setHSL(0.5 + (i / 11) * 0.27, 0.65, 0.62); // cyan → violet
const EMBED_COL = new THREE.Color(0x5ad1c4);
const HEAD_COL = new THREE.Color(0xf0c36b);

function frameFor(w, h, colour) {
  const g = new THREE.EdgesGeometry(new THREE.PlaneGeometry(w, h));
  return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: colour, transparent: true, opacity: 0.5 }));
}

/** A sheet: a vector drawn as a vertical panel, framed, with a label above. */
function sheet({ v, cols, w, h, colour, label, sub }) {
  const g = new THREE.Group();
  const mat = new THREE.MeshBasicMaterial({ map: vectorTexture(v, cols), transparent: true, opacity: 0.92, side: THREE.DoubleSide, depthWrite: false });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
  const glow = new THREE.Mesh(
    new THREE.PlaneGeometry(w + 0.5, h + 0.5),
    new THREE.MeshBasicMaterial({ color: colour, transparent: true, opacity: 0.07, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending }),
  );
  glow.position.z = -0.02;
  const frame = frameFor(w, h, colour);
  g.add(glow, mesh, frame);
  if (label) {
    const s = textSprite(label, { size: 0.3, colour: "#c5cad4", weight: 600 });
    s.position.set(0, h / 2 + 0.32, 0);
    g.add(s);
    if (sub) {
      const t = textSprite(sub, { size: 0.22, colour: "#8b93a3" });
      t.position.set(0, h / 2 + 0.08 + 0.02, 0);
      t.position.y = -h / 2 - 0.25;
      g.add(t);
    }
  }
  g.userData = { w, h, colour: new THREE.Color(colour), mesh, frame, glow };
  return g;
}

/** Turn a sheet group so it stands across the flow (its face looks along +x). */
const TURN = Math.PI / 2 - 0.95; // across the flow, turned partly toward the viewer
function across(g) {
  g.rotation.y = TURN;
  return g;
}
/** World position of a point (u across the sheet, v up it) on a sheet centred at (x, y), scale s. */
const onSheet = (x, y, s, u, v) => new THREE.Vector3(x + u * s * Math.cos(TURN), y + v * s, -u * s * Math.sin(TURN));

export class ModelView {
  constructor({ scene }) {
    this.root = new THREE.Group();
    scene.add(this.root);
    this.items = []; // { key, group, kind, layer?, op?, stage? }
    this.fibres = new THREE.Group();
    this.particles = null;
    this.root.add(this.fibres);
    this.openLayer = null;
    this.builtFor = "";
    this.layoutKey = "";
    this.curves = []; // active gap's curves for particles
    this.flash = 0;
  }

  dispose() {
    disposeTree(this.root);
    this.root.clear();
    this.items = [];
    this.fibres = new THREE.Group();
    this.root.add(this.fibres);
  }

  /** Build every sheet for this token. Internal sheets exist for all layers but stay hidden until opened. */
  build({ key, trace, labels, token, logits, piece, topK, softmax }) {
    this.dispose();
    this.builtFor = key;
    const add = (it) => {
      if (it.kind !== "point") across(it.group);
      this.items.push(it);
      this.root.add(it.group);
      return it;
    };
    // Input and output points.
    const inLab = textSprite(labels[token], { size: 0.5, mono: true, colour: "#5ad1c4", weight: 600 });
    const inDot = new THREE.Mesh(new THREE.SphereGeometry(0.14, 16, 12), new THREE.MeshBasicMaterial({ color: 0x5ad1c4 }));
    const inG = new THREE.Group();
    inLab.position.set(0, -0.55, 0);
    inG.add(inDot, inLab);
    const cap = textSprite("input token", { size: 0.22, colour: "#8b93a3" });
    cap.position.set(0, -0.9, 0);
    inG.add(cap);
    add({ key: "in", group: inG, kind: "point", stage: 0 });

    const p = softmax(logits[token], 1);
    const top = topK(p, 1)[0];
    const outG = new THREE.Group();
    const outDot = new THREE.Mesh(new THREE.SphereGeometry(0.14, 16, 12), new THREE.MeshBasicMaterial({ color: 0xf0c36b }));
    const outLab = textSprite(`${piece(top)}  ${(100 * p[top]).toFixed(1)}%`, { size: 0.5, mono: true, colour: "#f0c36b", weight: 600 });
    outLab.position.set(0, -0.55, 0);
    const cap2 = textSprite("predicted next token", { size: 0.22, colour: "#8b93a3" });
    cap2.position.set(0, -0.9, 0);
    outG.add(outDot, outLab, cap2);
    add({ key: "out", group: outG, kind: "point", stage: STAGES.length - 1 });

    add({ key: "embed", group: sheet({ v: trace.x0, cols: 24, w: 2.3, h: 3.07, colour: EMBED_COL, label: "Embedding", sub: "token + position" }), kind: "embed", stage: 0 });
    trace.layers.forEach((L, i) => {
      add({
        key: `L${i}`, layer: i, kind: "layer", stage: layerStart(i) + LAYER_OPS.length - 1,
        group: sheet({ v: L.residOut, cols: 24, w: 2.1, h: 2.8, colour: LAYER_HUE(i), label: `Layer ${i + 1}` }),
      });
      // Internals for this layer.
      const hue = LAYER_HUE(i);
      const ops = [
        { op: "in", v: L.residIn, cols: 24, w: 1.7, h: 2.27, label: "Stream in", stage: layerStart(i) },
        { op: "ln1", v: L.ln1, cols: 24, w: 1.7, h: 2.27, label: "Norm" },
        { op: "qkv", qkv: [L.q, L.k, L.v], label: "Q · K · V", sub: "12 heads × 64 each" },
        { op: "attn", att: L.att, label: "Attention", sub: `12 heads × ${L.att[0].length} tokens` },
        { op: "mix", v: L.z, cols: 12, w: 0.75, h: 4.0, label: "Mix", sub: "heads side by side" },
        { op: "proj", v: L.attnOut, cols: 24, w: 1.7, h: 2.27, label: "Project" },
        { op: "add1", v: L.residMid, cols: 24, w: 1.7, h: 2.27, label: "⊕ Add" },
        { op: "ln2", v: L.ln2, cols: 24, w: 1.7, h: 2.27, label: "Norm" },
        { op: "up", v: L.mlpPre, cols: 48, w: 2.4, h: 3.2, label: "Expand ×4", sub: "3,072" },
        { op: "gelu", v: L.mlpAct, cols: 48, w: 2.4, h: 3.2, label: "GELU", sub: "3,072" },
        { op: "down", v: L.mlpOut, cols: 24, w: 1.7, h: 2.27, label: "Contract", sub: "back to 768" },
        { op: "add2", v: L.residOut, cols: 24, w: 1.7, h: 2.27, label: "⊕ Add", sub: "layer output" },
      ];
      ops.forEach((o, k) => {
        let group;
        if (o.qkv) {
          group = new THREE.Group();
          ["Q", "K", "V"].forEach((name, j) => {
            const sg = sheet({ v: o.qkv[j], cols: 12, w: 0.62, h: 3.3, colour: hue, label: name });
            sg.position.z = (j - 1) * 0.8; // after turning, local z runs along the flow
            group.add(sg);
          });
          const l = textSprite(o.label, { size: 0.3, colour: "#c5cad4", weight: 600 });
          l.position.set(0, 2.3, 0);
          const sb = textSprite(o.sub, { size: 0.22, colour: "#8b93a3" });
          sb.position.set(0, -1.95, 0);
          group.add(l, sb);
          group.userData = { w: 2.3, h: 3.3, colour: hue, frame: null };
        } else if (o.att) {
          // One row per head, one column per earlier token.
          const n = o.att[0].length;
          const flat = new Float32Array(12 * n);
          o.att.forEach((row, h) => row.forEach((x, t) => (flat[h * n + t] = x)));
          const w = Math.max(0.9, Math.min(3.2, 0.42 * n));
          group = sheet({ v: flat, cols: n, w, h: 3.0, colour: 0xa98cf0, label: o.label, sub: o.sub });
          // Token names under the columns.
          labels.slice(0, n).forEach((lab, t) => {
            const s = textSprite(lab, { size: 0.2, mono: true, colour: t === token ? "#f0c36b" : "#8b93a3" });
            s.position.set(-w / 2 + (w * (t + 0.5)) / n, -1.75 - (t % 2) * 0.22, 0);
            group.add(s);
          });
        } else {
          group = sheet({ v: o.v, cols: o.cols, w: o.w, h: o.h, colour: hue, label: o.label, sub: o.sub });
        }
        const stage = o.stage ?? layerStart(i) + LAYER_OPS.findIndex((x) => x.op === o.op);
        group.visible = false;
        add({ key: `L${i}:${o.op}`, layer: i, kind: "op", op: o.op, idx: k, stage, group });
      });
      // The attention step split into its 12 heads: where each head looks (top strip, one cell
      // per earlier token) and the 64 numbers it passes on (bottom block).
      const attnStage = layerStart(i) + LAYER_OPS.findIndex((x) => x.op === "attn");
      const n = L.att[0].length;
      for (let h = 0; h < 12; h++) {
        const w = L.att[h];
        let best = 0;
        for (let t = 1; t < n; t++) if (w[t] > w[best]) best = t;
        const g = new THREE.Group();
        const look = sheet({ v: w, cols: n, w: 2.0, h: 0.42, colour: 0xa98cf0 });
        look.position.y = 0.32;
        const out = sheet({ v: L.z.subarray(h * 64, h * 64 + 64), cols: 16, w: 2.0, h: 0.5, colour: hue });
        out.position.y = -0.3;
        const title = textSprite(`Head ${h + 1}`, { size: 0.26, colour: "#c5cad4", weight: 600 });
        title.position.set(-0.6, 0.82, 0);
        const fav = textSprite(`→ ${labels[best]} ${Math.round(100 * w[best])}%`, { size: 0.24, mono: true, colour: "#cbb8ff" });
        fav.position.set(0.5, 0.82, 0);
        g.add(look, out, title, fav);
        if (n <= 12) labels.slice(0, n).forEach((lab, t) => {
          const sp = textSprite(lab, { size: 0.14, mono: true, colour: "#8b93a3" });
          sp.position.set(-1.0 + (2.0 * (t + 0.5)) / n, 0.04, 0);
          g.add(sp);
        });
        g.userData = { w: 2.0, h: 1.3, colour: new THREE.Color(0xa98cf0), frame: look.userData.frame, glow: look.userData.glow };
        g.visible = false;
        add({ key: `L${i}:h${h}`, layer: i, kind: "head12", head: h, best, weight: w[best], stage: attnStage, group: g });
      }
    });
    add({ key: "head", group: sheet({ v: trace.final, cols: 24, w: 2.3, h: 3.07, colour: HEAD_COL, label: "Output head", sub: "final norm → 50,257 scores" }), kind: "head", stage: STAGES.length - 3 });
    this.layoutKey = "";
  }

  /** Where everything should be, closed or with one layer open. Sets goals; tick() eases toward them. */
  layout(open, split = false) {
    const goals = new Map();
    const wide = open !== null && split ? 4.8 : 0; // extra room either side of the attention step
    const put = (key, x, y = 0, s = 1, visible = true) => goals.set(key, { x, y, s, visible });
    if (open === null) {
      put("in", -15.5);
      put("embed", -12.5);
      for (let i = 0; i < 12; i++) put(`L${i}`, -9.3 + i * 1.65);
      put("head", 11.2);
      put("out", 14.6);
      for (const it of this.items) if (it.kind === "op" || it.kind === "head12") put(it.key, 0, 0, 0.2, false);
    } else {
      // Compress the other layers to the sides.
      const before = open, after = 11 - open;
      put("in", -19.6 - wide, 0, 0.8);
      put("embed", -18.0 - wide, 0, 0.6);
      for (let i = 0; i < 12; i++) {
        if (i < open) put(`L${i}`, -16.8 - wide + (i - 0) * (3.4 / Math.max(1, before)), 0, 0.55);
        else if (i > open) put(`L${i}`, 13.2 + wide + (i - open - 1) * (3.4 / Math.max(1, after)), 0, 0.55);
        else put(`L${i}`, 0, 0, 0.2, false);
      }
      put("head", 18.0 + wide, 0, 0.6);
      put("out", 19.6 + wide, 0, 0.8);
      // Spread the open layer's 12 parts across the middle. Split: attention makes room for its heads.
      const xs = [-12.0, -9.9, -7.4, -4.6, -2.3, -0.4, 1.6, 3.6, 6.2, 9.0, 11.2, 13.2].map((x, k) => x - 0.6 + (k < 3 ? -wide : k > 3 ? wide : 0));
      for (const it of this.items) {
        if (it.kind === "op") {
          if (it.layer === open && !(split && it.op === "attn")) put(it.key, xs[it.idx], 0, 1, true);
          else put(it.key, it.layer === open ? xs[it.idx] : 0, 0, 0.2, false);
        } else if (it.kind === "head12") {
          if (it.layer === open && split) {
            const r = Math.floor(it.head / 4), c = it.head % 4;
            put(it.key, xs[3] + (c - 1.5) * 2.5, (1 - r) * 1.95, 1, true);
          } else put(it.key, it.layer === open ? xs[3] : 0, 0, 0.2, false);
        }
      }
    }
    for (const it of this.items) it.goal = goals.get(it.key);
    this.open = open;
    this.split = open !== null && split;
    this.layoutKey = `${open}:${this.split}`;
  }

  /** The chain of keys a token passes through, in order, for the current layout. */
  chain() {
    if (this.open === null) return ["in", "embed", ...Array.from({ length: 12 }, (_, i) => `L${i}`), "head", "out"];
    const inner = this.items
      .filter((it) => it.kind === "op" && it.layer === this.open)
      .sort((a, b) => a.idx - b.idx)
      .map((it) => (this.split && it.op === "attn" ? `L${this.open}:heads` : it.key));
    const pre = Array.from({ length: this.open }, (_, i) => `L${i}`);
    const post = Array.from({ length: 11 - this.open }, (_, i) => `L${this.open + 1 + i}`);
    return ["in", "embed", ...pre, ...inner, ...post, "head", "out"];
  }

  /** Which item the cursor is on. */
  currentKey(stage) {
    const s = STAGES[stage];
    if (s.kind === "embed") return "embed";
    if (s.kind === "lnf" || s.kind === "logits") return "head";
    if (s.kind === "pick") return "out";
    if (this.open === s.layer) return this.split && s.op === "attn" ? `L${s.layer}:heads` : `L${s.layer}:${s.op}`;
    return `L${s.layer}`;
  }

  /** Rebuild fibres between consecutive items (after layout settles enough to know positions). */
  fibresFor(curKey) {
    disposeTree(this.fibres);
    this.fibres.clear();
    this.curves = [];
    const byKey = new Map(this.items.map((it) => [it.key, it]));
    const chain = this.chain();
    const curIdx = chain.indexOf(curKey);
    const pos = [];
    const col = [];
    const activeCurves = [];
    const rnd = mulberry(7);
    const heads = this.split ? this.items.filter((it) => it.kind === "head12" && it.layer === this.open) : [];
    const edges = [];
    for (let c = 0; c < chain.length - 1; c++) {
      const a = chain[c], b = chain[c + 1];
      if (a.endsWith(":heads")) for (const h of heads) edges.push([h, byKey.get(b), c, 6]);
      else if (b.endsWith(":heads")) for (const h of heads) edges.push([byKey.get(a), h, c, 6]);
      else edges.push([byKey.get(a), byKey.get(b), c, 0]);
    }
    for (const [A, B, c, fixedN] of edges) {
      if (!A?.goal || !B?.goal) continue;
      const pick = (it) => {
        const g = it.goal;
        if (it.kind === "point") return new THREE.Vector3(g.x, g.y, 0);
        const w = it.group.userData.w ?? 0.1;
        const h = it.group.userData.h ?? 0.1;
        return onSheet(g.x, g.y, g.s, (rnd() - 0.5) * w * 0.92, (rnd() - 0.5) * h * 0.92);
      };
      const n = fixedN || (A.kind === "point" || B.kind === "point" ? 70 : this.open !== null && (A.kind !== "op" || B.kind !== "op") ? 18 : 46);
      const ca = (A.group.userData.colour ?? (A.key === "in" ? EMBED_COL : HEAD_COL)).clone();
      const cb = (B.group.userData.colour ?? (B.key === "out" ? HEAD_COL : EMBED_COL)).clone();
      const active = c === curIdx - 1;
      for (let k = 0; k < n; k++) {
        const p0 = pick(A);
        const p2 = pick(B);
        const p1 = p0.clone().lerp(p2, 0.5).add(new THREE.Vector3(0, (rnd() - 0.5) * 1.2, (rnd() - 0.5) * 1.2));
        const curve = new THREE.QuadraticBezierCurve3(p0, p1, p2);
        const pts = curve.getPoints(10);
        const dim = active ? 0.95 : c < curIdx - 1 ? 0.32 : 0.12;
        for (let i = 0; i < pts.length - 1; i++) {
          pos.push(pts[i].x, pts[i].y, pts[i].z, pts[i + 1].x, pts[i + 1].y, pts[i + 1].z);
          const t0 = i / 10, t1 = (i + 1) / 10;
          const c0 = ca.clone().lerp(cb, t0).multiplyScalar(dim);
          const c1 = ca.clone().lerp(cb, t1).multiplyScalar(dim);
          col.push(c0.r, c0.g, c0.b, c1.r, c1.g, c1.b);
        }
        if (active) activeCurves.push(curve);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
    const lines = new THREE.LineSegments(
      geo,
      new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.42, blending: THREE.AdditiveBlending, depthWrite: false }),
    );
    this.fibres.add(lines);

    // Particles running along the active gap.
    this.curves = activeCurves;
    const N = activeCurves.length;
    if (N) {
      const pg = new THREE.BufferGeometry();
      pg.setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(N * 3), 3));
      this.particles = new THREE.Points(
        pg,
        new THREE.PointsMaterial({ color: 0xffffff, size: 0.09, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false }),
      );
      this.particlePhase = Float32Array.from({ length: N }, () => Math.random());
      this.fibres.add(this.particles);
    } else this.particles = null;

    // Residual connections over the open layer: stream in → first add, first add → second add.
    if (this.open !== null) {
      const g = (op) => byKey.get(`L${this.open}:${op}`)?.goal;
      for (const [from, to] of [["in", "add1"], ["add1", "add2"]]) {
        const A = g(from), B = g(to);
        if (!A || !B) continue;
        const a = onSheet(A.x, 0, 1, 0, 1.4), b = onSheet(B.x, 0, 1, 0, 1.4);
        const mid = a.clone().lerp(b, 0.5).add(new THREE.Vector3(0, this.split && from === "in" ? 4.2 : 2.2, 0));
        const tube = new THREE.Mesh(
          new THREE.TubeGeometry(new THREE.QuadraticBezierCurve3(a, mid, b), 40, 0.045, 8, false),
          new THREE.MeshBasicMaterial({ color: 0x5ad1c4, transparent: true, opacity: 0.65 }),
        );
        this.fibres.add(tube);
        const lab = textSprite("residual: carried around and added back", { size: 0.22, colour: "#5ad1c4" });
        lab.position.copy(mid).add(new THREE.Vector3(0, -0.85, 0));
        this.fibres.add(lab);
      }
    }
  }

  /** Highlight the current item; dim what comes after it. */
  highlight(curKey) {
    const chain = this.chain();
    const ci = chain.indexOf(curKey);
    for (const it of this.items) {
      const i = it.kind === "head12" ? chain.indexOf(`L${it.layer}:heads`) : chain.indexOf(it.key);
      const ud = it.group.userData;
      const on = it.key === curKey || (it.kind === "head12" && curKey === `L${it.layer}:heads`);
      const ahead = i > ci;
      it.group.traverse((o) => {
        if (o.material && o !== ud.glow && o !== ud.frame) {
          if (o.isSprite) o.material.opacity = ahead ? 0.55 : 1;
          else if (o.isMesh && o.material.map) o.material.opacity = ahead ? 0.5 : 0.95;
        }
      });
      if (ud.glow) ud.glow.material.opacity = on ? 0.28 : 0.06;
      if (ud.frame) {
        ud.frame.material.color.set(on ? 0xf0c36b : ud.colour ?? 0x888888);
        ud.frame.material.opacity = on ? 1 : 0.45;
      }
    }
  }

  /** Ease positions/scales toward the layout goals; move particles. Returns true while moving. */
  tick(dt) {
    let moving = false;
    for (const it of this.items) {
      const g = it.goal;
      if (!g) continue;
      const p = it.group.position;
      const k = 1 - Math.exp(-dt * 7);
      p.x += (g.x - p.x) * k;
      p.y += (g.y - p.y) * k;
      const s = it.group.scale.x + (g.s - it.group.scale.x) * k;
      it.group.scale.setScalar(s);
      if (g.visible) it.group.visible = true;
      else if (Math.abs(s - g.s) < 0.05) it.group.visible = false;
      if (Math.abs(g.x - p.x) > 0.01 || Math.abs(g.s - s) > 0.01) moving = true;
    }
    if (this.particles) {
      const a = this.particles.geometry.attributes.position;
      for (let i = 0; i < this.curves.length; i++) {
        this.particlePhase[i] = (this.particlePhase[i] + dt * 0.55) % 1;
        const q = this.curves[i].getPoint(this.particlePhase[i]);
        a.setXYZ(i, q.x, q.y, q.z);
      }
      a.needsUpdate = true;
    }
    return moving;
  }

  /** Snap straight to the goals (first build). */
  snap() {
    for (const it of this.items) {
      if (!it.goal) continue;
      it.group.position.set(it.goal.x, it.goal.y, 0);
      it.group.scale.setScalar(it.goal.s);
      it.group.visible = it.goal.visible;
    }
  }

  /** Meshes that can be clicked, with what they mean. */
  pickables() {
    const out = [];
    for (const it of this.items) {
      if (!it.group.visible) continue;
      it.group.traverse((o) => {
        if (o.isMesh && o.material?.map && !o.isSprite) {
          o.userData.item = it;
          out.push(o);
        }
      });
      if (it.kind === "point") it.group.children[0].userData.item = it, out.push(it.group.children[0]);
    }
    return out;
  }

  /** Short description for hover. */
  describe(it) {
    if (it.kind === "embed") return "Embedding: the token's starting vector (768 numbers)";
    if (it.kind === "head") return "Output head: final norm, then a score for each of 50,257 tokens";
    if (it.kind === "point") return it.key === "in" ? "The token going in" : "The predicted next token";
    if (it.kind === "layer") return `Layer ${it.layer + 1}: click to open it`;
    if (it.kind === "head12")
      return `Layer ${it.layer + 1}, head ${it.head + 1}: looks most at the token it marks (${Math.round(100 * it.weight)}%). Top strip: where it looks. Bottom: the 64 numbers it passes on.`;
    if (it.op === "attn") return `Layer ${it.layer + 1} · Attention: click to split it into its 12 heads`;
    const s = STAGES[it.stage];
    return `Layer ${it.layer + 1} · ${it.op === "in" ? "the residual stream entering this layer" : s.title}`;
  }
}

function mulberry(a) {
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
