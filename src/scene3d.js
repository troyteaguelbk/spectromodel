// The same run, in 3D. The model is laid out as a board: one row per token, one column per
// block (embedding, 12 layers, output). Each tile is that token's 768-number residual stream
// after that block, coloured like the 2D grids. A glowing marker shows where the cursor is.
// At an attention step, arches connect the token to the earlier tokens it reads from (thicker
// means more weight). Above the current tile, a standing panel shows the vector the current
// operation produced. At the output, bars show the top predictions.

import * as THREE from "three";
import { OrbitControls } from "./vendor/three/OrbitControls.js";
import { STAGES, LAYER_OPS, stageVectors } from "./stages.js";
import { vectorTexture, textSprite, disposeTree } from "./three-util.js";
import { ModelView } from "./scene3d-model.js";

const COL = 2.4; // spacing between blocks (x)
const ROW = 1.5; // spacing between tokens (z)
const TILE_W = 1.9;
const TILE_D = 1.15;
const BG = 0x0f1218;

export class Scene3D {
  /**
   * @param {HTMLElement} host
   * @param {{ onJump?: (token:number, stage:number) => void }} opts
   */
  constructor(host, { onJump } = {}) {
    this.host = host;
    this.onJump = onJump;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    this.renderer.setClearColor(BG);
    host.append(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.Fog(BG, 26, 60);
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 200);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.addEventListener("start", () => (this.userMoved = true));
    // Zooming well out past a level's framing goes up a level, like backing out of a room.
    this.controls.addEventListener("change", () => {
      if (this.mode !== "model" || !this.userMoved || this.level() === 0 || !this.levelDist) return;
      const d = this.camera.position.distanceTo(this.controls.target);
      if (d > this.levelDist * 1.6 && performance.now() - (this.lastUp ?? 0) > 800) {
        this.lastUp = performance.now();
        this.up();
      }
    });
    this.camera.position.set(0, 14, 18);

    this.board = new THREE.Group(); // tiles, labels
    this.overlay = new THREE.Group(); // marker, arches, panel, bars
    this.scene.add(this.board, this.overlay);

    const glow = new THREE.Mesh(
      new THREE.SphereGeometry(0.16, 24, 16),
      new THREE.MeshBasicMaterial({ color: 0xf0c36b, transparent: true, opacity: 0.95 }),
    );
    const halo = new THREE.Mesh(
      new THREE.SphereGeometry(0.42, 24, 16),
      new THREE.MeshBasicMaterial({ color: 0xf0c36b, transparent: true, opacity: 0.18, depthWrite: false }),
    );
    this.marker = new THREE.Group();
    this.marker.add(glow, halo);
    this.scene.add(this.marker);
    this.frame = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(TILE_W + 0.12, 0.02, TILE_D + 0.12)),
      new THREE.LineBasicMaterial({ color: 0xf0c36b }),
    );
    this.scene.add(this.frame);

    this.key = "";
    this.tiles = []; // tiles[token][block]
    this.mode = "model";
    this.model = new ModelView({ scene: this.scene });
    this.openLayer = null;
    this.lastT = performance.now();
    this.renderer.domElement.addEventListener("pointermove", (e) => this.hover(e));
    this.renderer.domElement.addEventListener("pointerleave", () => document.getElementById("tip")?.classList.add("hidden"));
    this.follow = true;
    this.targetPos = new THREE.Vector3();
    this.markerGoal = new THREE.Vector3();
    this.raycaster = new THREE.Raycaster();

    this.renderer.domElement.addEventListener("pointerdown", (e) => (this.downAt = [e.clientX, e.clientY]));
    this.renderer.domElement.addEventListener("pointerup", (e) => this.click(e));
    new ResizeObserver(() => this.resize()).observe(host);
    this.resize();
    this.running = false;
    this.visible = true;
    new IntersectionObserver(([en]) => {
      this.visible = en.isIntersecting;
      if (this.visible) this.start();
    }).observe(host);
    this.start();
  }

  start() {
    if (this.running) return;
    this.running = true;
    const tick = () => {
      if (!this.visible || this.host.offsetParent === null) {
        this.running = false;
        return;
      }
      const now = performance.now();
      const dt = Math.min(0.1, (now - this.lastT) / 1000);
      this.lastT = now;
      if (this.mode === "model") this.model.tick(dt);
      this.marker.position.lerp(this.markerGoal, 0.18);
      this.frame.position.copy(this.frameGoal ?? this.frame.position);
      if (this.mode === "model" && !this.userMoved) {
        this.controls.target.lerp(this.modelTarget ?? new THREE.Vector3(), 0.06);
        this.camera.position.lerp((this.modelTarget ?? new THREE.Vector3()).clone().add(this.modelOffset ?? new THREE.Vector3(-8, 6, 16)), 0.05);
      } else if (this.mode === "board" && (this.follow || this.overview) && !this.userMoved) {
        // Follow: hover near the cursor. Overview: frame the whole board.
        const rows = Math.max(1, this.tiles.length);
        const target = this.follow ? this.targetPos : new THREE.Vector3(-0.5 * COL, 0, ((rows - 1) * ROW) / 2);
        const offset = this.follow ? this.camOffset ?? new THREE.Vector3(0, 9, 11) : new THREE.Vector3(0, 18 + rows * 0.4, 9 + rows * 0.6);
        this.controls.target.lerp(target, 0.08);
        this.camera.position.lerp(target.clone().add(offset), 0.06);
      }
      const t = performance.now() / 1000;
      this.marker.children[1].scale.setScalar(1 + 0.15 * Math.sin(t * 4));
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  resize() {
    const w = this.host.clientWidth || 800;
    const h = this.host.clientHeight || 460;
    this.renderer.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  /** Board position of a token's tile in a block (0 = embedding … 13 = output). */
  pos(token, block) {
    return new THREE.Vector3(block * COL - 6.5 * COL, 0, token * ROW);
  }

  /** Rebuild the board when the run changes; add rows when tokens are appended. */
  setRun({ generation, ids, labels, traces, promptLength }) {
    const key = String(generation);
    if (key !== this.key) {
      disposeTree(this.board);
      this.board.clear();
      this.tiles = [];
      this.key = key;
      this.userMoved = false;
      const names = ["Embed", ...Array.from({ length: 12 }, (_, i) => `L${i + 1}`), "Output"];
      names.forEach((n, b) => {
        const s = textSprite(n, { size: 0.42, colour: "#8b93a3", weight: 600 });
        s.position.copy(this.pos(-1, b)).add(new THREE.Vector3(0, 0.3, 0.2));
        this.board.add(s);
      });
      // A faint base under the board.
      const base = new THREE.Mesh(
        new THREE.PlaneGeometry(14 * COL + 1, 200),
        new THREE.MeshBasicMaterial({ color: 0x131822 }),
      );
      base.rotation.x = -Math.PI / 2;
      base.position.set(-0.5 * COL, -0.02, 99);
      this.board.add(base);
    }
    for (let t = this.tiles.length; t < traces.length; t++) {
      const tr = traces[t];
      const vecs = [tr.x0, ...tr.layers.map((l) => l.residOut), tr.final];
      const row = vecs.map((v, b) => {
        const m = new THREE.Mesh(
          new THREE.PlaneGeometry(TILE_W, TILE_D),
          new THREE.MeshBasicMaterial({ map: vectorTexture(v, 32), transparent: true, opacity: 0.55 }),
        );
        m.rotation.x = -Math.PI / 2;
        m.position.copy(this.pos(t, b));
        m.userData = { token: t, block: b };
        this.board.add(m);
        return m;
      });
      this.tiles.push(row);
      const lab = textSprite(labels[t].trim() === "" ? `“${labels[t]}”` : labels[t], {
        size: 0.42, mono: true, colour: t >= promptLength ? "#f0c36b" : "#e6e9ef",
      });
      lab.position.copy(this.pos(t, 0)).add(new THREE.Vector3(-TILE_W / 2 - 0.25 - lab.userData.width / 2, 0.15, 0));
      this.board.add(lab);
    }
  }

  setMode(mode) {
    this.mode = mode;
    document.getElementById("tip")?.classList.add("hidden");
    const board = mode === "board";
    this.board.visible = board;
    this.overlay.visible = board;
    this.marker.visible = board;
    this.frame.visible = board;
    this.model.root.visible = !board;
    this.scene.fog.near = board ? 26 : 40;
    this.scene.fog.far = board ? 60 : 90;
    this.userMoved = false;
    if (this.last) this.setCursor(this.last);
    this.crumbs?.classList.toggle("hidden", mode !== "model");
  }

  /** Go up one level in the model view: attention heads → layer → whole model. */
  up() {
    if (this.split) this.split = false;
    else if (this.openLayer !== null) {
      this.openLayer = null;
      this.pinned = false;
    } else return;
    this.heldAt = this.cursorId; // don't reopen automatically until the cursor moves
    this.userMoved = false;
    if (this.last) this.setCursor(this.last);
  }

  /** Jump straight to a level: 0 = whole model, 1 = the open layer, 2 = its attention heads. */
  goLevel(level) {
    while (this.level() > level) this.up();
  }

  level() {
    return this.openLayer === null ? 0 : this.split ? 2 : 1;
  }

  /** Open a layer (and optionally split its attention) or, with null, show the whole model. */
  openAt(layer, split = false) {
    if (layer === null) return this.goLevel(0);
    this.openLayer = layer;
    this.pinned = true;
    this.split = !!split;
    this.heldAt = null;
    this.userMoved = false;
    if (this.last) this.setCursor(this.last);
  }

  /** Back-compatible name used by the page. */
  closeLayer() {
    this.goLevel(0);
  }

  /** The trail shown over the 3D view: Model › Layer N › Attention heads, each one clickable. */
  renderCrumbs() {
    if (!this.crumbs) {
      this.crumbs = document.createElement("div");
      this.crumbs.className = "crumbs3d";
      this.host.append(this.crumbs);
    }
    const c = this.crumbs;
    c.classList.toggle("hidden", this.mode !== "model");
    c.replaceChildren();
    const parts = [{ label: "Whole model", level: 0 }];
    if (this.openLayer !== null) parts.push({ label: `Layer ${this.openLayer + 1}`, level: 1 });
    if (this.split) parts.push({ label: "Attention · 12 heads", level: 2 });
    const here = this.level();
    if (here > 0) {
      const upBtn = document.createElement("button");
      upBtn.className = "up";
      upBtn.textContent = "↑ Up";
      upBtn.title = "Up one level (Esc, or zoom out)";
      upBtn.onclick = () => this.up();
      c.append(upBtn);
    }
    parts.forEach((p, i) => {
      if (i) c.append(Object.assign(document.createElement("span"), { className: "sep", textContent: "›" }));
      const b = document.createElement("button");
      b.textContent = p.label;
      b.className = p.level === here ? "cur" : "";
      b.disabled = p.level === here;
      b.onclick = () => this.goLevel(p.level);
      c.append(b);
    });
    const hint = document.createElement("span");
    hint.className = "hint";
    hint.textContent =
      here === 0 ? "click a layer to open it" : here === 1 ? "click Attention to split it into heads · Esc or zoom out to go up" : "Esc or zoom out to go up";
    c.append(hint);
  }

  modelCursor(a) {
    const { token, stage, traces, labels, logits, piece, topK, softmax, by } = a;
    const key = `${this.key}:${token}`;
    const first = this.model.builtFor !== key;
    if (first) this.model.build({ key, trace: traces[token], labels, token, logits, piece, topK, softmax });
    this.cursorId = `${key}:${stage}`;
    const s = STAGES[stage];
    const held = this.heldAt === this.cursorId;
    if (!held) this.heldAt = null;
    const before = this.openLayer;
    if (!held && by === "op" && s.kind === "layer") this.openLayer = s.layer;
    else if (!this.pinned && this.openLayer !== null && (s.kind !== "layer" || s.layer !== this.openLayer)) this.openLayer = null;
    else if (this.pinned && s.kind === "layer" && s.layer !== this.openLayer) {
      this.openLayer = null;
      this.pinned = false;
    }
    if (this.openLayer !== before || this.openLayer === null) this.split = this.split && this.openLayer === before && before !== null;
    const relayout = first || this.model.layoutKey !== `${this.openLayer}:${!!this.split && this.openLayer !== null}`;
    if (relayout) this.model.layout(this.openLayer, this.split);
    if (first) this.model.snap();
    const cur = this.model.currentKey(stage);
    this.model.fibresFor(cur);
    this.model.highlight(cur);
    // Camera: the whole model, the open layer, or the head grid.
    const lvl = this.level();
    if (lvl === 0) {
      this.modelTarget = new THREE.Vector3(-0.5, 0.3, -0.5);
      this.modelOffset = new THREE.Vector3(-1.5, 5, 22);
    } else if (lvl === 1) {
      const it = this.model.items.find((x) => x.key === cur);
      this.modelTarget = new THREE.Vector3((it?.goal?.x ?? 0) * 0.3, 0.3, -0.5);
      this.modelOffset = new THREE.Vector3(-1.5, 4.5, 21);
    } else {
      const attn = this.model.items.find((x) => x.key === `L${this.openLayer}:attn`);
      this.modelTarget = new THREE.Vector3(attn?.goal?.x ?? 0, 0.2, -0.5);
      this.modelOffset = new THREE.Vector3(-1, 3.5, 15);
    }
    this.levelDist = this.modelOffset.length();
    if (relayout) this.userMoved = false;
    this.renderCrumbs();
    this.onLayerChange?.(this.openLayer);
  }

  /** Move the cursor: highlight the row, place the marker, draw the stage's overlay. */
  setCursor(args) {
    this.last = args;
    if (this.mode === "model") return this.modelCursor(args);
    const { token, stage, traces, labels, logits, piece, topK, softmax } = args;
    const s = STAGES[stage];
    const block = s.kind === "embed" ? 0 : s.kind === "layer" ? s.layer + 1 : 13;
    const opFrac = s.kind === "layer" ? LAYER_OPS.findIndex((o) => o.op === s.op) / (LAYER_OPS.length - 1) : 0.5;
    this.tiles.forEach((row, t) =>
      row.forEach((m, b) => {
        m.material.opacity = t === token ? (b <= block ? 1 : 0.5) : 0.38;
      }),
    );
    const here = this.pos(token, block);
    this.markerGoal.copy(here).add(new THREE.Vector3((opFrac - 0.5) * (TILE_W - 0.3), 0.35, 0));
    this.frameGoal = here.clone();
    this.targetPos.copy(here).add(new THREE.Vector3(0, 0.8, 0));
    if (this.marker.position.lengthSq() === 0) this.marker.position.copy(this.markerGoal);

    disposeTree(this.overlay);
    this.overlay.clear();

    // Name the current token beside its tile, so the row is clear when the board is cropped.
    const name = textSprite(labels[token], { size: 0.36, mono: true, colour: "#f0c36b", weight: 600 });
    name.position.copy(here).add(new THREE.Vector3(-TILE_W / 2 - 0.2 - name.userData.width / 2, 0.2, 0));
    this.overlay.add(name);

    // Attention: arches from this token to every earlier token it reads, in this layer's column.
    if (s.kind === "layer" && (s.op === "attn" || s.op === "mix" || s.op === "qkv")) {
      const att = traces[token].layers[s.layer].att;
      const n = att[0].length;
      for (let j = 0; j < n; j++) {
        let w = 0;
        for (const h of att) w += h[j];
        w /= att.length;
        if (w < 0.01) continue;
        if (j === token) {
          // Attending to itself: a ring around its own tile.
          const ring = new THREE.Mesh(
            new THREE.TorusGeometry(0.62, 0.015 + 0.09 * w, 8, 48),
            new THREE.MeshBasicMaterial({ color: 0xa98cf0, transparent: true, opacity: 0.25 + 0.75 * Math.min(1, w * 1.5) }),
          );
          ring.rotation.x = -Math.PI / 2;
          ring.position.copy(this.pos(token, block)).add(new THREE.Vector3(0, 0.06, 0));
          this.overlay.add(ring);
          if (w >= 0.08) {
            const lab = textSprite(`self ${Math.round(100 * w)}%`, { size: 0.3, colour: "#cbb8ff" });
            lab.position.copy(ring.position).add(new THREE.Vector3(0, 0.35, TILE_D / 2 + 0.2));
            this.overlay.add(lab);
          }
          continue;
        }
        const a = this.pos(token, block).add(new THREE.Vector3(0, 0.05, 0));
        const b = this.pos(j, block).add(new THREE.Vector3(0, 0.05, 0));
        const lift = 0.6 + 0.45 * Math.abs(token - j);
        const mid = a.clone().add(b).multiplyScalar(0.5).add(new THREE.Vector3(0, lift, 0));
        const curve = new THREE.QuadraticBezierCurve3(a, mid, b);
        const tube = new THREE.Mesh(
          new THREE.TubeGeometry(curve, 32, 0.015 + 0.11 * w, 8, false),
          new THREE.MeshBasicMaterial({ color: 0xa98cf0, transparent: true, opacity: 0.25 + 0.75 * Math.min(1, w * 1.5) }),
        );
        this.overlay.add(tube);
        if (w >= 0.08) {
          const lab = textSprite(`${Math.round(100 * w)}%`, { size: 0.3, colour: "#cbb8ff" });
          lab.position.copy(curve.getPoint(0.5)).add(new THREE.Vector3(0, 0.22, 0));
          this.overlay.add(lab);
        }
      }
    }

    // A standing panel with the vector this operation produced.
    const vecs = stageVectors(traces[token], stage);
    const show = vecs.length ? vecs[vecs.length - 1] : null;
    if (show) {
      const n = show.v.length;
      const cols = show.heads ? n / show.heads : n === 3072 ? 64 : 32;
      const rows = Math.ceil(n / cols);
      const w = n === 3072 ? 4.2 : show.heads ? 4.2 : 2.6;
      const h = (w * rows) / cols;
      const panel = new THREE.Mesh(
        new THREE.PlaneGeometry(w, h),
        new THREE.MeshBasicMaterial({ map: vectorTexture(show.v, cols), side: THREE.DoubleSide }),
      );
      panel.position.copy(here).add(new THREE.Vector3(0, 1.9 + h / 2, -TILE_D / 2 - 0.2));
      this.overlay.add(panel);
      const cap = textSprite(`${show.name} · ${n.toLocaleString()} numbers`, { size: 0.3, colour: "#e6e9ef" });
      cap.position.copy(panel.position).add(new THREE.Vector3(0, h / 2 + 0.3, 0));
      this.overlay.add(cap);
      const stem = new THREE.Mesh(
        new THREE.CylinderGeometry(0.02, 0.02, 1.9, 6),
        new THREE.MeshBasicMaterial({ color: 0x3a4456 }),
      );
      stem.position.copy(here).add(new THREE.Vector3(0, 0.95, -TILE_D / 2 - 0.2));
      this.overlay.add(stem);
    }

    // Output: bars for the top predictions.
    if (s.kind === "logits" || s.kind === "pick") {
      const p = softmax(logits[token], 1);
      const top = topK(p, 5);
      top.forEach((id, i) => {
        const h = 0.15 + 3.2 * p[id] / p[top[0]];
        const bar = new THREE.Mesh(
          new THREE.BoxGeometry(0.32, h, 0.32),
          new THREE.MeshBasicMaterial({ color: i === 0 ? 0x5ad1c4 : 0x5a7ab0, transparent: true, opacity: 0.9 }),
        );
        bar.position.copy(here).add(new THREE.Vector3(TILE_W / 2 + 0.55 + i * 0.95, h / 2, 0));
        this.overlay.add(bar);
        const lab = textSprite(`${piece(id)} ${(100 * p[id]).toFixed(1)}%`, { size: 0.25, mono: true, colour: "#e6e9ef" });
        lab.position.copy(bar.position).add(new THREE.Vector3(0, h / 2 + 0.25, 0));
        this.overlay.add(lab);
      });
    }

    // Offset the camera so the panel and arches stay in view.
    this.camOffset = new THREE.Vector3(2.5, 9 + (show ? 1.5 : 0), 8.5);
  }

  /** Undo the user's orbiting: back to following the cursor, or to the whole board. */
  resetView() {
    this.userMoved = false;
    this.overview = !this.follow;
  }

  ray(e) {
    const r = this.renderer.domElement.getBoundingClientRect();
    const p = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(p, this.camera);
  }

  hover(e) {
    if (this.mode !== "model" || e.buttons) return;
    this.ray(e);
    const hit = this.raycaster.intersectObjects(this.model.pickables())[0];
    const tip = document.getElementById("tip");
    if (!hit || !tip) {
      tip?.classList.add("hidden");
      this.renderer.domElement.style.cursor = "";
      return;
    }
    tip.textContent = this.model.describe(hit.object.userData.item);
    tip.style.left = `${e.clientX + 14}px`;
    tip.style.top = `${e.clientY + 14}px`;
    tip.classList.remove("hidden");
    this.renderer.domElement.style.cursor = "pointer";
  }

  click(e) {
    if (!this.downAt || Math.hypot(e.clientX - this.downAt[0], e.clientY - this.downAt[1]) > 5) return;
    document.getElementById("tip")?.classList.add("hidden");
    this.ray(e);
    if (this.mode === "model") {
      const hit = this.raycaster.intersectObjects(this.model.pickables())[0];
      if (!hit) return;
      const it = hit.object.userData.item;
      const token = this.last?.token ?? 0;
      if (it.kind === "layer") {
        this.openLayer = it.layer;
        this.pinned = true;
        this.split = false;
        this.heldAt = null;
        this.userMoved = false;
        this.onJump?.(token, 1 + it.layer * LAYER_OPS.length);
      } else if (it.kind === "op" && it.op === "attn" && !this.split) {
        this.split = true;
        this.pinned = true;
        this.userMoved = false;
        this.onJump?.(token, it.stage);
      } else {
        this.userMoved = false;
        this.onJump?.(token, it.stage);
      }
      return;
    }
    const hit = this.raycaster.intersectObjects(this.tiles.flat())[0];
    if (!hit) return;
    const { token, block } = hit.object.userData;
    const stage = block === 0 ? 0 : block === 13 ? STAGES.length - 1 : 1 + (block - 1) * LAYER_OPS.length + LAYER_OPS.length - 1;
    this.userMoved = false;
    this.onJump?.(token, stage);
  }
}
