// Small three.js helpers shared by the 3D views.
import * as THREE from "three";

// Diverging colour as bytes, matching view.js: violet negative, dark zero, cyan positive.
export function rgb(x, scale) {
  const t = Math.max(-1, Math.min(1, x / scale));
  const a = Math.abs(t) ** 0.7;
  const base = [18, 22, 30];
  const c = t >= 0 ? [90, 209, 196] : [169, 140, 240];
  return base.map((b, i) => Math.round(b + (c[i] - b) * a));
}
export function scaleOf(v) {
  const a = Float32Array.from(v, Math.abs).sort();
  return a[Math.min(a.length - 1, Math.floor(a.length * 0.99))] || 1;
}
export function vectorTexture(v, cols) {
  const rows = Math.ceil(v.length / cols);
  const data = new Uint8Array(cols * rows * 4);
  const s = scaleOf(v);
  for (let i = 0; i < v.length; i++) {
    // DataTexture rows run bottom-up; flip so index 0 is top-left like the 2D grids.
    const r = rows - 1 - Math.floor(i / cols);
    const c = i % cols;
    const [R, G, B] = rgb(v[i], s);
    const o = (r * cols + c) * 4;
    data[o] = R;
    data[o + 1] = G;
    data[o + 2] = B;
    data[o + 3] = 255;
  }
  const tex = new THREE.DataTexture(data, cols, rows, THREE.RGBAFormat);
  tex.magFilter = THREE.NearestFilter;
  tex.minFilter = THREE.LinearFilter;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}
export function textSprite(text, { size = 0.34, colour = "#c5cad4", weight = 500, mono = false } = {}) {
  const font = `${weight} 48px ${mono ? '"IBM Plex Mono", ui-monospace, monospace' : "Inter, system-ui, sans-serif"}`;
  const c = document.createElement("canvas");
  const g = c.getContext("2d");
  g.font = font;
  const w = Math.ceil(g.measureText(text).width) + 16;
  c.width = w;
  c.height = 64;
  g.font = font;
  g.fillStyle = colour;
  g.textBaseline = "middle";
  g.fillText(text, 8, 34);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false }));
  sp.scale.set((size * w) / 64, size, 1);
  sp.userData.width = (size * w) / 64;
  return sp;
}
export function disposeTree(obj) {
  obj.traverse((o) => {
    o.geometry?.dispose?.();
    const m = o.material;
    if (m) for (const mm of Array.isArray(m) ? m : [m]) {
      mm.map?.dispose?.();
      mm.dispose?.();
    }
  });
}

