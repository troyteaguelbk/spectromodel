// The ordered list of stages one token passes through, and how stepping moves between them.
//
// A token's journey: embedding → 12 layers × 11 operations → final norm → scores → pick.
// The cursor is (token index, stage index). Stepping can move by one operation, to the start
// of the next layer, or to the next token's prediction.

export const N_LAYER = 12;

export const LAYER_OPS = [
  {
    op: "ln1",
    label: "Normalize",
    title: "Layer norm before attention",
    explain:
      "The residual stream is rescaled to average 0 and spread 1, then each of the 768 numbers gets a learned gain and offset. This keeps values in a steady range for the next step.",
  },
  {
    op: "qkv",
    label: "Q · K · V",
    title: "Queries, keys and values",
    explain:
      "One matrix multiply turns the 768 numbers into three 768-number vectors, each split into 12 heads of 64. A query asks “what am I looking for?”, a key says “what do I contain?”, and a value is what gets passed along if a key matches.",
  },
  {
    op: "attn",
    label: "Attention",
    title: "Attention weights",
    explain:
      "Each head compares this token's query with the key of every token so far, including itself; tokens can't see ahead. A softmax turns the scores into weights that add up to 1. Each row below is one head.",
  },
  {
    op: "mix",
    label: "Mix",
    title: "Mix the values",
    explain:
      "Each head adds up the value vectors of earlier tokens, weighted by its attention. This is the only step where information moves between tokens. The 12 heads' results are placed side by side.",
  },
  {
    op: "proj",
    label: "Project",
    title: "Attention output projection",
    explain: "A 768 × 768 matrix blends the 12 heads' results into one update for the residual stream.",
  },
  {
    op: "add1",
    label: "Add",
    title: "Add to the residual stream",
    explain:
      "The attention update is added to the residual stream. Nothing is overwritten: each layer adds to the running total, which is why it's called a residual stream.",
  },
  {
    op: "ln2",
    label: "Normalize",
    title: "Layer norm before the feed-forward network",
    explain: "The updated stream is normalized again, the same way as before attention, with its own learned gain and offset.",
  },
  {
    op: "up",
    label: "Expand",
    title: "Feed-forward: expand to 3,072",
    explain:
      "A 768 × 3,072 matrix projects the token into a space four times wider. Each of the 3,072 numbers measures how strongly one learned pattern is present. This step works on this token alone.",
  },
  {
    op: "gelu",
    label: "GELU",
    title: "GELU activation",
    explain:
      "GELU keeps positive values and squashes negative ones toward zero, so only patterns that are clearly present pass through. Without this bend, the two matrices would collapse into one.",
  },
  {
    op: "down",
    label: "Contract",
    title: "Feed-forward: back to 768",
    explain: "A 3,072 × 768 matrix turns the active patterns into an update for the residual stream.",
  },
  {
    op: "add2",
    label: "Add",
    title: "Add to the residual stream",
    explain: "The feed-forward update is added to the stream. The result is this layer's output and the next layer's input.",
  },
];

export const STAGES = [
  {
    kind: "embed",
    label: "Embed",
    title: "Token and position embeddings",
    explain:
      "The token's ID selects one row of a 50,257 × 768 table: its learned meaning. A second table adds where it sits in the text. Their sum starts the residual stream, a 768-number vector that every layer reads and adds to.",
  },
  ...Array.from({ length: N_LAYER }, (_, layer) => LAYER_OPS.map((o) => ({ kind: "layer", layer, ...o }))).flat(),
  {
    kind: "lnf",
    label: "Final norm",
    title: "Final layer norm",
    explain: "After the 12th layer the stream is normalized one last time, ready to be compared with every word in the vocabulary.",
  },
  {
    kind: "logits",
    label: "Scores",
    title: "Scores for all 50,257 tokens",
    explain:
      "The normalized stream is multiplied by the same embedding table used at the start, run in reverse. Each vocabulary token gets a score (a logit): the dot product of its embedding with the stream. Higher means more likely next.",
  },
  {
    kind: "pick",
    label: "Pick",
    title: "Probabilities and the next token",
    explain:
      "A softmax turns the scores into probabilities that sum to 100%. Inside the prompt, the next token is already given, so you can compare it with the model's guess. At the end, one is chosen: the top one, or a random draw at the temperature you set.",
  },
];

export const STAGES_PER_TOKEN = STAGES.length; // 136
export const STAGE_PICK = STAGES_PER_TOKEN - 1;

/** Stage indices that begin a block: embedding, each layer's first operation, the final norm. */
export const ANCHORS = STAGES.map((s, i) => (s.kind !== "layer" || s.op === "ln1" || s.kind === "lnf" ? i : -1))
  .filter((i) => i >= 0 && STAGES[i].kind !== "logits" && STAGES[i].kind !== "pick");

/** Index of a layer's first stage (layer is 0-based). */
export const layerStart = (layer) => 1 + layer * LAYER_OPS.length;

/**
 * Where a step lands. Returns { token, stage, generate } where generate means the move goes
 * past the last token and a new token must be produced first.
 * @param {{token:number, stage:number}} at
 * @param {"op"|"layer"|"token"} by
 * @param {1|-1} dir
 * @param {number} count  tokens currently available
 */
export function move(at, by, dir, count) {
  let { token, stage } = at;
  if (by === "op") {
    stage += dir;
    if (stage >= STAGES_PER_TOKEN) {
      if (token + 1 >= count) return { token: token + 1, stage: 0, generate: true };
      return { token: token + 1, stage: 0 };
    }
    if (stage < 0) return token > 0 ? { token: token - 1, stage: STAGE_PICK } : { token: 0, stage: 0 };
    return { token, stage };
  }
  if (by === "layer") {
    if (dir > 0) {
      const next = ANCHORS.find((a) => a > stage);
      if (next !== undefined) return { token, stage: next };
      if (stage < STAGE_PICK) return { token, stage: STAGE_PICK };
      if (token + 1 >= count) return { token: token + 1, stage: 0, generate: true };
      return { token: token + 1, stage: 0 };
    }
    const prev = [...ANCHORS].reverse().find((a) => a < stage);
    if (prev !== undefined) return { token, stage: prev };
    if (token > 0) return { token: token - 1, stage: ANCHORS[ANCHORS.length - 1] };
    return { token: 0, stage: 0 };
  }
  // by token: land on predictions
  if (dir > 0) {
    if (stage < STAGE_PICK) return { token, stage: STAGE_PICK };
    if (token + 1 >= count) return { token: token + 1, stage: STAGE_PICK, generate: true };
    return { token: token + 1, stage: STAGE_PICK };
  }
  if (stage > 0 && stage < STAGE_PICK) return { token, stage: 0 };
  return token > 0 ? { token: token - 1, stage: STAGE_PICK } : { token: 0, stage: 0 };
}

/** The block (0 = embedding, 1–12 = layers, 13 = output) a stage belongs to. */
export function blockOf(stage) {
  const s = STAGES[stage];
  if (s.kind === "embed") return 0;
  if (s.kind === "layer") return s.layer + 1;
  return N_LAYER + 1;
}

/** The vectors a stage displays, taken from one token's trace. */
export function stageVectors(trace, stage) {
  const s = STAGES[stage];
  if (s.kind === "embed")
    return [
      { name: "Token embedding", v: trace.tokEmb },
      { name: "Position embedding", v: trace.posEmb },
      { name: "Residual stream (sum)", v: trace.x0 },
    ];
  if (s.kind === "lnf") return [{ name: "Normalized stream", v: trace.final }];
  if (s.kind !== "layer") return [];
  const L = trace.layers[s.layer];
  switch (s.op) {
    case "ln1":
      return [{ name: "Residual stream in", v: L.residIn }, { name: "Normalized", v: L.ln1 }];
    case "qkv":
      return [{ name: "Query", v: L.q, heads: 12 }, { name: "Key", v: L.k, heads: 12 }, { name: "Value", v: L.v, heads: 12 }];
    case "attn":
      return [];
    case "mix":
      return [{ name: "Mixed values (12 heads × 64)", v: L.z, heads: 12 }];
    case "proj":
      return [{ name: "Attention update", v: L.attnOut }];
    case "add1":
      return [{ name: "Stream before", v: L.residIn }, { name: "+ attention update", v: L.attnOut }, { name: "= stream after", v: L.residMid }];
    case "ln2":
      return [{ name: "Normalized", v: L.ln2 }];
    case "up":
      return [{ name: "Feed-forward input (3,072)", v: L.mlpPre }];
    case "gelu":
      return [{ name: "Before GELU", v: L.mlpPre }, { name: "After GELU", v: L.mlpAct }];
    case "down":
      return [{ name: "Feed-forward update", v: L.mlpOut }];
    case "add2":
      return [{ name: "Stream before", v: L.residMid }, { name: "+ feed-forward update", v: L.mlpOut }, { name: "= layer output", v: L.residOut }];
  }
  return [];
}

export function stats(v) {
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let sq = 0;
  let zeros = 0;
  for (const x of v) {
    if (x < min) min = x;
    if (x > max) max = x;
    sum += x;
    sq += x * x;
    if (Math.abs(x) < 1e-3) zeros++;
  }
  return { min, max, mean: sum / v.length, norm: Math.sqrt(sq), nearZero: zeros / v.length };
}
