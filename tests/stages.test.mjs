import { test } from "node:test";
import assert from "node:assert/strict";
import { STAGES, STAGES_PER_TOKEN, STAGE_PICK, ANCHORS, move, blockOf, layerStart } from "../src/stages.js";

test("136 stages per token, in order", () => {
  assert.equal(STAGES_PER_TOKEN, 1 + 12 * 11 + 3);
  assert.equal(STAGES[0].kind, "embed");
  assert.equal(STAGES[layerStart(0)].op, "ln1");
  assert.equal(STAGES[layerStart(11) + 10].op, "add2");
  assert.deepEqual(STAGES.slice(-3).map((s) => s.kind), ["lnf", "logits", "pick"]);
  assert.equal(ANCHORS.length, 14); // embed, 12 layers, final norm
  assert.equal(blockOf(0), 0);
  assert.equal(blockOf(layerStart(4)), 5);
  assert.equal(blockOf(STAGE_PICK), 13);
});

test("operation steps walk every stage and cross tokens", () => {
  let at = { token: 0, stage: 0 };
  let n = 0;
  while (!(at.token === 1 && at.stage === 0)) {
    at = move(at, "op", 1, 3);
    n++;
  }
  assert.equal(n, STAGES_PER_TOKEN);
  assert.deepEqual(move({ token: 1, stage: 0 }, "op", -1, 3), { token: 0, stage: STAGE_PICK });
  assert.deepEqual(move({ token: 0, stage: 0 }, "op", -1, 3), { token: 0, stage: 0 });
  assert.deepEqual(move({ token: 2, stage: STAGE_PICK }, "op", 1, 3), { token: 3, stage: 0, generate: true });
});

test("layer steps visit each block once", () => {
  const seen = [];
  let at = { token: 0, stage: 0 };
  for (let i = 0; i < 15; i++) {
    seen.push(at.stage);
    at = move(at, "layer", 1, 2);
  }
  assert.deepEqual(seen, [...ANCHORS, STAGE_PICK]);
  assert.deepEqual(at, { token: 1, stage: 0 });
  assert.deepEqual(move({ token: 1, stage: 0 }, "layer", -1, 2), { token: 0, stage: ANCHORS[13] });
});

test("token steps land on predictions", () => {
  assert.deepEqual(move({ token: 0, stage: 5 }, "token", 1, 3), { token: 0, stage: STAGE_PICK });
  assert.deepEqual(move({ token: 0, stage: STAGE_PICK }, "token", 1, 3), { token: 1, stage: STAGE_PICK });
  assert.deepEqual(move({ token: 2, stage: STAGE_PICK }, "token", 1, 3), { token: 3, stage: STAGE_PICK, generate: true });
  assert.deepEqual(move({ token: 2, stage: STAGE_PICK }, "token", -1, 3), { token: 1, stage: STAGE_PICK });
  assert.deepEqual(move({ token: 0, stage: 7 }, "token", -1, 3), { token: 0, stage: 0 });
});
