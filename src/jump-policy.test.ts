import assert from "node:assert/strict";
import { test } from "node:test";
import { assertHeldOut, type Policy, stateOf } from "./jump-policy.ts";

test("a rotation or reflection cannot move a training geometry into the holdout", () => {
  const policy: Policy = { version: 1, training: [[4, 1, 1]], rows: [] };
  assert.throws(
    () => assertHeldOut(policy, [[-1, 1, 4]]),
    /appeared in training/,
  );
  assert.throws(
    () => assertHeldOut(policy, [[4, 1, -1]]),
    /appeared in training/,
  );
  assert.doesNotThrow(() =>
    assertHeldOut(policy, [
      [4, 0, 1],
      [4, 1, 0],
    ]),
  );
});

test("rotated and reflected launches share the same observation", () => {
  const state = stateOf([4, 1, 1], [0.19, -0.14]);
  assert.deepEqual(stateOf([-1, 1, 4], [0.14, 0.19]), state);
  assert.deepEqual(stateOf([4, 1, -1], [0.19, 0.14]), state);
});
