import assert from "node:assert/strict";
import { test } from "node:test";
import {
  decideLanding,
  index,
  type Model,
  SIZE,
  TRAINING_WORLD,
} from "./trajectory.ts";

test("the table only ever learns from one block with no target", () => {
  assert.deepEqual([...TRAINING_WORLD], ["0,0,0"]);
});

test("a flat landing is found from a path that starts on the ground", () => {
  // Routine 0 in the straight-ahead cell, half a block from the edge: three
  // ticks on the ground, then a jump that comes back down past the start
  // height 4.2 blocks ahead. Every other routine never leaves the ground.
  const model: Model = { D: new Float32Array(SIZE), Y: new Float32Array(SIZE) };
  const heights = [
    0, 0, 0, 0.42, 0.75, 1, 1.17, 1.25, 1.25, 1.18, 1.02, 0.8, 0.5, 0.12, -0.32,
  ];
  const base = index(0, 12, 0);
  for (let k = 0; k < 60; k++) {
    model.D[base + k] = 0.3 * k;
    model.Y[base + k] = heights[k] ?? -5;
  }
  const start: [number, number, number, number, number] = [0, 1, 0, 1, 1];
  const target: [number, number, number, number, number] = [0, 1, 4, 5, 1];
  assert.equal(decideLanding(model, [0.5, 1, 0.5], start, target), 0);
  // Two blocks up is above this path's 1.25-block peak, so nothing lands.
  const raised: [number, number, number, number, number] = [0, 1, 4, 5, 3];
  assert.equal(decideLanding(model, [0.5, 1, 0.5], start, raised), null);
});
