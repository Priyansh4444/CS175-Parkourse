import assert from "node:assert/strict";
import { test } from "node:test";
import { actions } from "./controls.ts";
import { createOfflinePlayer } from "./offline-player.ts";

// mcpk.wiki "Tiers" table, 1.9+ column: height each tick after a jump.
// https://www.mcpk.wiki/wiki/Tiers
const MCPK = [
  0, 0.42, 0.7532, 1.0013, 1.1661, 1.2492, 1.2522, 1.1768, 1.0244, 0.7967,
  0.4952, 0.1213, -0.3235, -0.8379, -1.4203, -2.0695, -2.7841, -3.5628, -4.4044,
  -5.3075,
];

test("jump heights match the mcpk.wiki table tick for tick", () => {
  const player = createOfflinePlayer(new Set(["0,-1,0"]));
  player.reset([0.5, 0, 0.5], 0);
  const heights = [0];
  for (let tick = 1; tick < MCPK.length; tick++) {
    const move = tick === 1 ? actions.run_jump : actions.run;
    const [frame] = player.step(move, 0, 1);
    heights.push(Number(frame?.position[1].toFixed(4)));
  }
  assert.deepEqual(heights, MCPK);
});
