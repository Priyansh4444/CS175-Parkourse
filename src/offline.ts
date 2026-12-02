// Same JSON-lines protocol as minecraft.ts, but simulates the bot offline.
// Mineflayer predicts its own movement with prismarine-physics. This file runs
// that physics engine against the course platforms, so no server is needed.
import { readFileSync } from "node:fs";
import { serve } from "./controls.ts";
import { createOfflinePlayer } from "./offline-player.ts";

const map = process.argv[2] ?? "";
if (!["1", "2", "3"].includes(map)) {
  throw new Error("Usage: node src/offline.ts 1|2|3");
}

// Each platform row is the top face of solid blocks one level below top_y.
const solid = new Set<string>();
const rows = readFileSync(
  new URL(`../parkour/maps/map${map}-platforms.csv`, import.meta.url),
  "utf8",
)
  .trim()
  .split("\n")
  .slice(1);
for (const row of rows) {
  const [, minX, maxX, minZ, maxZ, topY] = row.split(",").map(Number);
  if ([minX, maxX, minZ, maxZ, topY].some((n) => !Number.isFinite(n))) {
    throw new Error(`Bad platform row: ${row}`);
  }
  for (let x = Number(minX); x < Number(maxX); x++) {
    for (let z = Number(minZ); z < Number(maxZ); z++) {
      solid.add(`${x},${Number(topY) - 1},${z}`);
    }
  }
}

const player = createOfflinePlayer(solid);
console.error("Offline ParkourseBot ready");
await serve({
  async reset(start, yaw) {
    return player.reset(start, yaw);
  },
  async step(buttons, yaw, ticks) {
    const [first, second] = player.step(buttons, yaw, ticks);
    if (!first || (ticks === 2 && !second))
      throw new Error("Missing physics frame");
    return second ? [first, second] : [first];
  },
});
