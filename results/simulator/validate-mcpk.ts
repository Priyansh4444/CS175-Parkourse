// Compare our simulator's jump heights and durations with mcpk.wiki (1.9+ columns).
import { actions } from "../../src/controls.ts";
import { createOfflinePlayer } from "../../src/offline-player.ts";
const wiki = [0.0, 0.42, 0.7532, 1.0013, 1.1661, 1.2492, 1.2522, 1.1768, 1.0244, 0.7967, 0.4952, 0.1213, -0.3235, -0.8379, -1.4203, -2.0695, -2.7841, -3.5628, -4.4044, -5.3075];
// Standing jump on a big floor at y=0 (top 0), heights relative to the floor.
const floor = new Set<string>(); for (let x = -2; x <= 2; x++) for (let z = -2; z <= 2; z++) floor.add(`${x},-1,${z}`);
const p = createOfflinePlayer(floor); p.reset([0.5, 0, 0.5], 0);
const ours: number[] = [0];
let f = p.step(actions.run_jump as never, 0, 1)[0]!; ours.push(f.position[1]);
// Free fall after leaving: measure heights tick by tick with an open void (no floor after the jump starts? keep floor small -> we jump from a single pillar to see the tail).
const pillar = createOfflinePlayer(new Set(["0,-1,0"])); pillar.reset([0.5, 0, 0.5], 0);
const tail: number[] = [0];
for (let t = 1; t < 20; t++) { const g = pillar.step((t === 1 ? actions.run_jump : actions.run) as never, 0, 1)[0]!; tail.push(+g.position[1].toFixed(4)); }
console.log("tick | ours (sprint-jump off a pillar) | mcpk 1.9+ | diff");
tail.forEach((y, i) => console.log(i + 1, y, wiki[i], wiki[i] === undefined ? "" : (y - wiki[i]!).toFixed(4)));
// Duration to land at each height: first tick the jump reaches that height while falling.
for (const h of [1, 0, -1, -2, -3]) {
  const idx = tail.findIndex((y, i) => i > 6 && y <= h + 1e-9);
  console.log(`land at ${h >= 0 ? "+" : ""}${h}: ours ${idx + 1} ticks`);
}
