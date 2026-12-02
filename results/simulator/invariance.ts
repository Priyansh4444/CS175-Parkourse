// Does rotating, mirroring, or moving a jump change the physics outcome?
// Same jump, same start relative to the start block, bot aimed at the target:
// play all 825 routines and compare every ending with the original layout.
import { actions } from "../../src/controls.ts";
import { createOfflinePlayer } from "../../src/offline-player.ts";

type Vec = [number, number, number];
const BACK = [0, 2, 4, 6, 8], AIR = [2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32];
const ROUTINES: [number, number, number][] = [];
for (const b of BACK) for (let r = 0; r <= 14; r++) for (const a of AIR) ROUTINES.push([b, r, a]);

// A transform maps a point in the original jump's frame to the world.
type T = { name: string; f: (x: number, z: number) => [number, number]; dy: number };
const T: T[] = [
  { name: "original", f: (x, z) => [x, z], dy: 0 },
  { name: "rotate 90", f: (x, z) => [z, -x], dy: 0 },
  { name: "rotate 180", f: (x, z) => [-x, -z], dy: 0 },
  { name: "rotate 270", f: (x, z) => [-z, x], dy: 0 },
  { name: "mirror", f: (x, z) => [-x, z], dy: 0 },
  { name: "move +1000,+40,-777", f: (x, z) => [x + 1000, z - 777], dy: 40 },
  { name: "rotate 90 + move", f: (x, z) => [z - 3000, -x + 2500], dy: -30 },
];
const jumps = (process.env.JUMPS ?? "3,4,4-2,6-5,3>1+1,4>1,5>1-3,3>2,5>2-3,3>4-1,5>3-4,4>4-2,2>2+1,8-14,5>5-6").split(",");

function build(name: string, t: T) {
  const m = /^(\d+)(?:>(\d+))?([+-]\d+)?$/.exec(name)!;
  const gap = +m[1]!, side = +(m[2] ?? 0), rise = +(m[3] ?? 0);
  // Blocks are unit cells; transform the cell's center, then floor back to a cell.
  const cell = (x: number, y: number, z: number): Vec => { const [a, b] = t.f(x + 0.5, z + 0.5); return [Math.floor(a), y + t.dy, Math.floor(b)]; };
  const s = cell(0, 0, 0), g = cell(side, rise, gap + 1);
  const solid = new Set([s.join(","), g.join(",")]);
  const target = [g[0], g[0] + 1, g[2], g[2] + 1, g[1] + 1] as const;
  const place = (x: number, z: number): Vec => { const [a, b] = t.f(x, z); return [a, 1 + t.dy, b]; };
  return { player: createOfflinePlayer(solid), target, floor: Math.min(1, rise + 1) - 1 + t.dy, place };
}
function play(L: ReturnType<typeof build>, start: Vec, [b, r, a]: [number, number, number]) {
  const tx = (L.target[0] + L.target[1]) / 2 - start[0], tz = (L.target[2] + L.target[3]) / 2 - start[2];
  const yaw = (Math.atan2(-tx, tz) * 180) / Math.PI;
  L.player.reset(start, yaw);
  let ticks = 0;
  for (const [btn, n] of [[actions.back, b], [actions.run, r], [actions.run_jump, 1], [actions.run, a], [actions.idle, 60]] as const) for (let i = 0; i < n; i++) {
    const f = L.player.step(btn as never, yaw, 1)[0]!; ticks++;
    const [x, y, z] = f.position, t = L.target;
    if (f.on_ground && t[0] <= x && x <= t[1] && t[2] <= z && z <= t[3] && Math.abs(y - t[4]) <= 0.1) return `landed@${ticks}`;
    if (y < L.floor) return `fell@${ticks}`;
  }
  return "timeout";
}
const starts: [number, number][] = [[0.5, 0.5], [0.3, 0.7], [0.72, 0.31]];
const out: Record<string, { same: number; total: number; landedOriginal: number; firstDiff?: string }> = {};
const t0 = Date.now();
for (const j of jumps) {
  const base = build(j, T[0]!);
  const ref = starts.map(([x, z]) => ROUTINES.map((rt) => play(base, base.place(x, z), rt)));
  for (const t of T.slice(1)) {
    const L = build(j, t);
    const o = (out[t.name] ??= { same: 0, total: 0, landedOriginal: 0 });
    starts.forEach(([x, z], k) => ROUTINES.forEach((rt, i) => {
      const e = play(L, L.place(x, z), rt);
      o.total++;
      if (ref[k]![i]!.startsWith("landed")) o.landedOriginal++;
      if (e === ref[k]![i]) o.same++; else o.firstDiff ??= `${j} start${k} routine${rt}: ${ref[k]![i]} vs ${e}`;
    }));
  }
}
console.log(JSON.stringify({ jumps: jumps.length, secs: (Date.now() - t0) / 1000, results: out }, null, 1));
