// A learned trajectory table: a tabular model of where each jump routine carries
// the bot, filled from the bot's own jumps off a lone block with no target.
//
// Cells are (heading angle, distance to the takeoff edge). Turning a jump 90
// degrees or mirroring it changes no outcome, so headings fold into 0-45 degrees.
// Each cell stores, per routine and tick, the distance moved along the heading
// and the height. Any jump is answered by reading those paths: the bot takes the
// routine whose path comes down through the target's top with the widest margin.
// Every input is fixed before takeoff, so there are no midair decisions.
//
//   node src/trajectory.ts build DIR          fill the table (about 6 minutes)
//   node src/trajectory.ts serve DIR          answer decisions as JSON lines
//   node src/trajectory.ts bench DIR [STARTS] every encyclopedia jump
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";
import { actions } from "./controls.ts";
import { createOfflinePlayer } from "./offline-player.ts";

type Vec = [number, number, number];
/** minX, maxX, minZ, maxZ, topY */
type Box = [number, number, number, number, number];
type Move = keyof typeof actions;
type Routine = { back: number; run: number; air: number };
type Model = { D: Float32Array; Y: Float32Array };
type Player = ReturnType<typeof createOfflinePlayer>;

/** Same order as ROUTINES in parkour/grounded.py. */
export const ROUTINES: Routine[] = [0, 2, 4, 6, 8].flatMap((back) =>
  Array.from({ length: 15 }, (_, run) =>
    [2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32].map((air) => ({ back, run, air })),
  ).flat(),
);
const TICKS = 60;
const THETA_STEP = 5;
const THETA_BINS = 45 / THETA_STEP + 1;
const EDGE_MIN = 0.2;
const EDGE_STEP = 0.025;
const EDGE_BINS = 29;
const SIZE = THETA_BINS * EDGE_BINS * ROUTINES.length * TICKS;

export function steps(r: Routine): [Move, number][] {
  const phases: [Move, number][] = [
    ["back", r.back],
    ["run", r.run],
    ["run_jump", 1],
    ["run", r.air],
    ["idle", 80],
  ];
  return phases.filter(([, n]) => n > 0);
}

const index = (ti: number, ei: number, ri: number) =>
  ((ti * EDGE_BINS + ei) * ROUTINES.length + ri) * TICKS;

/** Play every routine from every cell, off a lone block in open air. */
function build(): Model {
  const player = createOfflinePlayer(new Set(["0,0,0"]));
  const D = new Float32Array(SIZE);
  const Y = new Float32Array(SIZE);
  for (let ti = 0; ti < THETA_BINS; ti++) {
    const r = (ti * THETA_STEP * Math.PI) / 180;
    const ux = Math.sin(r);
    const uz = Math.cos(r);
    const yaw = (Math.atan2(-ux, uz) * 180) / Math.PI;
    // The heading line through the block center leaves the block here.
    const exit = Math.min(ux > 1e-9 ? 0.5 / ux : Infinity, 0.5 / uz);
    for (let ei = 0; ei < EDGE_BINS; ei++) {
      const back = exit - (EDGE_MIN + ei * EDGE_STEP);
      const start: Vec = [0.5 + ux * back, 1, 0.5 + uz * back];
      ROUTINES.forEach((routine, ri) => {
        const base = index(ti, ei, ri);
        player.reset(start, yaw);
        let k = 0;
        for (const [move, n] of steps(routine)) {
          for (let i = 0; i < n && k < TICKS; i++, k++) {
            const [frame] = player.step(actions[move], yaw, 1);
            if (frame === undefined) throw new Error("Missing physics frame");
            const [x, y, z] = frame.position;
            D[base + k] = (x - start[0]) * ux + (z - start[2]) * uz;
            Y[base + k] = y - 1;
          }
        }
      });
    }
  }
  return { D, Y };
}

function save(dir: string, model: Model) {
  mkdirSync(dir, { recursive: true });
  writeFileSync(`${dir}/d.f32`, model.D);
  writeFileSync(`${dir}/y.f32`, model.Y);
}

function load(dir: string): Model {
  const read = (name: string) => {
    const bytes = readFileSync(`${dir}/${name}.f32`);
    const values = new Float32Array(bytes.buffer, bytes.byteOffset, SIZE);
    if (bytes.byteLength !== SIZE * 4) {
      throw new Error(`${dir} has a different table size; rebuild it`);
    }
    return values;
  };
  return { D: read("d"), Y: read("y") };
}

/** Turn and mirror the layout so the heading lies between 0 and 45 degrees. */
function canonical(pose: Vec, aimAt: Box, boxes: Box[]) {
  const cx = (aimAt[0] + aimAt[1]) / 2 - pose[0];
  const cz = (aimAt[2] + aimAt[3]) / 2 - pose[2];
  const turns: ((x: number, z: number) => [number, number])[] = [
    (x, z) => [x, z],
    (x, z) => [z, -x],
    (x, z) => [-x, -z],
    (x, z) => [-z, x],
  ];
  for (const turn of turns) {
    for (const mirror of [1, -1]) {
      const f = (x: number, z: number): [number, number] => {
        const [a, b] = turn(x, z);
        return [a * mirror, b];
      };
      const [hx, hz] = f(cx, cz);
      if (hz > 0 && hx >= 0 && hx <= hz + 1e-12) {
        const move = (b: Box): Box => {
          const [x0, z0] = f(b[0], b[2]);
          const [x1, z1] = f(b[1], b[3]);
          return [
            Math.min(x0, x1),
            Math.max(x0, x1),
            Math.min(z0, z1),
            Math.max(z0, z1),
            b[4],
          ];
        };
        const [px, pz] = f(pose[0], pose[2]);
        const length = Math.hypot(hx, hz);
        return {
          theta: (Math.atan2(hx, hz) * 180) / Math.PI,
          u: [hx / length, hz / length] as [number, number],
          pose: [px, pose[1], pz] as Vec,
          boxes: boxes.map(move),
        };
      }
    }
  }
  throw new Error("The bot is standing on its target");
}

/** Distances along a ray where it is inside a box (empty if it misses). */
function span(p: Vec, u: [number, number], b: Box): [number, number] {
  let near = -Infinity;
  let far = Infinity;
  for (const [o, d, lo, hi] of [
    [p[0], u[0], b[0], b[1]],
    [p[2], u[1], b[2], b[3]],
  ] as const) {
    if (Math.abs(d) < 1e-9) {
      if (o < lo || o > hi) return [Infinity, -Infinity];
      continue;
    }
    const a = (lo - o) / d;
    const c = (hi - o) / d;
    near = Math.max(near, Math.min(a, c));
    far = Math.min(far, Math.max(a, c));
  }
  return [near, far];
}

function cell(theta: number, edge: number) {
  const ti = Math.min(THETA_BINS - 1, Math.round(theta / THETA_STEP));
  const ei = Math.round((edge - EDGE_MIN) / EDGE_STEP);
  return { ti, ei: Math.max(0, Math.min(EDGE_BINS - 1, ei)) };
}

/** The routine whose path comes down through the target's top, or null. */
export function decideLanding(
  model: Model,
  pose: Vec,
  start: Box,
  target: Box,
): number | null {
  const c = canonical(pose, target, [start, target]);
  const [s, t] = c.boxes as [Box, Box];
  const edge = span(c.pose, c.u, s)[1];
  const [a, b] = span(c.pose, c.u, t);
  const rise = t[4] - s[4];
  const { ti, ei } = cell(c.theta, edge);
  // The hitbox is a 0.6 square, so it reaches this far past the feet.
  const th = (ti * THETA_STEP * Math.PI) / 180;
  const h = 0.3 * (Math.sin(th) + Math.cos(th));
  let best: number | null = null;
  let bestMargin = -Infinity;
  for (let ri = 0; ri < ROUTINES.length; ri++) {
    const base = index(ti, ei, ri);
    for (let k = 1; k < TICKS; k++) {
      const d = model.D[base + k] ?? 0;
      const y = model.Y[base + k] ?? 0;
      const above = (model.Y[base + k - 1] ?? 0) > rise + 1e-6;
      if (d > a - h && d < b + h && y < rise - 1e-6 && !above) break;
      if (above && y <= rise + 1e-6) {
        const margin = Math.min(d - (a - h), b + h - d);
        if (margin >= 0 && margin > bestMargin) {
          best = ri;
          bestMargin = margin;
        }
        break;
      }
      if (y < Math.min(rise, 0) - 2) break;
    }
  }
  return best;
}

const aim = (pose: Vec, b: Box) =>
  (Math.atan2(-((b[0] + b[1]) / 2 - pose[0]), (b[2] + b[3]) / 2 - pose[2]) *
    180) /
  Math.PI;

function lands(player: Player, pose: Vec, target: Box, r: Routine) {
  const yaw = aim(pose, target);
  const floor = Math.min(1, target[4]) - 1;
  player.reset(pose, yaw);
  for (const [move, n] of steps(r)) {
    for (let i = 0; i < n; i++) {
      const [f] = player.step(actions[move], yaw, 1);
      if (f === undefined) return false;
      const [x, y, z] = f.position;
      const over = target[0] <= x && x <= target[1];
      if (f.on_ground && over && target[2] <= z && z <= target[3]) {
        if (Math.abs(y - target[4]) <= 0.1) return true;
      }
      if (y < floor) return false;
    }
  }
  return false;
}

function rng(seed: number) {
  let x = seed >>> 0 || 1;
  return () => {
    x ^= x << 13;
    x >>>= 0;
    x ^= x >>> 17;
    x ^= x << 5;
    x >>>= 0;
    return x / 4294967296;
  };
}

function csv(name: string) {
  const [header, ...rows] = readFileSync(
    new URL(`../parkour/maps/${name}`, import.meta.url),
    "utf8",
  )
    .trim()
    .split("\n");
  const keys = (header ?? "").split(",");
  return rows.map((line) => {
    const values = line.split(",");
    return Object.fromEntries(keys.map((k, i) => [k, values[i] ?? ""]));
  });
}

/** Each encyclopedia jump from random starts: policy success and the ceiling. */
function bench(dir: string, starts: number) {
  const model = load(dir);
  const start: Box = [0, 1, 0, 1, 1];
  for (const jump of csv("encyclopedia-jumps.csv")) {
    const g = Number(jump.gap);
    const side = Number(jump.side);
    const rise = Number(jump.rise);
    const goal: Box = [side, side + 1, g + 1, g + 2, rise + 1];
    const player = createOfflinePlayer(
      new Set(["0,0,0", `${side},${rise},${g + 1}`]),
    );
    const random = rng(99);
    let landed = 0;
    let reachable = 0;
    let decided = 0;
    const times: number[] = [];
    for (let i = 0; i < starts; i++) {
      const pose: Vec = [0.2 + 0.6 * random(), 1, 0.2 + 0.6 * random()];
      const t = performance.now();
      const pick = decideLanding(model, pose, start, goal);
      times.push(performance.now() - t);
      const play = (r: Routine) => lands(player, pose, goal, r);
      const routine = pick === null ? undefined : ROUTINES[pick];
      const ok = routine !== undefined && play(routine);
      if (routine !== undefined) decided++;
      if (ok) landed++;
      if (ok || ROUTINES.some(play)) reachable++;
    }
    times.sort((x, y) => x - y);
    const medianMs = times[starts >> 1];
    const row = { ...jump, starts, decided, landed, reachable, medianMs };
    console.log(JSON.stringify(row));
  }
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const [command, dir = "checkpoints/trajectory", count] =
    process.argv.slice(2);
  if (command === "build") {
    if (!existsSync(`${dir}/d.f32`)) save(dir, build());
    console.error("Built the trajectory table");
  } else if (command === "bench") {
    bench(dir, Number(count ?? 30));
  } else if (command === "serve") {
    const model = load(dir);
    for await (const line of createInterface({ input: process.stdin })) {
      try {
        const m = JSON.parse(line) as { pose: Vec; start: Box; target: Box };
        const result = decideLanding(model, m.pose, m.start, m.target);
        process.stdout.write(`${JSON.stringify({ result })}\n`);
      } catch (error) {
        const text = error instanceof Error ? error.message : String(error);
        process.stdout.write(`${JSON.stringify({ error: text })}\n`);
      }
    }
  } else {
    throw new Error(
      "Usage: node src/trajectory.ts build|serve|bench DIR [STARTS]",
    );
  }
}
