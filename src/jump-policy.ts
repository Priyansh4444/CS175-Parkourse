import { actions } from "./controls.ts";
import { createOfflinePlayer } from "./offline-player.ts";

export type Geometry = readonly [x: number, rise: number, z: number];
export type Offset = readonly [x: number, z: number];
type State = readonly [
  targetDistance: number,
  runway: number,
  backupRoom: number,
  lateralOffset: number,
  bearing: number,
];
type Routine = { backupTicks: number; runupTicks: number; airRunTicks: number };
type Row = {
  readonly rise: number;
  readonly state: State;
  readonly values: readonly number[];
};

export type Policy = {
  readonly version: 1;
  readonly training: readonly Geometry[];
  readonly rows: readonly Row[];
};

export const HOLDOUT: readonly Geometry[] = [
  [2, 0, 1],
  [3, 0, 2],
  [4, 0, 1],
  [2, 1, 2],
  [3, 1, 1],
  [4, 1, 1],
];

const ROUTINES: Routine[] = [];
for (const backupTicks of [0, 2, 4]) {
  for (let runupTicks = 0; runupTicks <= 8; runupTicks++) {
    for (const airRunTicks of [4, 6, 8, 10, 12, 14]) {
      ROUTINES.push({ backupTicks, runupTicks, airRunTicks });
    }
  }
}

const GRID = [-0.27, -0.18, -0.09, 0, 0.09, 0.18, 0.27];
const WEIGHTS: State = [1, 0.9, 0.6, 0.5, 0.2];
const BANDWIDTH = 0.28;
const AXES = [0, 1, 2, 3, 4] as const;
const TAKEOFF_TOP = 64;

function canonical([x, rise, z]: Geometry): Geometry {
  return [
    Math.max(Math.abs(x), Math.abs(z)),
    rise,
    Math.min(Math.abs(x), Math.abs(z)),
  ];
}

export function geometryKey(geometry: Geometry): string {
  return canonical(geometry).join(",");
}

function trainingLayouts(): Geometry[] {
  const heldOut = new Set(HOLDOUT.map(geometryKey));
  const layouts: Geometry[] = [];
  for (const rise of [0, 1]) {
    for (let x = 2; x <= 4; x++) {
      for (let z = 0; z <= x; z++) {
        const layout: Geometry = [x, rise, z];
        if (Math.hypot(x, z) <= 4.25 && !heldOut.has(geometryKey(layout))) {
          layouts.push(layout);
        }
      }
    }
  }
  return layouts;
}

export function stateOf(geometry: Geometry, offset: Offset): State {
  const [x, , z] = geometry;
  const [major, , minor] = canonical(geometry);
  const aligned = Math.abs(x) >= Math.abs(z);
  const xSign = x < 0 ? -1 : 1;
  const zSign = z < 0 ? -1 : 1;
  const [ox, oz] = aligned
    ? [offset[0] * xSign, offset[1] * zSign]
    : [offset[1] * zSign, offset[0] * xSign];
  const dx = major - ox;
  const dz = minor - oz;
  const distance = Math.hypot(dx, dz);
  const forwardX = dx / distance;
  const forwardZ = dz / distance;
  const side = Math.sign(forwardZ);
  const forwardZEdge = side === 0 ? Infinity : (side * 0.5 - oz) / forwardZ;
  const backupZEdge = side === 0 ? Infinity : (side * 0.5 + oz) / forwardZ;
  return [
    distance,
    Math.min((0.5 - ox) / forwardX, forwardZEdge),
    Math.min((0.5 + ox) / forwardX, backupZEdge),
    -ox * forwardZ + oz * forwardX,
    Math.atan2(dz, dx),
  ];
}

export function jumpWorld([x, rise, z]: Geometry) {
  return createOfflinePlayer(
    new Set([`0,${TAKEOFF_TOP - 1},0`, `${x},${TAKEOFF_TOP - 1 + rise},${z}`]),
  );
}

export function planFor(geometry: Geometry, [ox, oz]: Offset, action: number) {
  const routine = ROUTINES[action];
  if (routine === undefined) throw new Error("Unknown jump routine");
  const [x, rise, z] = geometry;
  const yaw = Math.atan2(ox - x, z - oz) * (180 / Math.PI);
  return {
    start: [0.5 + ox, TAKEOFF_TOP, 0.5 + oz] as const,
    target: [x + 0.5, TAKEOFF_TOP + rise, z + 0.5] as const,
    yaw: (yaw + 360) % 360,
    steps: [
      { move: "back", ticks: routine.backupTicks },
      { move: "run", ticks: routine.runupTicks },
      { move: "run_jump", ticks: 1 },
      { move: "run", ticks: routine.airRunTicks },
      { move: "idle", ticks: 12 },
    ] as const,
  };
}

export function runJump(
  player: ReturnType<typeof jumpWorld>,
  geometry: Geometry,
  offset: Offset,
  action: number,
): boolean {
  const { start, target, yaw, steps } = planFor(geometry, offset, action);
  player.reset(start, yaw);
  for (const { move, ticks } of steps) {
    if (ticks === 0) continue;
    for (const frame of player.step(actions[move], undefined, ticks)) {
      const [x, y, z] = frame.position;
      if (
        frame.on_ground &&
        Math.abs(y - target[1]) < 0.1 &&
        Math.abs(x - target[0]) <= 0.5 &&
        Math.abs(z - target[2]) <= 0.5
      ) {
        return true;
      }
      if (y < TAKEOFF_TOP - 0.85) return false;
    }
  }
  return false;
}

export function train(): Policy {
  const training = trainingLayouts();
  const rows: Row[] = [];
  for (const geometry of training) {
    const player = jumpWorld(geometry);
    for (const x of GRID) {
      for (const z of GRID) {
        const offset: Offset = [x, z];
        // A routine ends the episode, so its realized reward is its Q target.
        const values = ROUTINES.map((_, action) =>
          Number(runJump(player, geometry, offset, action)),
        );
        rows.push({
          rise: geometry[1],
          state: stateOf(geometry, offset),
          values,
        });
      }
    }
  }
  return { version: 1, training, rows };
}

export function select(
  policy: Policy,
  geometry: Geometry,
  offset: Offset,
): number {
  const state = stateOf(geometry, offset);
  const neighbors = policy.rows
    .filter((row) => row.rise === geometry[1])
    .map((row) => {
      const distance = AXES.reduce<number>(
        (sum, axis) =>
          sum + (WEIGHTS[axis] * (row.state[axis] - state[axis])) ** 2,
        0,
      );
      return { values: row.values, distance };
    })
    .sort((a, b) => a.distance - b.distance)
    .slice(0, 80);
  if (neighbors.length === 0) throw new Error("No Q-values for this rise");

  const scores = ROUTINES.map(() => 0);
  for (const { values, distance } of neighbors) {
    const weight = Math.exp(-distance / BANDWIDTH ** 2);
    for (const [action, value] of values.entries()) {
      scores[action] = (scores[action] ?? 0) + weight * value;
    }
  }
  return scores.indexOf(Math.max(...scores));
}

export function readPolicy(value: unknown): Policy {
  if (
    !value ||
    typeof value !== "object" ||
    !("version" in value) ||
    value.version !== 1
  ) {
    throw new Error("Unsupported shared Q-table format");
  }
  const policy = value as Partial<Policy>;
  if (
    !Array.isArray(policy.training) ||
    !policy.training.length ||
    !policy.training.every(
      (geometry) =>
        Array.isArray(geometry) &&
        geometry.length === 3 &&
        geometry.every(Number.isInteger),
    ) ||
    !Array.isArray(policy.rows) ||
    !policy.rows.length ||
    !policy.rows.every(
      (row) =>
        row &&
        (row.rise === 0 || row.rise === 1) &&
        Array.isArray(row.state) &&
        row.state.length === WEIGHTS.length &&
        row.state.every(Number.isFinite) &&
        Array.isArray(row.values) &&
        row.values.length === ROUTINES.length &&
        row.values.every((reward: unknown) => reward === 0 || reward === 1),
    )
  ) {
    throw new Error("Invalid shared Q-table");
  }
  return policy as Policy;
}

export function assertHeldOut(
  policy: Policy,
  geometries: readonly Geometry[],
): void {
  const trained = new Set(policy.training.map(geometryKey));
  const overlap = geometries.find((geometry) =>
    trained.has(geometryKey(geometry)),
  );
  if (overlap)
    throw new Error(
      `Evaluation geometry appeared in training: ${overlap.join(",")}`,
    );
}
