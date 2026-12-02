import { pathToFileURL } from "node:url";
import { actions, type Frame } from "./controls.ts";
import { createCoursePlayer } from "./offline.ts";

type Position = Frame["position"];
type Move = "back" | "run" | "run_jump" | "idle";
type Step = readonly [Move, number];
export type Target = readonly [number, number, number, number, number];
export type Ending = "landed" | "fell" | "timeout";

/** Every back-up, run-up, jump, and airborne-run routine, in search order. */
export const routines: readonly (readonly Step[])[] = [0, 2, 4, 6, 8].flatMap(
  (back) =>
    Array.from({ length: 15 }, (_, run) =>
      [2, 4, 6, 8, 10, 12, 14, 16].map((air) =>
        (
          [
            ["back", back],
            ["run", run],
            ["run_jump", 1],
            ["run", air],
            ["idle", 12],
          ] as Step[]
        ).filter(([, count]) => count > 0),
      ),
    ).flat(),
);

/**
 * Play one routine open-loop from a reset, in the same batches of at most two
 * ticks that the Python executor sends. Returns the ending and batch count.
 */
export function playRoutine(
  player: ReturnType<typeof createCoursePlayer>,
  start: Position,
  yaw: number,
  target: Target,
  steps: readonly Step[],
): [Ending, number] {
  const [minX, maxX, minZ, maxZ, topY] = target;
  player.reset(start, yaw);
  let decisions = 0;
  for (const [move, total] of steps) {
    for (let left = total; left > 0; left -= 2) {
      const ticks = Math.min(left, 2);
      decisions++;
      for (const frame of player.step(actions[move], undefined, ticks)) {
        const [x, y, z] = frame.position;
        if (
          frame.on_ground &&
          minX <= x &&
          x <= maxX &&
          minZ <= z &&
          z <= maxZ &&
          Math.abs(y - topY) <= 0.1
        ) {
          return ["landed", decisions];
        }
        if (y < topY - 1) return ["fell", decisions];
      }
    }
  }
  return ["timeout", decisions];
}

export function planJump(
  player: ReturnType<typeof createCoursePlayer>,
  start: Position,
  yaw: number,
  target: Target,
) {
  return routines.find(
    (steps) => playRoutine(player, start, yaw, target, steps)[0] === "landed",
  );
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const [map, cases] = process.argv.slice(2);
  if (!map || !cases) throw new Error("Expected map and JSON cases");
  const player = createCoursePlayer(map);
  const inputs: { start: Position; yaw: number; target: Target }[] =
    JSON.parse(cases);
  console.log(
    JSON.stringify(
      inputs.map(
        ({ start, yaw, target }) =>
          planJump(player, start, yaw, target) ?? null,
      ),
    ),
  );
}
