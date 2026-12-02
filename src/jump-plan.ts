import { pathToFileURL } from "node:url";
import { actions, type Frame } from "./controls.ts";
import { createCoursePlayer } from "./offline.ts";

type Position = Frame["position"];
type Move = "back" | "run" | "run_jump" | "idle";
type Step = readonly [Move, number];
type Target = readonly [number, number, number, number, number];

export function planJump(
  player: ReturnType<typeof createCoursePlayer>,
  start: Position,
  yaw: number,
  target: Target,
) {
  const [minX, maxX, minZ, maxZ, topY] = target;
  for (const back of [0, 2, 4, 6, 8]) {
    for (let run = 0; run <= 14; run++) {
      for (let air = 2; air <= 16; air += 2) {
        const steps: Step[] = [
          ["back", back],
          ["run", run],
          ["run_jump", 1],
          ["run", air],
          ["idle", 12],
        ];
        player.reset(start, yaw);
        let ended = false;
        for (const [move, ticks] of steps) {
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
              return steps.filter(([, count]) => count > 0);
            }
            if (y < topY - 1) {
              ended = true;
              break;
            }
          }
          if (ended) break;
        }
      }
    }
  }
  return undefined;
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
