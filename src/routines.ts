// Plays whole jump routines in the offline simulator, one JSON line per request.
// Python owns the layouts, routines, and Q-table; this file only runs physics.
//
// {"op":"world","solid":[[x,y,z],...]}        replace the solid blocks
// {"op":"play","start":[x,y,z],"yaw":deg,"target":[minX,maxX,minZ,maxZ,topY],
//  "floor":y,"steps":[["back",4],["run",8],["run_jump",1],["run",16],["idle",60]]}
//   -> {"result":{"ending":"landed"|"fell"|"timeout","ticks":n}}
// {"op":"reachable", same fields without "steps"}
//   -> {"result":true} if any of the 825 routines lands: the ceiling for any policy
import { createInterface } from "node:readline";
import { actions } from "./controls.ts";
import { createOfflinePlayer } from "./offline-player.ts";
import { ROUTINES, steps } from "./trajectory.ts";

type Vec = [number, number, number];
type Move = keyof typeof actions;
type Play = {
  start: Vec;
  yaw: number;
  target: [number, number, number, number, number];
  floor: number;
  steps: [Move, number][];
};

let player: ReturnType<typeof createOfflinePlayer> | undefined;

function play({ start, yaw, target, floor, steps }: Play) {
  if (player === undefined) throw new Error("Send a world before playing");
  const [minX, maxX, minZ, maxZ, topY] = target;
  player.reset(start, yaw);
  let ticks = 0;
  for (const [move, count] of steps) {
    if (!Object.hasOwn(actions, move)) throw new Error(`Unknown move ${move}`);
    for (let i = 0; i < count; i++) {
      const [frame] = player.step(actions[move], yaw, 1);
      if (frame === undefined) throw new Error("Missing physics frame");
      ticks++;
      const [x, y, z] = frame.position;
      const onTarget = minX <= x && x <= maxX && minZ <= z && z <= maxZ;
      if (frame.on_ground && onTarget && Math.abs(y - topY) <= 0.1) {
        return { ending: "landed", ticks };
      }
      if (y < floor) return { ending: "fell", ticks };
    }
  }
  return { ending: "timeout", ticks };
}

for await (const line of createInterface({ input: process.stdin })) {
  try {
    const message = JSON.parse(line);
    if (message.op === "world") {
      const solid = new Set<string>(
        (message.solid as Vec[]).map(([x, y, z]) => `${x},${y},${z}`),
      );
      player = createOfflinePlayer(solid);
      process.stdout.write(`${JSON.stringify({ result: true })}\n`);
    } else if (message.op === "play") {
      process.stdout.write(`${JSON.stringify({ result: play(message) })}\n`);
    } else if (message.op === "reachable") {
      const result = ROUTINES.some(
        (r) => play({ ...message, steps: steps(r) }).ending === "landed",
      );
      process.stdout.write(`${JSON.stringify({ result })}\n`);
    } else {
      throw new Error("Expected op world or play");
    }
  } catch (error) {
    const text = error instanceof Error ? error.message : String(error);
    process.stdout.write(`${JSON.stringify({ error: text })}\n`);
  }
}
