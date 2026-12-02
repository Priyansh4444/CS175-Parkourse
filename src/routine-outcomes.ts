// Plays every first-jump routine open-loop from each requested start in the
// offline simulator. Python fits the grounded routine policy from these rows.
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import type { Frame } from "./controls.ts";
import { playRoutine, routines, type Target } from "./jump-plan.ts";
import { createCoursePlayer } from "./offline.ts";

type Case = { start: Frame["position"]; yaw: number; target: Target };

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const map = process.argv[2];
  if (!map) throw new Error("Expected a map number and JSON cases on stdin");
  const player = createCoursePlayer(map);
  const cases: Case[] = JSON.parse(readFileSync(0, "utf8"));
  console.log(
    JSON.stringify({
      routines,
      rows: cases.map(({ start, yaw, target }) => ({
        frame: player.reset(start, yaw),
        outcomes: routines.map((steps) =>
          playRoutine(player, start, yaw, target, steps),
        ),
      })),
    }),
  );
}
