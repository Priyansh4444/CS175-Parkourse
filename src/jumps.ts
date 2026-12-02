import { readFileSync, writeFileSync } from "node:fs";
import {
  assertHeldOut,
  type Geometry,
  HOLDOUT,
  jumpWorld,
  type Offset,
  readPolicy,
  runJump,
  select,
  train,
} from "./jump-policy.ts";

function evaluate(file: string) {
  const policy = readPolicy(JSON.parse(readFileSync(file, "utf8")));
  assertHeldOut(policy, HOLDOUT);
  let seed = 618177;
  const starts = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  const results = HOLDOUT.map(([x, rise, z]) => {
    const trials = [];
    const orientations: Geometry[] = [
      [x, rise, z],
      [-z, rise, x],
      [-x, rise, -z],
      [z, rise, -x],
    ];
    for (const geometry of orientations) {
      const player = jumpWorld(geometry);
      for (let i = 0; i < 20; i++) {
        const offset: Offset = [
          0.54 * (starts() - 0.5),
          0.54 * (starts() - 0.5),
        ];
        const chosen = select(policy, geometry, offset);
        trials.push({
          geometry,
          offset,
          chosen,
          landed: runJump(player, geometry, offset, chosen),
        });
      }
    }
    return {
      geometry: [x, rise, z],
      landed: trials.filter((trial) => trial.landed).length,
      attempts: trials.length,
      trials,
    };
  });
  return {
    training: policy.training,
    landed: results.reduce((sum, row) => sum + row.landed, 0),
    attempts: results.reduce((sum, row) => sum + row.attempts, 0),
    results,
  };
}

const [command, file] = process.argv.slice(2);
if (command === "train" && file) {
  const policy = train();
  writeFileSync(file, `${JSON.stringify(policy)}\n`);
  console.log(
    JSON.stringify({
      checkpoint: file,
      trainingLayouts: policy.training.length,
      stateRows: policy.rows.length,
    }),
  );
} else if (command === "evaluate" && file) {
  console.log(JSON.stringify(evaluate(file), null, 2));
} else {
  console.error("Usage: node src/jumps.ts <train|evaluate> <checkpoint.json>");
  process.exitCode = 2;
}
