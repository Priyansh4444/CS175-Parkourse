import { readFileSync, writeFileSync } from "node:fs";
import { rng } from "./parkour.ts";
import {
  assertHeldOut,
  bestFixedRoutine,
  type Geometry,
  HOLDOUT,
  type Offset,
  readPolicy,
  routineCount,
  runJump,
  select,
  setJumpWorld,
  train,
} from "./shared-q.ts";

function evaluate(file: string) {
  const policy = readPolicy(JSON.parse(readFileSync(file, "utf8")));
  assertHeldOut(policy, HOLDOUT);
  const fixed = bestFixedRoutine(policy);
  const starts = rng(618177);
  const baseline = rng(227693);
  const results = HOLDOUT.map(([x, rise, z]) => {
    const trials = [];
    const orientations: Geometry[] = [
      [x, rise, z],
      [-z, rise, x],
      [-x, rise, -z],
      [z, rise, -x],
    ];
    for (const geometry of orientations) {
      setJumpWorld(geometry);
      for (let i = 0; i < 20; i++) {
        const offset: Offset = [
          0.54 * (starts() - 0.5),
          0.54 * (starts() - 0.5),
        ];
        const chosen = select(policy, geometry, offset);
        const random = Math.floor(baseline() * routineCount);
        trials.push({
          geometry,
          offset,
          chosen,
          random,
          landed: runJump(geometry, offset, chosen),
          randomLanded: runJump(geometry, offset, random),
          fixedLanded: runJump(geometry, offset, fixed),
        });
      }
    }
    return {
      geometry: [x, rise, z],
      landed: trials.filter((trial) => trial.landed).length,
      randomLanded: trials.filter((trial) => trial.randomLanded).length,
      fixedLanded: trials.filter((trial) => trial.fixedLanded).length,
      attempts: trials.length,
      trials,
    };
  });
  return {
    training: policy.training,
    landed: results.reduce((sum, row) => sum + row.landed, 0),
    randomLanded: results.reduce((sum, row) => sum + row.randomLanded, 0),
    fixedLanded: results.reduce((sum, row) => sum + row.fixedLanded, 0),
    fixedRoutine: fixed,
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
      trainingAttempts: policy.rows.length * routineCount,
    }),
  );
} else if (command === "evaluate" && file) {
  console.log(JSON.stringify(evaluate(file), null, 2));
} else {
  console.error(
    "Usage: node sim/shared-jumps.ts <train|evaluate> <checkpoint.json>",
  );
  process.exitCode = 2;
}
