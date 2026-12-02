"""Run a saved first-jump Q-table with exploration and learning off.

By default this uses the offline simulator. Pass --live to run it on the
Minecraft server you started for that map.
"""

import argparse
import json
import subprocess
from collections import Counter
from dataclasses import replace
from math import isfinite
from pathlib import Path
from random import Random

from .assist import plan_jump, run_plan
from .courses import COURSES
from .q_learning import QTable
from .rewards import Outcome
from .train import ROOT, load, open_bot, train_episode


class Options(argparse.Namespace):
    checkpoint: Path
    map: str | None
    attempts: int
    live: bool
    assist: bool
    offset_x: float
    offset_z: float


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint", nargs="?", type=Path, default=ROOT / "checkpoints" / "shared.json"
    )
    parser.add_argument(
        "--map", choices=tuple(COURSES), help="evaluate one map from the checkpoint"
    )
    parser.add_argument("--attempts", type=int, default=40)
    parser.add_argument(
        "--live", action="store_true", help="run on the running Minecraft server"
    )
    parser.add_argument(
        "--assist",
        action="store_true",
        help="plan a recovery if the frozen policy is predicted to miss",
    )
    parser.add_argument(
        "--offset-x", type=float, default=0, help="shift the launch pose on X"
    )
    parser.add_argument(
        "--offset-z", type=float, default=0, help="shift the launch pose on Z"
    )
    options = parser.parse_args(namespace=Options())
    if options.attempts < 1:
        parser.error("--attempts must be positive")

    if any(
        not isfinite(offset) or abs(offset) > 0.2
        for offset in (options.offset_x, options.offset_z)
    ):
        parser.error("offsets must be finite and within ±0.2 blocks")

    try:
        trained_on, table = load(options.checkpoint)
        if trained_on != "all" and options.map not in (None, trained_on):
            parser.error("the checkpoint was trained on a different map")
        maps = tuple(COURSES) if trained_on == "all" else (trained_on,)
        if options.map:
            maps = (options.map,)
        if options.live and len(maps) != 1:
            parser.error("--live requires --map for the running server")
        for number in maps:
            evaluate_map(number, table, options)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Evaluation stopped: {error}") from error


def evaluate_map(map_number: str, table: QTable, options: Options) -> None:
    course = COURSES[map_number]
    x, y, z = course.start
    course = replace(course, start=(x + options.offset_x, y, z + options.offset_z))
    choices: list[bool] = []
    plan = []
    if options.assist:
        with open_bot(map_number, False) as (stdin, stdout):
            for attempt in range(1, options.attempts + 1):
                predicted, _ = train_episode(
                    stdin, stdout, course, table, 0, Random(attempt), learn=False
                )
                choices.append(predicted is not Outcome.LANDED)
        if any(choices):
            plan = plan_jump(map_number, course)

    results: Counter[str] = Counter()
    assisted = 0
    with open_bot(map_number, options.live) as (stdin, stdout):
        for attempt in range(1, options.attempts + 1):
            use_plan = bool(choices and choices[attempt - 1])
            if use_plan:
                result, steps = run_plan(stdin, stdout, course, plan)
                assisted += 1
            else:
                result, trace = train_episode(
                    stdin, stdout, course, table, 0, Random(attempt), learn=False
                )
                steps = len(trace)
            results[result.value] += 1
            print(
                json.dumps(
                    {
                        "map": map_number,
                        "attempt": attempt,
                        "outcome": result.value,
                        "steps": steps,
                        "controller": "planned" if use_plan else "learned",
                    }
                ),
                flush=True,
            )
    print(
        json.dumps(
            {"map": course.folder, "results": dict(results), "assisted": assisted}
        )
    )


if __name__ == "__main__":
    main()
