"""Evaluate the grounded-routine policy with no planner and no midair queries.

Each attempt resets once, reads the grounded start, picks one routine from the
saved table, and sends that routine's steps without asking the policy again.
Results are labeled "learned_routine" and never fall back to the planner.
"""

import argparse
import json
import subprocess
from collections.abc import Callable
from pathlib import Path

from .courses import COURSES
from .routines import (
    MAX_OFFSET,
    RoutineTable,
    choose,
    grid_offsets,
    load,
    random_offsets,
    run_grounded,
    shifted,
)
from .train import ROOT, open_bot

CONTROLLER = "learned_routine"
SUITES: dict[str, Callable[[str, int], list[tuple[float, float]]]] = {
    "original": lambda _map, _count: [(0.0, 0.0)],
    "grid": lambda _map, _count: grid_offsets(),
    "random": random_offsets,
}


class Options(argparse.Namespace):
    checkpoint: Path
    map: str | None
    suite: list[str] | None
    count: int
    live: bool


def evaluate_suite(
    map_number: str,
    suite: str,
    offsets: list[tuple[float, float]],
    table: RoutineTable,
    live: bool,
) -> dict[str, object]:
    course = COURSES[map_number]
    landed = 0
    with open_bot(map_number, live) as (stdin, stdout):
        for attempt, offset in enumerate(offsets, 1):
            start = shifted(course, offset)
            result, steps, index = run_grounded(
                stdin,
                stdout,
                start,
                table.routines,
                lambda frame, start=start: choose(
                    table, frame, start.target, start.yaw
                ),
            )
            landed += result.value == "landed"
            print(
                json.dumps(
                    {
                        "map": map_number,
                        "suite": suite,
                        "attempt": attempt,
                        "offset": [round(offset[0], 4), round(offset[1], 4)],
                        "routine": index,
                        "outcome": result.value,
                        "steps": steps,
                        "controller": CONTROLLER,
                    }
                ),
                flush=True,
            )
    return {
        "map": map_number,
        "suite": suite,
        "controller": CONTROLLER,
        "live": live,
        "landed": landed,
        "attempts": len(offsets),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint",
        nargs="?",
        type=Path,
        default=ROOT / "checkpoints" / "routines.json",
    )
    parser.add_argument("--map", choices=tuple(COURSES))
    parser.add_argument(
        "--suite",
        action="append",
        choices=tuple(SUITES),
        help="start set to run (repeatable; default all three)",
    )
    parser.add_argument(
        "--count", type=int, default=25, help="random fresh starts per map"
    )
    parser.add_argument(
        "--live", action="store_true", help="run on the running Minecraft server"
    )
    options = parser.parse_args(namespace=Options())
    if options.count < 1:
        parser.error("--count must be positive")
    if options.live and options.map is None:
        parser.error("--live requires --map for the running server")

    maps = (options.map,) if options.map else tuple(COURSES)
    suites = options.suite or list(SUITES)
    try:
        table = load(options.checkpoint)
        summaries: list[dict[str, object]] = []
        for number in maps:
            for suite in suites:
                offsets = SUITES[suite](number, options.count)
                assert all(
                    abs(x) <= MAX_OFFSET and abs(z) <= MAX_OFFSET for x, z in offsets
                )
                summaries.append(
                    evaluate_suite(number, suite, offsets, table, options.live)
                )
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Evaluation stopped: {error}") from error
    for summary in summaries:
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
