"""Train per-jump Q-tables from standing and varied moving starts.

Train standalone tables first with `python -m parkour.train --map N --jump all`.
Jump 1 reuses its standalone table. For each later jump, replay the previous
policy and practice from recorded arrivals and nearby horizontal speeds.
"""

import argparse
import json
from dataclasses import replace
from random import Random
from typing import IO

from .chain import load_tables
from .courses import COURSES, Course, course_for_jump, jump_count
from .q_learning import QTable, State, encode
from .rewards import Frame, Outcome, Platform
from .train import (
    clear_mixed_tables,
    jump_path,
    open_bot,
    reset_course,
    run_jump,
    save,
    train_map,
)

# Speed differences on the live server can put a landing into the next Q-table bin.
SPEED_FACTORS = (1.0, 0.9, 1.1)
MAX_ARRIVALS = 2


class Options(argparse.Namespace):
    map: str
    episodes: int
    seed: int


def collect_arrivals(
    stdin: IO[str],
    stdout: IO[str],
    starts: tuple[Course, ...],
    table: QTable,
    target: Platform,
    seed: int,
) -> list[Frame]:
    """Keep distinct arrivals from the previous jump's standing and moving starts."""
    arrivals: list[Frame] = []
    states: set[State] = set()
    for start in starts:
        frame = reset_course(stdin, stdout, start)
        result, frame, _ = run_jump(stdin, stdout, start, table, frame, Random(seed))
        if result is not Outcome.LANDED:
            continue
        state = encode(frame, target)
        if state in states:
            continue
        arrivals.append(frame)
        states.add(state)
        if len(arrivals) == MAX_ARRIVALS:
            break
    return arrivals


def moving_starts(course: Course, arrivals: list[Frame]) -> tuple[Course, ...]:
    """Vary horizontal speed while preserving the landing position and vertical speed."""
    starts: list[Course] = []
    for frame in arrivals:
        vx, vy, vz = frame["velocity"]
        for factor in SPEED_FACTORS:
            start = replace(
                course, start=frame["position"], velocity=(vx * factor, vy, vz * factor)
            )
            if start not in starts:
                starts.append(start)
    return tuple(starts)


def train_mixed(map_number: str, episodes: int, seed: int) -> dict[int, int | None]:
    standalone = load_tables(map_number)
    clear_mixed_tables(map_number)
    total = jump_count(map_number)
    results: dict[int, int | None] = {1: 0 if 1 in standalone else None}
    previous_table = standalone.get(1)
    previous_starts = (course_for_jump(map_number, 1),)
    with open_bot(map_number, False) as (stdin, stdout):
        for jump in range(2, total + 1):
            course = course_for_jump(map_number, jump)
            arrivals = (
                collect_arrivals(
                    stdin, stdout, previous_starts, previous_table, course.target, seed
                )
                if previous_table is not None
                else []
            )
            moving = moving_starts(course, arrivals)
            table = standalone.get(jump, {}).copy()
            print(
                json.dumps(
                    {"map": map_number, "jump": jump, "moving_starts": len(moving)}
                ),
                flush=True,
            )
            used = (
                train_map(map_number, episodes, seed, False, table, course, moving)
                if moving or jump not in standalone
                else 0
            )
            results[jump] = used
            if used is not None:
                save(
                    table,
                    jump_path(map_number, jump, "mixed"),
                    map_number,
                    used,
                    seed,
                    jump,
                )
            print(json.dumps({"map": map_number, "jump": jump, "episodes": used}))
            previous_table = table if used is not None else None
            previous_starts = (course, *moving)

    learned = [j for j, used in results.items() if used is not None]
    print(
        json.dumps(
            {
                "map": map_number,
                "learned": f"{len(learned)}/{total}",
                "failed": [j for j, used in results.items() if used is None],
                "episodes": sum(used or 0 for used in results.values()),
            }
        )
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", choices=tuple(COURSES), required=True)
    parser.add_argument(
        "--episodes", type=int, default=10000, help="maximum episodes per jump"
    )
    parser.add_argument("--seed", type=int, default=17)
    options = parser.parse_args(namespace=Options())
    if options.episodes < 1:
        parser.error("--episodes must be positive")
    try:
        results = train_mixed(options.map, options.episodes, options.seed)
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Training stopped: {error}") from error
    if None in results.values():
        raise SystemExit("Some jumps failed a greedy check. See the summary above.")


if __name__ == "__main__":
    main()
