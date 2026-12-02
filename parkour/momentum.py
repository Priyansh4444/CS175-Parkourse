"""Train each jump from mixed starts, so chained jumps keep their momentum.

Jumps train in order in the offline simulator. After jump N-1 is learned, the
bot replays it and records where it lands and how fast it is moving. Episodes
for jump N alternate between that moving arrival and a standing start in the
middle of the previous platform, and the greedy check must land from both.
The table then handles a chained landing and the reset after a failure.

Jump 1 always starts from the course reset and reuses the standalone table.
If the previous jump has no table or does not land, jump N trains from the
standing start only. Train the standalone tables first with
`python -m parkour.train --map N --jump all`.
"""

import argparse
import json
from dataclasses import replace
from random import Random
from typing import IO

from .chain import jump_path, load_tables, run_jump
from .courses import COURSES, Course, course_for_jump, jump_count
from .q_learning import QTable
from .rewards import Frame, Outcome
from .train import LeadIn, open_bot, reset_course, save, train_map


class Options(argparse.Namespace):
    map: str
    episodes: int
    seed: int


def arrival(map_number: str, course: Course, table: QTable) -> Frame | None:
    """Run one learned jump greedily from its start and return the landing frame."""
    with open_bot(map_number, False) as (stdin, stdout):
        frame = reset_course(stdin, stdout, course)
        result, frame, _ = run_jump(stdin, stdout, course, table, frame, Random(0))
    return frame if result is Outcome.LANDED else None


def alternate(courses: list[Course]) -> LeadIn:
    """Reset onto each course in turn, one per episode."""
    turn = 0

    def lead_in(stdin: IO[str], stdout: IO[str]) -> Frame:
        nonlocal turn
        course = courses[turn % len(courses)]
        turn += 1
        return reset_course(stdin, stdout, course)

    return lead_in


def train_mixed(map_number: str, episodes: int, seed: int) -> dict[int, int | None]:
    standalone = load_tables(map_number)
    total = jump_count(map_number)
    results: dict[int, int | None] = {1: 0 if 1 in standalone else None}
    previous: QTable | None = standalone.get(1)
    previous_course = course_for_jump(map_number, 1)
    for jump in range(2, total + 1):
        course = course_for_jump(map_number, jump)
        lead_in: LeadIn | None = None
        landed = arrival(map_number, previous_course, previous) if previous else None
        if landed is not None:
            moving = replace(
                course, start=landed["position"], velocity=landed["velocity"]
            )
            lead_in = alternate([moving, course])
            course = moving

        table: QTable = {}
        print(json.dumps({"map": map_number, "jump": jump}), flush=True)
        used = train_map(map_number, episodes, seed, False, table, course, lead_in)
        results[jump] = used
        if used is not None:
            path = jump_path(map_number, jump, "mixed")
            save(table, path, map_number, used, seed, jump)
        print(json.dumps({"map": map_number, "jump": jump, "episodes": used}))
        previous = table if used is not None else None
        previous_course = course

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
        train_mixed(options.map, options.episodes, options.seed)
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Training stopped: {error}") from error


if __name__ == "__main__":
    main()
