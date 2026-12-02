"""Export fixed launches or score preselected routines on the same launches."""

import argparse
import json
from collections import Counter
from dataclasses import astuple, replace
from pathlib import Path
from random import Random

from parkour.assist import run_plan
from parkour.courses import COURSES, Course
from parkour.q_learning import Action
from parkour.train import open_bot
from scripts.smoke import array_items


def heldout_courses(map_number: str) -> list[Course]:
    """Keep random launch offsets independent of the training sampler."""
    nominal = COURSES[map_number]
    x, y, z = nominal.start
    grid = (-0.2, -0.1, 0.0, 0.1, 0.2)
    rng = Random(90731 + int(map_number))
    offsets = [(dx, dz) for dx in grid for dz in grid]
    offsets.extend((rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)) for _ in range(75))
    return [replace(nominal, start=(x + dx, y, z + dz)) for dx, dz in offsets]


def read_routines(path: Path, count: int) -> list[list[tuple[Action, int]]]:
    raw = array_items(json.loads(path.read_text(encoding="utf8")))
    if len(raw) != count:
        raise ValueError(f"Expected exactly {count} routines")
    plans: list[list[tuple[Action, int]]] = []
    for raw_routine in raw:
        routine = array_items(raw_routine)
        if not routine:
            raise ValueError("Each routine must contain at least one phase")
        phases: list[tuple[Action, int]] = []
        for phase in routine:
            move, ticks = array_items(phase)
            if not isinstance(move, str) or type(ticks) is not int or ticks <= 0:
                raise ValueError("Phase duration must be a positive tick count")
            phases.append((Action(move), ticks))
        plans.append(phases)
    return plans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", choices=COURSES)
    parser.add_argument(
        "--routines", type=Path, help="JSON list of preselected routines"
    )
    parser.add_argument("--live", action="store_true")
    options = parser.parse_args()
    courses = heldout_courses(options.map)
    if options.routines is None:
        if options.live:
            parser.error("--live requires --routines")
        print(
            json.dumps(
                [
                    {"start": c.start, "yaw": c.yaw, "target": astuple(c.target)}
                    for c in courses
                ]
            )
        )
        return

    plans = read_routines(options.routines, len(courses))
    grid: Counter[str] = Counter()
    fresh: Counter[str] = Counter()
    with open_bot(options.map, options.live) as (stdin, stdout):
        for index, (course, plan) in enumerate(zip(courses, plans, strict=True)):
            result, _ = run_plan(stdin, stdout, course, plan)
            counts = grid if index < 25 else fresh
            counts[result.value] += 1
    print(json.dumps({"map": options.map, "grid": dict(grid), "fresh": dict(fresh)}))


if __name__ == "__main__":
    main()
