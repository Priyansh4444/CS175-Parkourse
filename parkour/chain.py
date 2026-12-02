"""Run a whole course by chaining the learned jumps tables.

After each landing, the bot retain its position and speed, while switching to the next
jump's table without resetting, carrying momentum.
Failing a jump or having no table will reset the bot onto the next take off platform
and will continue so one run reports every jump.

Must train the tables first with `python -m parkour.train --map N --jump all`.
"""

import argparse
import json
from pathlib import Path
from random import Random
from typing import IO

from scripts.smoke import array_items, decode_frame

from .courses import COURSES, Course, course_for_jump, jump_count
from .q_learning import QTable, choose_action, encode
from .rewards import MAX_STEPS, Frame, Outcome, outcome
from .train import ROOT, load, open_bot, request


class Options(argparse.Namespace):
    map: str
    seed: int
    live: bool


def jump_path(map_number: str, jump: int) -> Path:
    return ROOT / "checkpoints" / f"map-{map_number}-jump-{jump}.json"


def load_tables(map_number: str) -> dict[int, QTable]:
    """Load every saved jump table for a map. Missing jumps are left out."""
    tables: dict[int, QTable] = {}
    for jump in range(1, jump_count(map_number) + 1):
        path = jump_path(map_number, jump)
        if path.exists():
            tables[jump] = load(path, jump)[1]
    return tables


def reset(stdin: IO[str], stdout: IO[str], course: Course) -> Frame:
    return decode_frame(
        request(
            stdin, stdout, {"op": "reset", "start": course.start, "yaw": course.yaw}
        )
    )


def run_jump(
    stdin: IO[str],
    stdout: IO[str],
    course: Course,
    table: QTable,
    frame: Frame,
    rng: Random,
) -> tuple[Outcome, Frame, int]:
    """Act greedily from the given frame until this jump lands, falls, or time out."""
    for steps in range(1, MAX_STEPS + 1):
        action = choose_action(table, encode(frame, course.target), epsilon=0, rng=rng)
        ticks = array_items(
            request(stdin, stdout, {"op": "step", "action": action, "yaw": course.yaw})
        )
        if len(ticks) != 2:
            raise RuntimeError(f"Expected two physics frames, got {len(ticks)}")
        first, second = map(decode_frame, ticks)
        frame = (
            second
            if outcome(first, course.target, steps - 1) is Outcome.RUNNING
            else first
        )
        result = outcome(frame, course.target, steps)
        if result is not Outcome.RUNNING:
            return result, frame, steps
    raise RuntimeError("The reward rules did not terminate the jump")


def run_course(
    stdin: IO[str],
    stdout: IO[str],
    map_number: str,
    tables: dict[int, QTable],
    seed: int,
) -> dict[str, object]:
    """Run every jump once and summarize landings, resets, and the longest chain"""
    rng = Random(seed)
    total = jump_count(map_number)
    landed: list[int] = []
    failed: list[int] = []
    resets, chain, longest = 1, 0, 0
    frame = reset(stdin, stdout, course_for_jump(map_number, 1))
    for jump in range(1, total + 1):
        course = course_for_jump(map_number, jump)
        if jump in tables:
            result, frame, steps = run_jump(
                stdin, stdout, course, tables[jump], frame, rng
            )
        else:
            result, steps = None, 0
        line: dict[str, object] = {
            "map": map_number,
            "jump": jump,
            "outcome": result.value if result else "no table",
            "steps": steps,
        }
        print(json.dumps(line), flush=True)
        if result is Outcome.LANDED:
            landed.append(jump)
            chain += 1
            longest = max(longest, chain)
            continue
        failed.append(jump)
        chain = 0
        if jump < total:
            frame = reset(stdin, stdout, course_for_jump(map_number, jump + 1))
            resets += 1
    return {
        "map": COURSES[map_number].folder,
        "landed": f"{len(landed)}/{total}",
        "failed": failed,
        "longest_chain": longest,
        "resets": resets,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", choices=tuple(COURSES), required=True)
    parser.add_argument(
        "--seed", type=int, default=17, help="breaks ties between equal actions"
    )
    parser.add_argument(
        "--live", action="store_true", help="run on the running Minecraft server"
    )
    options = parser.parse_args(namespace=Options())
    try:
        tables = load_tables(options.map)
        if not tables:
            parser.error(
                f"no jump tables for map {options.map}; "
                f"run parkour.train --map {options.map} --jump all first"
            )
        with open_bot(options.map, options.live) as (stdin, stdout):
            summary = run_course(stdin, stdout, options.map, tables, options.seed)
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Course run stopped: {error}") from error
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
