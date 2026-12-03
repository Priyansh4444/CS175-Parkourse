"""Chain learned jumps, carrying the bot's position and speed between landings.

After a failed or missing jump, reset onto the next takeoff platform so the
run reports every jump. Train tables first with `parkour.train --map N --jump all`.
"""

import argparse
import json
from random import Random
from typing import IO

from .courses import COURSES, course_for_jump, jump_count
from .q_learning import QTable
from .rewards import Outcome
from .train import jump_path, load, open_bot, reset_course, run_jump

TABLE_SETS = ("standalone", "mixed")
"""Standalone tables train from rest. Mixed tables also train from moving starts."""


class Options(argparse.Namespace):
    map: str
    seed: int
    live: bool
    tables: str


def load_tables(map_number: str, tables: str = "standalone") -> dict[int, QTable]:
    """Load every saved jump table in a set. Missing jumps are left out.

    The mixed set reuses the standalone table for jump 1, which always
    starts from the course reset.
    """
    loaded: dict[int, QTable] = {}
    for jump in range(1, jump_count(map_number) + 1):
        path = jump_path(map_number, jump, tables)
        if not path.exists() and jump == 1:
            path = jump_path(map_number, jump)
        if path.exists():
            saved_map, table = load(path, jump)
            if saved_map != map_number:
                raise ValueError(f"{path} holds a table for map {saved_map}")
            loaded[jump] = table
    return loaded


def run_course(
    stdin: IO[str],
    stdout: IO[str],
    map_number: str,
    tables: dict[int, QTable],
    seed: int,
) -> dict[str, object]:
    """Run every jump once and summarize landings, resets, and the longest chain."""
    rng = Random(seed)
    total = jump_count(map_number)
    landed: list[int] = []
    failed: list[int] = []
    missing: list[int] = []
    resets, chain, longest = 1, 0, 0
    frame = reset_course(stdin, stdout, course_for_jump(map_number, 1))
    for jump in range(1, total + 1):
        course = course_for_jump(map_number, jump)
        if jump in tables:
            result, frame, steps = run_jump(
                stdin, stdout, course, tables[jump], frame, rng
            )
        else:
            result, steps = None, 0
            missing.append(jump)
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
        if result is not None:
            failed.append(jump)
        chain = 0
        if jump < total:
            frame = reset_course(stdin, stdout, course_for_jump(map_number, jump + 1))
            resets += 1
    return {
        "map": COURSES[map_number].folder,
        "landed": f"{len(landed)}/{total}",
        "failed": failed,
        "missing_tables": missing,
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
    parser.add_argument(
        "--tables",
        choices=TABLE_SETS,
        default="standalone",
        help="which set of jump tables to chain",
    )
    options = parser.parse_args(namespace=Options())
    try:
        tables = load_tables(options.map, options.tables)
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
