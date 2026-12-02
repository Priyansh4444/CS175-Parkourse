"""Run a saved first-jump Q-table with exploration and learning off.

By default this uses the offline simulator. Pass --live to run it on the
Minecraft server you started for that map.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

from .courses import COURSES
from .q_learning import QTable
from .train import ROOT, load, open_bot, train_episode


class Options(argparse.Namespace):
    checkpoint: Path
    map: str | None
    attempts: int
    live: bool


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
    options = parser.parse_args(namespace=Options())
    if options.attempts < 1:
        parser.error("--attempts must be positive")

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
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Evaluation stopped: {error}") from error


def evaluate_map(map_number: str, table: QTable, options: Options) -> None:
    course = COURSES[map_number]
    results: Counter[str] = Counter()
    with open_bot(map_number, options.live) as (stdin, stdout):
        for attempt in range(1, options.attempts + 1):
            # The seed only breaks ties between equally valued actions.
            result, trace = train_episode(
                stdin, stdout, course, table, 0, Random(attempt), learn=False
            )
            results[result.value] += 1
            print(
                json.dumps(
                    {
                        "map": map_number,
                        "attempt": attempt,
                        "outcome": result.value,
                        "steps": len(trace),
                    }
                ),
                flush=True,
            )
    print(json.dumps({"map": course.folder, "results": dict(results)}))


if __name__ == "__main__":
    main()
