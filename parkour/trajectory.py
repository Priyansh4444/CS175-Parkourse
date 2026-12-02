"""Model-based tabular learner: a learned trajectory table plus a one-step lookup.

``src/trajectory.ts`` fills a table of where each tick-timed routine carries the
bot, from the bot's own jumps off a lone block with no target. A decision reads
that table: take the routine whose stored path comes down through the target's
top with the widest margin. Nothing is learned from the jumps it is tested on,
which is what lets it answer new gaps, heights, and sideways offsets.

    python -m parkour.trajectory build
    python -m parkour.trajectory evaluate [--live --map N]
    python -m parkour.trajectory bench
"""

import argparse
import json
import subprocess
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from random import Random
from typing import IO

from .grounded import ROUTINES, Chooser, evaluate_live, shifted, simulator
from .layouts import Layout, Vec, course_layout
from .rewards import Platform
from .train import ROOT, request

TABLE = ROOT / "checkpoints" / "trajectory"


def box(p: Platform) -> list[float]:
    return [p.min_x, p.max_x, p.min_z, p.max_z, p.top_y]


@contextmanager
def decider(table: Path) -> Generator[tuple[IO[str], IO[str]]]:
    """The decision server in src/trajectory.ts, reading one table."""
    with subprocess.Popen(
        ["node", "src/trajectory.ts", "serve", str(table)],
        cwd=ROOT,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as process:
        if process.stdin is None or process.stdout is None:
            raise RuntimeError("Could not open the decision server pipes")
        try:
            yield process.stdin, process.stdout
        finally:
            with suppress(BrokenPipeError):
                process.stdin.close()
            process.wait(timeout=5)


def chooser(stdin: IO[str], stdout: IO[str], layout: Layout) -> Chooser:
    def choose(position: Vec) -> int | None:
        query: dict[str, object] = {
            "pose": list(position),
            "start": box(layout.start),
            "target": box(layout.target),
        }
        result = request(stdin, stdout, query)
        if result is not None and not isinstance(result, int):
            raise ValueError(f"Bad decision {result!r}")
        return result

    return choose


def evaluate_maps(table: Path, starts: int) -> None:
    """Same starts as ``parkour.grounded evaluate``: nominal, then shifted by up to 0.2."""
    rng = Random(90731)
    with decider(table) as (qin, qout), simulator() as sim:
        for number in ("1", "2", "3"):
            layout = course_layout(number)
            poses = [shifted(layout, rng, 0.2) for _ in range(starts)]
            poses[0] = layout.pose
            choose = chooser(qin, qout, layout)
            results: Counter[str] = Counter()
            for pose in poses:
                index = choose(pose)
                if index is None:
                    results["abstained"] += 1
                    continue
                results[sim.play(layout, pose, ROUTINES[index])[0]] += 1
            print(json.dumps({"layout": layout.name, **results}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="fill the trajectory table (about 6 minutes)")
    evaluator = commands.add_parser("evaluate", help="the three maps' first jumps")
    evaluator.add_argument("--starts", type=int, default=100)
    evaluator.add_argument("--map", choices=("1", "2", "3"))
    evaluator.add_argument("--live", action="store_true")
    bench = commands.add_parser("bench", help="every encyclopedia jump, with ceilings")
    bench.add_argument("--starts", type=int, default=30)
    for command in (evaluator, bench):
        command.add_argument("--table", type=Path, default=TABLE)
    options = parser.parse_args()

    if options.command == "build":
        subprocess.run(
            ["node", "src/trajectory.ts", "build", str(TABLE)], cwd=ROOT, check=True
        )
    elif options.command == "bench":
        subprocess.run(
            [
                "node",
                "src/trajectory.ts",
                "bench",
                str(options.table),
                str(options.starts),
            ],
            cwd=ROOT,
            check=True,
        )
    elif options.live:
        with decider(options.table) as (qin, qout):
            evaluate_live(lambda layout: chooser(qin, qout, layout), options)
    else:
        evaluate_maps(options.table, options.starts)


if __name__ == "__main__":
    main()
