"""Trajectory table: model-based tabular learning, one decision per jump.

Learning: src/trajectory.ts plays every routine off a lone block with no target
(the only world it ever learns in) and stores where the bot is, tick by tick.
Cells are (heading angle 0-45 degrees, distance to the takeoff edge). Turning
or mirroring a jump changes no outcome, so 0-45 degrees covers every heading.

Decision: take the routine whose stored path comes down through the target's
top with the widest margin. Nothing is learned from the layouts it is tested on,
which is how it handles gaps, heights, and sideways offsets it never saw.

    python -m parkour.trajectory build
"""

import argparse
import subprocess
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import IO

from .layouts import Layout, Vec
from .routines import Chooser, box
from .train import ROOT, request

TABLE = ROOT / "checkpoints" / "trajectory"


@contextmanager
def decider(table: Path = TABLE) -> Generator[tuple[IO[str], IO[str]]]:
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


def chooser(pipes: tuple[IO[str], IO[str]], layout: Layout) -> Chooser:
    def choose(position: Vec) -> int | None:
        query: dict[str, object] = {
            "pose": list(position),
            "start": box(layout.start),
            "target": box(layout.target),
        }
        result = request(*pipes, query)
        if result is not None and not isinstance(result, int):
            raise ValueError(f"Bad decision {result!r}")
        return result

    return choose


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build",))
    parser.parse_args()
    subprocess.run(
        ["node", "src/trajectory.ts", "build", str(TABLE)], cwd=ROOT, check=True
    )


if __name__ == "__main__":
    main()
