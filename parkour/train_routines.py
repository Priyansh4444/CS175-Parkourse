"""Fit the shared grounded-routine table for the first jumps of Maps 1, 2, and 3.

Every routine is played open-loop in the offline simulator from a grid of
deliberately shifted grounded starts. Each measured return becomes that
routine's Q value for the start, so no online planner runs at evaluation.
"""

import argparse
import json
import subprocess
from pathlib import Path

from .courses import COURSES
from .routines import (
    TRAIN_SPACING,
    Routine,
    RoutineTable,
    Row,
    collect,
    save,
    training_offsets,
)
from .train import ROOT


class Options(argparse.Namespace):
    spacing: float
    out: Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spacing", type=float, default=TRAIN_SPACING, help="training grid spacing"
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "checkpoints" / "routines.json"
    )
    options = parser.parse_args(namespace=Options())
    if not 0.01 <= options.spacing <= 0.2:
        parser.error("--spacing must be between 0.01 and 0.2 blocks")

    offsets = training_offsets(options.spacing)
    routines: tuple[Routine, ...] = ()
    rows: list[Row] = []
    try:
        for number in COURSES:
            table = collect(number, offsets)
            routines = table.routines
            rows.extend(table.rows)
            landable = sum(any(v > 0 for v in row.returns) for row in table.rows)
            print(
                json.dumps(
                    {
                        "map": number,
                        "starts": len(offsets),
                        "grounded_rows": len(table.rows),
                        "rows_with_a_landing": landable,
                    }
                ),
                flush=True,
            )
        save(RoutineTable(routines, tuple(rows)), options.out, options.spacing)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f"Training stopped: {error}") from error
    print(
        json.dumps(
            {"rows": len(rows), "routines": len(routines), "saved": str(options.out)}
        )
    )


if __name__ == "__main__":
    main()
