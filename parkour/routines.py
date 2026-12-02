"""Choose one complete first-jump routine from a grounded start.

Each routine (back up, run, jump, run in the air, then idle) is a terminal
macro action. Its measured return in the simulator is its Q target, so the
table is a contextual bandit: one row per grounded training start, holding the
return of every routine from that start. Rows are keyed by geometry relative to
the target, so Maps 1, 2, and 3 share one table.
"""

import json
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import astuple, dataclass, replace
from math import floor, hypot
from pathlib import Path
from random import Random
from typing import IO

from scripts.smoke import decode_frame

from .assist import execute_plan
from .courses import COURSES, Course
from .q_learning import Action
from .rewards import FALL_REWARD, LAND_REWARD, STEP_PENALTY, Frame, Outcome, Platform
from .train import ROOT, request

Routine = tuple[tuple[Action, int], ...]
Key = tuple[float, float, float, float]
"""Yaw, target rise, target X width, and target Z width."""

FORMAT = "grounded-routines"
VERSION = 1
MAX_OFFSET = 0.2
"""Evaluation offsets stay within this many blocks of the course start."""
TRAIN_SPACING = 0.05
"""Training starts sit on odd multiples of half this spacing, out to ±0.225."""
NEIGHBORS = 4
"""Training rows averaged for each prediction (the corners of a grid cell)."""
HOLDOUT_SEED = 90731
"""Fresh random starts use Random(HOLDOUT_SEED + map number)."""


@dataclass(frozen=True)
class Row:
    map: str
    key: Key
    offset: tuple[float, float]
    """Target center minus player position, on X and Z."""
    returns: tuple[float, ...]


@dataclass(frozen=True)
class RoutineTable:
    routines: tuple[Routine, ...]
    rows: tuple[Row, ...]


def features(
    frame: Frame, target: Platform, yaw: float
) -> tuple[Key, tuple[float, float]]:
    x, y, z = frame["position"]
    key = (
        yaw,
        round(target.top_y - y, 2),
        target.max_x - target.min_x,
        target.max_z - target.min_z,
    )
    center_x = (target.min_x + target.max_x) / 2
    center_z = (target.min_z + target.max_z) / 2
    return key, (center_x - x, center_z - z)


def measured_return(ending: str, decisions: int) -> float:
    terminal = {"landed": LAND_REWARD, "fell": FALL_REWARD, "timeout": 0.0}[ending]
    return terminal + STEP_PENALTY * decisions


def training_offsets(spacing: float = TRAIN_SPACING) -> list[tuple[float, float]]:
    """A grid that never contains the original start or a 0.1-block grid point."""
    count = floor((MAX_OFFSET + spacing / 2) / spacing) + 1
    axis = [(i + 0.5) * spacing for i in range(-count, count)]
    return [(round(x, 6), round(z, 6)) for x in axis for z in axis]


def grid_offsets() -> list[tuple[float, float]]:
    axis = [-0.2, -0.1, 0.0, 0.1, 0.2]
    return [(x, z) for x in axis for z in axis]


def random_offsets(map_number: str, count: int) -> list[tuple[float, float]]:
    rng = Random(HOLDOUT_SEED + int(map_number))
    return [
        (rng.uniform(-MAX_OFFSET, MAX_OFFSET), rng.uniform(-MAX_OFFSET, MAX_OFFSET))
        for _ in range(count)
    ]


def shifted(course: Course, offset: tuple[float, float]) -> Course:
    x, y, z = course.start
    return replace(course, start=(x + offset[0], y, z + offset[1]))


def collect(map_number: str, offsets: Iterable[tuple[float, float]]) -> RoutineTable:
    """Play every routine from each start in the offline simulator."""
    course = COURSES[map_number]
    cases = [
        {
            "start": shifted(course, o).start,
            "yaw": course.yaw,
            "target": astuple(course.target),
        }
        for o in offsets
    ]
    result = subprocess.run(
        ["node", "src/routine-outcomes.ts", map_number],
        cwd=ROOT,
        input=json.dumps(cases),
        text=True,
        capture_output=True,
        check=True,
        timeout=900,
    )
    saved = json.loads(result.stdout)
    routines = tuple(
        tuple((Action(move), int(ticks)) for move, ticks in steps)
        for steps in saved["routines"]
    )
    rows: list[Row] = []
    for row in saved["rows"]:
        frame = decode_frame(row["frame"])
        if not frame["on_ground"]:
            continue
        key, offset = features(frame, course.target, course.yaw)
        returns = tuple(measured_return(e, int(n)) for e, n in row["outcomes"])
        rows.append(Row(map_number, key, offset, returns))
    return RoutineTable(routines, tuple(rows))


def predict(
    table: RoutineTable, frame: Frame, target: Platform, yaw: float
) -> list[float]:
    """Average each routine's return over the nearest rows with the same geometry."""
    key, (dx, dz) = features(frame, target, yaw)
    matches = [row for row in table.rows if row.key == key]
    if not matches:
        raise ValueError(f"No training rows share this start geometry {key}")
    matches.sort(key=lambda row: hypot(row.offset[0] - dx, row.offset[1] - dz))
    nearest = matches[:NEIGHBORS]
    return [
        sum(row.returns[i] for row in nearest) / len(nearest)
        for i in range(len(table.routines))
    ]


def choose(table: RoutineTable, frame: Frame, target: Platform, yaw: float) -> int:
    """Index of the routine with the highest predicted return (first on ties)."""
    values = predict(table, frame, target, yaw)
    return max(range(len(values)), key=values.__getitem__)


Chooser = Callable[[Frame], int]


def run_grounded(
    stdin: IO[str],
    stdout: IO[str],
    course: Course,
    routines: tuple[Routine, ...],
    chooser: Chooser,
) -> tuple[Outcome, int, int]:
    """Reset, choose one routine from the grounded start, and play it open-loop.

    The chooser runs exactly once. No policy query happens after the first step.
    """
    frame = decode_frame(
        request(
            stdin, stdout, {"op": "reset", "start": course.start, "yaw": course.yaw}
        )
    )
    if not frame["on_ground"]:
        raise RuntimeError(f"Reset at {course.start} did not settle on the ground")
    index = chooser(frame)
    result, decisions = execute_plan(
        stdin, stdout, course.target, list(routines[index])
    )
    return result, decisions, index


def save(table: RoutineTable, path: Path, spacing: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        "format_version": VERSION,
        "spacing": spacing,
        "neighbors": NEIGHBORS,
        "routines": [[[str(a), n] for a, n in routine] for routine in table.routines],
        "rows": [
            {"map": r.map, "key": r.key, "offset": r.offset, "returns": r.returns}
            for r in table.rows
        ],
    }
    path.write_text(json.dumps(payload) + "\n", encoding="utf8")


def load(path: Path) -> RoutineTable:
    saved = json.loads(path.read_text(encoding="utf8"))
    if saved.get("format") != FORMAT or saved.get("format_version") != VERSION:
        raise ValueError(f"{path} is not a grounded routine table")
    routines = tuple(
        tuple((Action(a), int(n)) for a, n in routine) for routine in saved["routines"]
    )
    rows = tuple(
        Row(
            str(r["map"]),
            (float(yaw), float(rise), float(width_x), float(width_z)),
            (float(dx), float(dz)),
            tuple(float(v) for v in r["returns"]),
        )
        for r in saved["rows"]
        for (yaw, rise, width_x, width_z), (dx, dz) in [(r["key"], r["offset"])]
    )
    if any(len(row.returns) != len(routines) for row in rows):
        raise ValueError(f"{path} has rows that do not match its routines")
    return RoutineTable(routines, rows)
