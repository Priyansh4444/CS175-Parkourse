import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from .courses import COURSES
from .q_learning import Action
from .rewards import Frame, Outcome
from .routines import (
    Routine,
    RoutineTable,
    Row,
    choose,
    features,
    grid_offsets,
    load,
    random_offsets,
    run_grounded,
    save,
    training_offsets,
)

COURSE = COURSES["1"]
START: Frame = {"position": COURSE.start, "velocity": (0, 0, 0), "on_ground": True}
AIR: Frame = {**START, "position": (19.5, -6.5, 11.5), "on_ground": False}
LANDING: Frame = {**START, "position": (19.5, -6, 13.5)}
ROUTINES: tuple[Routine, ...] = (
    ((Action.BACK, 2), (Action.RUN_JUMP, 1)),
    ((Action.RUN, 3), (Action.RUN_JUMP, 1), (Action.RUN, 4)),
)


class Recorder(StringIO):
    """Request stream that logs each request beside the chooser's calls."""

    def __init__(self, log: list[str]) -> None:
        super().__init__()
        self.log = log

    def write(self, s: str) -> int:
        self.log.append(json.loads(s)["op"])
        return super().write(s)


def replies(*results: object) -> StringIO:
    return StringIO("".join(json.dumps({"result": r}) + "\n" for r in results))


class GroundedRoutineTest(TestCase):
    def test_one_selection_before_execution_and_none_midair(self) -> None:
        log: list[str] = []
        seen: list[Frame] = []

        def chooser(frame: Frame) -> int:
            log.append("choose")
            seen.append(frame)
            return 1

        # Run 3 ticks = 2 + 1, jump = 1, then four airborne ticks land on the last.
        stdout = replies(
            START, [START, START], [START], [AIR], [AIR, AIR], [AIR, LANDING]
        )
        result, decisions, index = run_grounded(
            Recorder(log), stdout, COURSE, ROUTINES, chooser
        )
        self.assertIs(result, Outcome.LANDED)
        self.assertEqual(index, 1)
        self.assertEqual(decisions, 5)
        self.assertEqual(log, ["reset", "choose", *["step"] * 5])
        self.assertEqual(seen, [START])

    def test_rejects_a_start_that_is_not_grounded(self) -> None:
        with self.assertRaises(RuntimeError):
            run_grounded(StringIO(), replies(AIR), COURSE, ROUTINES, lambda _: 0)

    def test_prediction_averages_nearest_rows_with_matching_geometry(self) -> None:
        key, (dx, dz) = features(START, COURSE.target, COURSE.yaw)
        other = (key[0], key[1] + 1, key[2], key[3])
        table = RoutineTable(
            ROUTINES,
            (
                Row("1", key, (dx + 0.02, dz), (99.0, -100.0)),
                Row("1", key, (dx - 0.02, dz), (99.0, 95.0)),
                Row("1", key, (dx, dz + 0.02), (-100.0, 95.0)),
                Row("1", key, (dx, dz - 0.02), (-100.0, 95.0)),
                Row("1", key, (dx + 1, dz), (99.0, -100.0)),
                Row("3", other, (dx, dz), (99.0, -100.0)),
            ),
        )
        self.assertEqual(choose(table, START, COURSE.target, COURSE.yaw), 1)

    def test_training_starts_avoid_every_evaluation_start(self) -> None:
        train = training_offsets()
        held_out = [(0.0, 0.0), *grid_offsets()]
        for number in COURSES:
            held_out += random_offsets(number, 1000)
        nearest = min(
            max(abs(x - a), abs(z - b)) for x, z in train for a, b in held_out
        )
        self.assertGreater(nearest, 0)
        self.assertTrue(set(train).isdisjoint(held_out))
        self.assertGreaterEqual(
            min(
                max(abs(x - a), abs(z - b)) for x, z in train for a, b in held_out[:26]
            ),
            0.0249,
        )

    def test_table_round_trip(self) -> None:
        key, offset = features(START, COURSE.target, COURSE.yaw)
        table = RoutineTable(ROUTINES, (Row("1", key, offset, (90.0, -100.0)),))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "routines.json"
            save(table, path, 0.05)
            self.assertEqual(load(path), table)
