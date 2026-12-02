import json
from io import StringIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import evaluate
from .assist import run_plan
from .courses import COURSES
from .q_learning import Action, QTable, encode
from .rewards import Frame, Outcome
from .train import load, save, train_episode

COURSE = COURSES["1"]
START: Frame = {"position": COURSE.start, "velocity": (0, 0, 0), "on_ground": True}
LANDING: Frame = {**START, "position": (19.5, -6, 13.5)}
FALL: Frame = {**START, "position": (19.5, -8, 14.5), "on_ground": False}


def replies(*results: object) -> StringIO:
    return StringIO("".join(json.dumps({"result": r}) + "\n" for r in results))


class TrainTest(TestCase):
    def test_map_reset_and_first_tick_landing(self) -> None:
        requests = StringIO()
        table: QTable = {}
        result, trace = train_episode(
            requests, replies(START, [LANDING, FALL]), COURSE, table, 0.5, Random(17)
        )
        self.assertIs(result, Outcome.LANDED)
        self.assertEqual(len(trace), 1)
        reset, step = map(json.loads, requests.getvalue().splitlines())
        self.assertEqual(reset, {"op": "reset", "start": [19.5, -7, 10.5], "yaw": 0})
        self.assertEqual(step["op"], "step")
        self.assertEqual(len(table), 1)

    def test_greedy_check_reads_the_table_without_writing(self) -> None:
        table: QTable = {(encode(START, COURSE.target), Action.RUN_JUMP): 5.0}
        before = table.copy()
        result, _ = train_episode(
            StringIO(),
            replies(START, [FALL, FALL]),
            COURSE,
            table,
            0,
            Random(0),
            learn=False,
        )
        self.assertIs(result, Outcome.FELL)
        self.assertEqual(table, before)

    def test_checkpoint_round_trip(self) -> None:
        table: QTable = {(encode(START, COURSE.target), Action.RUN): -3.5}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "map-1.json"
            save(table, path, "1", episodes=12, seed=17)
            self.assertEqual(load(path), ("1", table))

    def test_evaluate_reuses_one_shared_checkpoint(self) -> None:
        table: QTable = {(encode(START, COURSE.target), Action.RUN): -3.5}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "shared.json"
            save(table, path, "all", episodes=12, seed=17)
            self.assertEqual(load(path), ("all", table))
            with (
                patch("sys.argv", ["evaluate", str(path)]),
                patch.object(evaluate, "evaluate_map") as evaluate_map,
            ):
                evaluate.main()
            calls = [call.args for call in evaluate_map.call_args_list]
            self.assertEqual([number for number, _, _ in calls], list(COURSES))
            self.assertEqual(calls[0][1], table)
            self.assertTrue(all(row[1] is calls[0][1] for row in calls))

    def test_assisted_plan_stops_on_first_landing_frame(self) -> None:
        requests = StringIO()
        result, decisions = run_plan(
            requests,
            replies(START, [LANDING, FALL]),
            COURSE,
            [(Action.RUN_JUMP, 2), (Action.IDLE, 4)],
        )
        self.assertIs(result, Outcome.LANDED)
        self.assertEqual(decisions, 1)
        messages = [json.loads(line) for line in requests.getvalue().splitlines()]
        self.assertEqual([message["op"] for message in messages], ["reset", "step"])
        self.assertEqual(messages[1]["ticks"], 2)
