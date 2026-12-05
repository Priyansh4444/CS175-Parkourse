import json
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import evaluate
from .courses import COURSES
from .q_learning import Action, QTable, encode
from .rewards import Frame, Outcome
from .train import (
    heading,
    jump_path,
    load,
    save,
    train_episode,
    train_jumps,
    train_map,
)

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

    def test_heading_re_aims_only_while_on_the_takeoff_platform(self) -> None:
        drifted: Frame = {**START, "position": (19.0, -7, 11.5)}
        self.assertEqual(heading(START, COURSE, 0.0), 0.0)
        # Slid off the target's lane toward -x, the bot turns back toward +x
        # (negative yaw).
        self.assertLess(heading(drifted, COURSE, 0.0), 0)
        airborne: Frame = {
            **drifted,
            "position": (19.0, -6.5, 11.5),
            "on_ground": False,
        }
        self.assertEqual(heading(airborne, COURSE, 12.5), 12.5)

    def test_every_training_step_sends_the_current_heading(self) -> None:
        requests = StringIO()
        train_episode(
            requests, replies(START, [LANDING, FALL]), COURSE, {}, 0, Random(17)
        )
        _, step = map(json.loads, requests.getvalue().splitlines())
        self.assertEqual(step["yaw"], 0)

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

    def test_mixed_training_rejects_a_failed_tie_seed_on_a_moving_start(self) -> None:
        moving = replace(COURSE, velocity=(0, -0.08, 0.2))
        pipes = (StringIO(), StringIO())
        landing = (Outcome.LANDED, LANDING, 1)
        fall = (Outcome.FELL, FALL, 1)
        with (
            patch("parkour.train.open_bot", return_value=nullcontext(pipes)),
            patch("parkour.train.train_episode", return_value=(Outcome.LANDED, [])),
            patch("parkour.train.reset_course", return_value=START),
            patch("parkour.train.run_jump", side_effect=[landing] * 4 + [fall]) as run,
            redirect_stdout(StringIO()),
        ):
            self.assertIsNone(train_map("1", 2, 17, False, {}, COURSE, (moving,)))
        self.assertEqual(
            [call.args[2] for call in run.call_args_list],
            [
                COURSE,
                COURSE,
                COURSE,
                moving,
                moving,
            ],
        )

    def test_standalone_retrain_clears_failed_table_and_dependent_mixed_tables(
        self,
    ) -> None:
        with (
            TemporaryDirectory() as directory,
            patch("parkour.train.ROOT", Path(directory)),
            patch("parkour.train.train_map", return_value=None),
            redirect_stdout(StringIO()),
        ):
            for number, jump, tables in (
                ("1", 1, "standalone"),
                ("1", 2, "standalone"),
                ("1", 2, "mixed"),
                ("2", 2, "mixed"),
            ):
                save({}, jump_path(number, jump, tables), number, 1, 17, jump)
            self.assertEqual(train_jumps("1", [1], 1, 17, False), {1: None})
            self.assertFalse(jump_path("1", 1).exists())
            self.assertFalse(jump_path("1", 2, "mixed").exists())
            self.assertTrue(jump_path("1", 2).exists())
            self.assertTrue(jump_path("2", 2, "mixed").exists())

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
