import json
from io import StringIO
from random import Random
from unittest import TestCase

from .q_learning import Action, encode
from .rewards import Frame, Outcome, Platform
from .train_heading import HeadingTable, Jump, Move, train_episode


class TrainHeadingTest(TestCase):
    def test_first_move_can_turn_and_updates_only_the_chosen_heading(self) -> None:
        start = Platform(0, 1, 0, 1, 5)
        target = Platform(3, 4, 0, 1, 5)
        jump = Jump.from_platforms(start, target)
        before: Frame = {
            "position": jump.start,
            "velocity": (0, 0, 0),
            "on_ground": True,
        }
        landed: Frame = {
            "position": (3.5, 5, 0.5),
            "velocity": (0, 0, 0),
            "on_ground": True,
        }
        state = encode(before, target)
        toward = Move(Action.RUN_JUMP, 0)
        turn = Move(Action.RUN_JUMP, 90)
        table: HeadingTable = {(state, toward): 1.0, (state, turn): 2.0}
        inputs = StringIO()
        replies = StringIO(
            json.dumps({"result": before})
            + "\n"
            + json.dumps({"result": [landed, landed]})
            + "\n"
        )

        result, steps, first_heading = train_episode(
            inputs, replies, jump, table, 0.0, Random(0)
        )

        self.assertEqual(
            inputs.getvalue().splitlines(),
            [
                json.dumps({"op": "reset", "start": (0.5, 5, 0.5), "yaw": 270.0}),
                json.dumps({"op": "step", "action": "run_jump", "yaw": 0.0}),
            ],
        )
        self.assertEqual((result, steps, first_heading), (Outcome.LANDED, 1, 0.0))
        self.assertEqual(table, {(state, toward): 1.0, (state, turn): 50.5})
