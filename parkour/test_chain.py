import json
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from random import Random
from unittest import TestCase

from .chain import run_course, run_jump
from .courses import course_for_jump, jump_count
from .momentum import moving_starts
from .q_learning import Action, QTable, encode
from .rewards import Frame, Outcome
from .train import reset_course


def standing(position: tuple[float, float, float]) -> Frame:
    return {"position": position, "velocity": (0, 0, 0), "on_ground": True}


def replies(*results: object) -> StringIO:
    return StringIO("".join(json.dumps({"result": r}) + "\n" for r in results))


class ChainTest(TestCase):
    def test_landing_continues_without_reset_and_failure_resets(self) -> None:
        first, second = course_for_jump("1", 1), course_for_jump("1", 2)
        start = standing(first.start)
        landing = standing(second.start)
        fall: Frame = {
            "position": (0, -40, 0),
            "velocity": (0, -1, 0),
            "on_ground": False,
        }
        tables: dict[int, QTable] = {
            1: {(encode(start, first.target), Action.RUN_JUMP): 1.0},
            2: {(encode(landing, second.target), Action.RUN_JUMP): 1.0},
        }

        total = jump_count("1")
        reply_stream = replies(
            start,
            [landing],
            [fall],
            *(standing(course_for_jump("1", j).start) for j in range(3, total + 1)),
        )
        requests = StringIO()
        with redirect_stdout(StringIO()):
            summary = run_course(requests, reply_stream, "1", tables, 17)
        commands = [json.loads(line) for line in requests.getvalue().splitlines()]
        self.assertEqual(
            [command["op"] for command in commands[:4]],
            [
                "reset",
                "step",
                "step",
                "reset",
            ],
        )
        self.assertEqual(commands[1]["ticks"], 1)
        self.assertEqual(commands[2]["yaw"], second.yaw)
        self.assertEqual(summary["landed"], f"1/{jump_count('1')}")
        self.assertEqual(summary["longest_chain"], 1)
        self.assertEqual(summary["failed"], [2])
        self.assertEqual(summary["missing_tables"], list(range(3, jump_count("1") + 1)))

    def test_moving_course_reset_sends_its_speed(self) -> None:
        course = replace(course_for_jump("1", 2), velocity=(0, -0.08, 0.2))
        requests = StringIO()
        reset_course(requests, replies(standing(course.start)), course)
        sent = json.loads(requests.getvalue())
        self.assertEqual(sent["velocity"], [0, -0.08, 0.2])
        requests = StringIO()
        reset_course(requests, replies(standing(course.start)), course_for_jump("1", 2))
        self.assertNotIn("velocity", json.loads(requests.getvalue()))

    def test_action_holds_for_two_ticks_if_the_first_does_not_land(self) -> None:
        course = course_for_jump("1", 1)
        start = standing(course.start)
        landing = standing(course_for_jump("1", 2).start)
        table: QTable = {(encode(start, course.target), Action.RUN_JUMP): 1.0}
        requests = StringIO()
        result = run_jump(
            requests, replies([start], [landing]), course, table, start, Random(0)
        )
        self.assertEqual(result, (Outcome.LANDED, landing, 1))
        first, second = map(json.loads, requests.getvalue().splitlines())
        self.assertEqual(
            first, {"op": "step", "action": "run_jump", "ticks": 1, "yaw": course.yaw}
        )
        self.assertEqual(second, {"op": "step", "action": "run_jump", "ticks": 1})

    def test_mixed_starts_vary_horizontal_speed_at_the_observed_position(self) -> None:
        course = course_for_jump("1", 2)
        arrival: Frame = {
            "position": (19.5, -6.0, 13.9),
            "velocity": (0.1, -0.08, 0.2),
            "on_ground": True,
        }
        starts = moving_starts(course, [arrival])
        self.assertEqual(len(starts), 3)
        self.assertEqual(starts[0].velocity, arrival["velocity"])
        self.assertTrue(all(start.start == arrival["position"] for start in starts))
        for start, factor in zip(starts, (1.0, 0.9, 1.1), strict=True):
            assert start.velocity is not None
            self.assertAlmostEqual(start.velocity[0], 0.1 * factor)
            self.assertEqual(start.velocity[1], -0.08)
            self.assertAlmostEqual(start.velocity[2], 0.2 * factor)
