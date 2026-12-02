import json
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from unittest import TestCase

from .chain import run_course
from .courses import course_for_jump, jump_count
from .momentum import alternate
from .q_learning import Action, QTable, encode
from .rewards import Frame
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
            [landing, landing],
            [fall, fall],
            *(standing(course_for_jump("1", j).start) for j in range(3, total + 1)),
        )
        requests = StringIO()
        with redirect_stdout(StringIO()):
            summary = run_course(requests, reply_stream, "1", tables, 17)
        ops = [json.loads(line)["op"] for line in requests.getvalue().splitlines()]
        self.assertEqual(ops[:4], ["reset", "step", "step", "reset"])
        self.assertEqual(summary["landed"], f"1/{jump_count('1')}")
        self.assertEqual(summary["longest_chain"], 1)
        self.assertEqual(summary["failed"], list(range(2, jump_count("1") + 1)))

    def test_moving_course_reset_sends_its_speed(self) -> None:
        course = replace(course_for_jump("1", 2), velocity=(0, -0.08, 0.2))
        requests = StringIO()
        reset_course(requests, replies(standing(course.start)), course)
        sent = json.loads(requests.getvalue())
        self.assertEqual(sent["velocity"], [0, -0.08, 0.2])
        requests = StringIO()
        reset_course(requests, replies(standing(course.start)), course_for_jump("1", 2))
        self.assertNotIn("velocity", json.loads(requests.getvalue()))

    def test_mixed_starts_alternate_between_courses(self) -> None:
        standing_course = course_for_jump("1", 2)
        moving = replace(standing_course, velocity=(0, -0.08, 0.2))
        lead_in = alternate([moving, standing_course])
        requests = StringIO()
        frames = replies(*(standing(standing_course.start) for _ in range(3)))
        for _ in range(3):
            lead_in(requests, frames)
        sent = [json.loads(line) for line in requests.getvalue().splitlines()]
        self.assertEqual(["velocity" in s for s in sent], [True, False, True])
