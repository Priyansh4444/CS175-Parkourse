import json
from contextlib import redirect_stdout
from io import StringIO
from unittest import TestCase

from .chain import run_course
from .courses import course_for_jump, jump_count
from .q_learning import Action, QTable, encode
from .rewards import Frame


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
