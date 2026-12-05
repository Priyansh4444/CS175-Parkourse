import json
from io import StringIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase

from .general import attempt, run_course
from .jumps import Jump, JumpFrame, jumps_of
from .q_learning import ACTIONS, Action
from .rewards import Frame, Platform
from .tiles import (
    Neighbors,
    Table,
    average,
    clip_ranges,
    encode,
    load,
    ranges_from_json,
    ranges_to_json,
    save,
    update,
    values,
)

JUMP = Jump("t", 1, Platform(0, 1, 0, 1, 0), Platform(0, 1, 3, 4, 0))
START: Frame = {"position": (0.5, 0.0, 0.5), "velocity": (0, 0, 0), "on_ground": True}
LANDED: Frame = {"position": (0.5, 0.0, 3.5), "velocity": (0, 0, 0), "on_ground": True}
FALLEN: Frame = {
    "position": (0.5, -2.0, 2.0),
    "velocity": (0, -1, 0),
    "on_ground": False,
}
AIRBORNE: Frame = {
    "position": (0.5, 0.6, 1.5),
    "velocity": (0, 0.1, 0.2),
    "on_ground": False,
}
RUN_JUMP = ACTIONS.index(Action.RUN_JUMP)


def replies(*results: object) -> StringIO:
    return StringIO("".join(json.dumps({"result": r}) + "\n" for r in results))


def sent(requests: StringIO) -> list[dict[str, object]]:
    return [json.loads(line) for line in requests.getvalue().splitlines()]


def prefer(action: int, frame: Frame, jump: Jump) -> Table:
    row = [0.0] * len(ACTIONS)
    row[action] = 1.0
    return {key: list(row) for key in encode(frame, JumpFrame(frame["position"], jump))}


class TilesTest(TestCase):
    def test_values_average_known_rows_and_count_unknown_as_zero(self) -> None:
        keys = encode(START, JumpFrame(START["position"], JUMP))
        self.assertEqual(len(keys), 3)
        table: Table = {keys[0]: [3.0] * len(ACTIONS)}
        self.assertEqual(values(table, keys), [1.0] * len(ACTIONS))
        self.assertEqual(values({}, keys), [0.0] * len(ACTIONS))

    def test_update_moves_every_active_row_by_the_same_step(self) -> None:
        keys = encode(START, JumpFrame(START["position"], JUMP))
        table: Table = {}
        update(table, keys, RUN_JUMP, 100.0, None)
        self.assertEqual({row[RUN_JUMP] for row in table.values()}, {16.0})
        self.assertAlmostEqual(values(table, keys)[RUN_JUMP], 16.0)

    def test_saved_table_loads_unchanged(self) -> None:
        table = prefer(RUN_JUMP, START, JUMP)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "table.json"
            save(path, table, {"stage": "base", "seed": 1})
            loaded, meta = load(path)
        self.assertEqual(loaded, table)
        self.assertEqual(meta["seed"], 1)


class BackboneTest(TestCase):
    def test_backbone_clips_features_to_the_visited_range(self) -> None:
        view = JumpFrame(START["position"], JUMP)
        base = prefer(RUN_JUMP, START, JUMP) | prefer(RUN_JUMP, AIRBORNE, JUMP)
        ranges = clip_ranges(base)
        keys = encode(START, view, ranges)
        self.assertEqual(len(keys), 4)
        self.assertEqual(keys[3][:2], (1, 3))
        # Far behind the takeoff edge, the backbone still reads the visited row.
        far: Frame = {**START, "position": (0.5, 0.0, -20.0)}
        self.assertEqual(encode(far, view, ranges)[3], keys[3])
        self.assertNotEqual(encode(far, view)[0], keys[0])

    def test_clip_ranges_survive_a_save(self) -> None:
        ranges = clip_ranges(
            prefer(RUN_JUMP, START, JUMP) | prefer(RUN_JUMP, AIRBORNE, JUMP)
        )
        self.assertEqual(ranges_from_json(ranges_to_json(ranges)), ranges)
        self.assertIsNone(ranges_from_json(None))
        with self.assertRaises(ValueError):
            clip_ranges(prefer(RUN_JUMP, START, JUMP))


class FallbackTest(TestCase):
    def test_unseen_rows_prefer_a_neighbor_that_differs_only_in_height(self) -> None:
        # Grounded tile 0 reads (to_target, height, forward_speed, to_takeoff_edge).
        table: Table = {
            (1, 0, 5, 2, 0, 1): [1.0] * len(ACTIONS),  # height 2 bins up
            (1, 0, 5, 0, 1, 1): [9.0] * len(ACTIONS),  # L1 distance 1, other speed
        }
        fill = Neighbors(table)
        self.assertEqual(fill.row((1, 0, 5, 0, 0, 1)), [1.0] * len(ACTIONS))
        # No height-only neighbor: the nearest key by L1 distance.
        self.assertEqual(fill.row((1, 0, 6, 0, 1, 1)), [9.0] * len(ACTIONS))
        # A tile the table never used stays zero.
        self.assertEqual(fill.row((0, 1, 0, 0, 0, 0)), [0.0] * len(ACTIONS))

    def test_values_fill_only_unseen_keys(self) -> None:
        seen = (1, 0, 5, 2, 0, 1)
        table: Table = {seen: [4.0] * len(ACTIONS)}
        fill = Neighbors(table)
        self.assertEqual(values(table, (seen,), fill), [4.0] * len(ACTIONS))
        self.assertEqual(
            values(table, (seen, (1, 0, 5, 0, 0, 1)), fill), [4.0] * len(ACTIONS)
        )
        self.assertEqual(
            values(table, (seen, (1, 0, 5, 0, 0, 1))), [2.0] * len(ACTIONS)
        )

    def test_training_refuses_filled_rows(self) -> None:
        with self.assertRaises(ValueError):
            attempt(
                (StringIO(), replies()),
                JUMP,
                START,
                {},
                Random(0),
                train=True,
                fallback=Neighbors({}),
            )


class AverageTest(TestCase):
    def test_average_counts_a_missing_key_as_zeros(self) -> None:
        shared, only = (1, 0, 0, 0, 0, 0), (1, 0, 1, 0, 0, 0)
        merged = average(
            [
                {shared: [2.0] * len(ACTIONS), only: [4.0] * len(ACTIONS)},
                {shared: [4.0] * len(ACTIONS)},
            ]
        )
        self.assertEqual(
            merged, {shared: [3.0] * len(ACTIONS), only: [2.0] * len(ACTIONS)}
        )


class AttemptTest(TestCase):
    def test_a_landing_on_the_first_tick_ends_the_decision(self) -> None:
        requests = StringIO()
        end, frame, steps = attempt(
            (requests, replies([LANDED])),
            JUMP,
            START,
            prefer(RUN_JUMP, START, JUMP),
            Random(0),
        )
        self.assertEqual((end, frame, steps), ("landed", LANDED, 1))
        (step,) = sent(requests)
        self.assertEqual(
            step, {"op": "step", "action": "run_jump", "yaw": 0.0, "ticks": 1}
        )

    def test_the_heading_follows_a_sideways_slide_on_the_takeoff(self) -> None:
        jump = Jump("t", 1, Platform(0, 3, 0, 1, 0), Platform(0, 1, 3, 4, 0))
        start: Frame = {
            "position": (0.5, 0.0, 0.5),
            "velocity": (0, 0, 0),
            "on_ground": True,
        }
        slid: Frame = {
            "position": (2.5, 0.0, 0.6),
            "velocity": (0.1, 0, 0),
            "on_ground": True,
        }
        requests = StringIO()
        attempt(
            (requests, replies([slid], [slid], [FALLEN])),
            jump,
            start,
            {},
            Random(0),
        )
        first, _, second = sent(requests)
        self.assertEqual(first["yaw"], 0.0)
        self.assertGreater(float(str(second["yaw"])), 0)  # turned back toward -x

    def test_training_updates_and_replays_a_landing(self) -> None:
        table = prefer(RUN_JUMP, START, JUMP)
        keys = encode(START, JumpFrame(START["position"], JUMP))
        end, *_ = attempt(
            (StringIO(), replies([LANDED])),
            JUMP,
            START,
            table,
            Random(0),
            epsilon=0.0,
            train=True,
        )
        self.assertEqual(end, "landed")
        # Four backward replays push the value past a single update's.
        single = 1.0 + 0.16 * (99.0 - 1.0)
        self.assertGreater(values(table, keys)[RUN_JUMP], single)

    def test_course_runs_until_the_first_miss_without_resetting(self) -> None:
        first, second = jumps_of("1")[:2]
        spawn: Frame = {
            "position": (19.5, -7.0, 10.5),
            "velocity": (0, 0, 0),
            "on_ground": True,
        }
        target = first.target
        landed: Frame = {
            "position": (
                (target.min_x + target.max_x) / 2,
                target.top_y,
                target.min_z + 0.5,
            ),
            "velocity": (0, 0, 0),
            "on_ground": True,
        }
        fell: Frame = {
            "position": (0, -40.0, 0),
            "velocity": (0, -1, 0),
            "on_ground": False,
        }
        table = prefer(RUN_JUMP, spawn, first) | prefer(RUN_JUMP, landed, second)
        requests = StringIO()
        ends = run_course((requests, replies(spawn, [landed], [fell])), "1", table, 0)
        self.assertEqual(ends, ["landed", "fell"])
        self.assertEqual([c["op"] for c in sent(requests)], ["reset", "step", "step"])
