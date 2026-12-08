from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Any, cast
from unittest import TestCase

import numpy as np

from ..rewards import Platform
from .env import Observation, ParkourEnv, Seen, map_env, practice_env
from .evaluate import play
from .qtable import QTable, Row, box, row
from .train import practice_run

STANDING = Seen(
    on_ground=1, gap=3, rise=-1, to_edge=0.6, ahead=4.1, speed=0.28, up_speed=0
)
FLYING = Seen(
    on_ground=0, gap=3, rise=-1.2, to_edge=-1, ahead=1.4, speed=0.31, up_speed=0.1
)


class RowTest(TestCase):
    def test_boxes_round_down_and_clamp(self) -> None:
        self.assertEqual(box(0.6, 0.25, -2, 16), 2)
        self.assertEqual(box(-0.1, 0.25, -2, 16), -1)
        self.assertEqual(box(99, 0.25, -2, 16), 16)

    def test_ground_and_air_rows(self) -> None:
        self.assertEqual(row(STANDING), (1, 6, -2, 2, 5))  # sprinting is speed box 5
        self.assertEqual(row(FLYING), (0, 2, -3, 6, 1))


class QTableTest(TestCase):
    def test_learn_moves_the_score_toward_reward_plus_future(self) -> None:
        table = QTable({(0,): [0.0] * 7, (1,): [10.0] * 7})
        table.learn((0,), 4, reward=-1, next_row=(1,), alpha=0.5, gamma=0.9)
        self.assertAlmostEqual(table.get((0,))[4], 0.5 * (-1 + 0.9 * 10))
        table.learn((0,), 2, reward=100, next_row=None, alpha=0.5, gamma=0.9)
        self.assertAlmostEqual(table.get((0,))[2], 50)

    def test_unseen_rows_tie_and_pick_any_button(self) -> None:
        picks = {QTable().best_button((9,), Random(seed)) for seed in range(50)}
        self.assertEqual(picks, set(range(7)))

    def test_save_and_load_round_trip(self) -> None:
        table = QTable({(1, 6, -2, 2, 5): [0.1, 0, 0, 0, 2 / 3, 0, -3]})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "table.json"
            table.save(path, {"seed": 1})
            self.assertEqual(QTable.load(path).scores, table.scores)


class FakeEnv:
    """A scripted stand-in for ParkourEnv: 4 blocks, so jumps 1-3."""

    def __init__(
        self, script: list[tuple[Seen, float, bool, bool, dict[str, Any]]]
    ) -> None:
        self.courses = [[Platform(0, 1, n, n + 1, 0) for n in range(4)]]
        self.script = script

    def reset(self, *, options: dict[str, int]) -> tuple[Observation, dict[str, int]]:
        return np.array(STANDING, dtype=np.float32), {"jump": options["jump"]}

    def step(
        self, _button: int
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        seen, reward, terminated, truncated, info = self.script.pop(0)
        return np.array(seen, dtype=np.float32), reward, terminated, truncated, info


class Recorder(QTable):
    def __init__(self) -> None:
        super().__init__()
        self.targets: list[tuple[float, Row | None]] = []

    def learn(
        self,
        r: Row,
        button: int,
        reward: float,
        next_row: Row | None,
        alpha: float,
        gamma: float,
    ) -> None:
        self.targets.append((reward, next_row))
        super().learn(r, button, reward, next_row, alpha, gamma)


def practise(script: list[tuple[Seen, float, bool, bool, dict[str, Any]]]) -> Recorder:
    table = Recorder()
    practice_run(cast(ParkourEnv, FakeEnv(script)), table, epsilon=0, rng=Random(0))
    return table


class PracticeRunTest(TestCase):
    def test_a_fall_has_no_next_row(self) -> None:
        table = practise(
            [(FLYING, -101, True, False, {"jump": 1, "landed": False, "fell": True})]
        )
        self.assertEqual(table.targets[0], (-101, None))

    def test_a_time_out_still_looks_at_the_next_row(self) -> None:
        table = practise(
            [(FLYING, -1, False, True, {"jump": 1, "landed": False, "fell": False})]
        )
        self.assertEqual(table.targets[0], (-1, row(FLYING)))

    def test_landing_before_the_last_block_ends_the_run_but_looks_ahead(self) -> None:
        landed = {"jump": 2, "landed": True, "fell": False}
        table = practise(
            [(STANDING, 99, False, False, landed)]
        )  # starts on jump 1 or 2
        self.assertEqual(table.targets[0], (99, row(STANDING)))


class TrainAndPlayTest(TestCase):
    def test_practice_fills_the_table_and_maps_never_change_it(self) -> None:
        table, rng = QTable(), Random(3)
        with TemporaryDirectory() as folder:
            env = practice_env(courses=2, seed=3, folder=Path(folder))
            try:
                for _ in range(5):
                    practice_run(env, table, epsilon=1, rng=rng)
            finally:
                env.close()
        self.assertGreater(len(table.scores), 0)
        before = table.copy().scores
        env = map_env("1")
        try:
            result = play(env, table, seed=0, jump=1, solo=True)
            play(env, table, seed=0)
        finally:
            env.close()
        self.assertEqual(table.scores, before)
        self.assertEqual(set(result), {"landed", "steps", "unseen"})
        self.assertIn(result["landed"], (0, 1))
