from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from ..rewards import Platform
from .deep import JumpStart, Practice, Shape, streak_on
from .env import BUTTONS, ParkourEnv
from .jumps import write_platforms
from .plan_learn import Table
from .plans import AT_ONCE, KEEP, PLANS, Plan, PlanEnv

HOPS = [
    Platform(0, 1, 0, 1, 0),
    Platform(0, 1, 2, 5, 0),
    Platform(0, 1, 6, 9, 0),
    Platform(0, 1, 10, 13, 0),
]
EASY = PLANS.index(Plan(KEEP, "run", AT_ONCE, "stop"))


class PracticeTest(TestCase):
    def test_starts_standing_and_stops_before_the_last_jump(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hops.csv"
            write_platforms(path, HOPS)
            env = Practice(PlanEnv(ParkourEnv([HOPS], str(path))))
            try:
                starts = set[int]()
                for seed in range(8):
                    _, info = env.reset(seed=seed)
                    starts.add(info["jump"])
                    while True:
                        _, _, terminated, truncated, info = env.step(EASY)
                        if terminated or truncated:
                            break
                    self.assertTrue(info["landed"])
                    self.assertEqual(
                        info["jump"], 2
                    )  # the last jump (3) is never played
                self.assertEqual(starts, {1, 2})
            finally:
                env.close()

    def test_streak_counts_landings_until_the_course_ends(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hops.csv"
            write_platforms(path, HOPS)
            env = PlanEnv(ParkourEnv([HOPS], str(path)))
            try:
                self.assertEqual(streak_on(env, lambda _: EASY, 0, 1, solo=False), 3)
                self.assertEqual(streak_on(env, lambda _: EASY, 0, 2, solo=True), 1)
            finally:
                env.close()


class ShapeTest(TestCase):
    def test_shaping_adds_only_a_constant_to_a_whole_run(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hops.csv"
            write_platforms(path, HOPS)
            plain = ParkourEnv([HOPS], str(path))
            shaped = Shape(ParkourEnv([HOPS], str(path)), gamma=1.0)
            try:
                totals = list[float]()
                for env in (plain, shaped):
                    obs, _ = env.reset()
                    start, total = abs(float(obs[Shape.AHEAD])), 0.0
                    while True:  # walk off the edge
                        _, reward, terminated, truncated, _ = env.step(
                            BUTTONS.index("walk")
                        )
                        total += reward
                        if terminated or truncated:
                            break
                    self.assertTrue(terminated)
                    totals.append(total)
                    if env is shaped:
                        self.assertAlmostEqual(
                            totals[1] - totals[0], Shape.SCALE * start, places=4
                        )
            finally:
                plain.close()
                shaped.close()


class JumpStartTest(TestCase):
    def test_the_guide_hands_over_mid_jump_or_after_landing(self) -> None:
        guide: Table = {}  # an empty table: the guide plays any plan
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hops.csv"
            write_platforms(path, HOPS)
            env = JumpStart(Practice(ParkourEnv([HOPS], str(path))), guide)
            try:
                env.reset(seed=3)
                for _ in range(10):
                    _, info = env.reset()
                    self.assertIn(info["jump"], {1, 2, 3})  # never a finished run
            finally:
                env.close()

    def test_no_guide_steps_is_a_plain_standing_start(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hops.csv"
            write_platforms(path, HOPS)
            env = JumpStart(Practice(ParkourEnv([HOPS], str(path))), {}, most=0)
            try:
                obs, _ = env.reset(seed=1)
                self.assertEqual(float(obs[5]), 0.0)  # Seen.speed: standing still
            finally:
                env.close()
