from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from ..rewards import Platform
from .deep import Practice, streak_on
from .env import ParkourEnv
from .jumps import write_platforms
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
