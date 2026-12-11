from itertools import pairwise
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase

from ..courses import DATA, load_platforms
from ..rewards import Platform
from .env import BUTTONS, ParkourEnv
from .jumps import (
    CATALOG,
    LONGEST_JUMP,
    MAX_GAP,
    JumpShape,
    place,
    practice_course,
    practice_shape,
    shape_of,
    too_close,
    write_platforms,
)

START = Platform(0, 1, 0, 1, 0)


def clears_from_standing(gap: int, rise: int) -> bool:
    """Try every "back k, run m, run_jump, keep running" from a 1x1 block."""
    landing = place(START, JumpShape(gap=gap, side=0, rise=rise), heading=0)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "jump.csv"
        write_platforms(path, [START, landing])
        env = ParkourEnv([[START, landing]], str(path))
        try:
            for k in range(3):
                for m in range(8):
                    env.reset()
                    plan = ["back"] * k + ["run"] * m + ["run_jump"] + ["run"] * 30
                    for button in plan:
                        _, _, terminated, truncated, info = env.step(
                            BUTTONS.index(button)
                        )
                        if info["landed"]:
                            return True
                        if terminated or truncated:
                            break
        finally:
            env.close()
    return False


class JumpShapeTest(TestCase):
    def test_all_eight_directions_fold_into_one_shape(self) -> None:
        for heading in range(4):
            for side in (2, -2):  # right of the heading, then mirrored to the left
                for length, width in ((1, 1), (2, 1), (1, 2)):
                    shape = JumpShape(gap=3, side=side, rise=-1)
                    landing = place(START, shape, heading, length, width)
                    self.assertEqual(
                        shape_of(START, landing), JumpShape(gap=3, side=2, rise=-1)
                    )

    def test_angles_stay_between_0_and_45_degrees(self) -> None:
        self.assertEqual(JumpShape(gap=4, side=0, rise=0).angle, 0)
        self.assertEqual(JumpShape(gap=2, side=2, rise=0).angle, 45)

    def test_every_map_jump_is_straight(self) -> None:
        for number in "123":
            blocks = load_platforms(DATA / f"map{number}-platforms.csv")
            for takeoff, landing in pairwise(blocks):
                self.assertEqual(shape_of(takeoff, landing).angle, 0)


class CatalogTest(TestCase):
    def test_no_practice_gap_is_wider_than_the_wiki_allows(self) -> None:
        for rise, longest in LONGEST_JUMP.items():
            self.assertLessEqual(MAX_GAP[rise], longest + 0.6)

    def test_the_widest_gaps_are_measured_not_guessed(self) -> None:
        self.assertTrue(clears_from_standing(gap=4, rise=0))
        self.assertTrue(clears_from_standing(gap=5, rise=-2))
        self.assertFalse(clears_from_standing(gap=5, rise=-1))

    def test_catalog_has_straight_and_diagonal_jumps(self) -> None:
        self.assertIn(JumpShape(gap=4, side=0, rise=0), CATALOG)
        self.assertIn(JumpShape(gap=2, side=1, rise=-3), CATALOG)
        self.assertNotIn(JumpShape(gap=5, side=0, rise=0), CATALOG)

    def test_balanced_mix_favours_one_level_and_long_flat_gaps(self) -> None:
        rng = Random(5)
        shapes = [practice_shape(rng) for _ in range(20000)]
        self.assertTrue(all(s in CATALOG for s in shapes))
        flat = sum(s.rise == 0 for s in shapes) / len(shapes)
        flat4 = sum(s.rise == 0 and s.gap == 4 for s in shapes) / len(shapes)
        self.assertAlmostEqual(flat, 0.4, delta=0.02)
        self.assertAlmostEqual(flat4, 0.1, delta=0.01)

    def test_practice_courses_use_catalog_jumps_and_never_crowd(self) -> None:
        rng = Random(7)
        for _ in range(200):
            course = practice_course(rng, jumps=8)
            self.assertGreaterEqual(len(course), 2)
            for takeoff, landing in pairwise(course):
                self.assertIn(shape_of(takeoff, landing), CATALOG)
            for n, block in enumerate(course):
                for older in course[: max(n - 1, 0)]:
                    self.assertFalse(too_close(block, older))
