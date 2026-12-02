from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from .courses import COURSES, course_for_jump, facing, jump_count
from .rewards import Platform
from .train import load, save


def unit(x: float, z: float) -> Platform:
    return Platform(x, x + 1, z, z + 1, 0)


class CoursesTest(TestCase):
    def test_first_jump_matches_the_hand_written_courses(self) -> None:
        for number, course in COURSES.items():
            built = course_for_jump(number, 1)
            self.assertEqual(built.start, course.start)
            self.assertEqual(built.target, course.target)
            self.assertEqual(built.folder, course.folder)

    def test_facing_uses_minecraft_yaw(self) -> None:
        start = (0.5, 0.0, 0.5)
        self.assertAlmostEqual(facing(start, unit(0, 3)), 0)  # +z
        self.assertAlmostEqual(facing(start, unit(-3, 0)), 90)  # -x
        self.assertAlmostEqual(abs(facing(start, unit(0, -3))), 180)  # -z
        self.assertAlmostEqual(facing(start, unit(3, 0)), -90)  # +x

    def test_later_jumps_start_on_the_previous_landing(self) -> None:
        first, second = course_for_jump("1", 1), course_for_jump("1", 2)
        target = first.target
        self.assertEqual(
            second.start,
            (
                (target.min_x + target.max_x) / 2,
                target.top_y,
                (target.min_z + target.max_z) / 2,
            ),
        )

    def test_jump_numbers_are_checked(self) -> None:
        self.assertEqual(jump_count("1"), 28)
        with self.assertRaises(ValueError):
            course_for_jump("1", 0)
        with self.assertRaises(ValueError):
            course_for_jump("1", 29)

    def test_checkpoint_rejects_the_wrong_jump(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "jump.json"
            save({}, path, "1", 10, 17, jump=5)
            self.assertEqual(load(path, jump=5), ("1", {}))
            with self.assertRaises(ValueError):
                load(path)
