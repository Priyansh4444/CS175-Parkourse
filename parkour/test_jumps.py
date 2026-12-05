from unittest import TestCase

from .jumps import Jump, JumpFrame, all_jumps, jumps_of, on_takeoff, shape, split
from .rewards import Frame, Platform

VALIDATION = (
    "1:8 1:12 1:13 1:20 1:23 1:24 2:3 2:11 2:12 2:23 3:10 3:15 3:18 3:20 3:21 3:24"
)
HELDOUT = "1:27 2:2 2:6 2:14 2:17 2:21 3:1 3:8 3:25"


def rotate(platform: Platform) -> Platform:
    """Rotate a platform 90 degrees about the origin: (x, z) -> (-z, x)."""
    return Platform(
        -platform.max_z, -platform.min_z, platform.min_x, platform.max_x, platform.top_y
    )


def mirror(platform: Platform) -> Platform:
    """Mirror a platform across x = 0."""
    return Platform(
        -platform.max_x, -platform.min_x, platform.min_z, platform.max_z, platform.top_y
    )


class JumpsTest(TestCase):
    def test_every_course_jump_is_listed_with_its_neighbors(self) -> None:
        jumps = all_jumps()
        self.assertEqual(len(jumps), 28 + 24 + 28)
        first = jumps_of("1")[0]
        self.assertEqual(first.id, "1:1")
        self.assertNotIn(first.source, first.others)
        self.assertNotIn(first.target, first.others)
        self.assertEqual(len(first.others), 27)

    def test_split_is_locked(self) -> None:
        sets = split(all_jumps())
        self.assertEqual(
            {name: len(jumps) for name, jumps in sets.items()},
            {"train": 55, "validation": 16, "heldout": 9},
        )
        self.assertEqual(" ".join(j.id for j in sets["validation"]), VALIDATION)
        self.assertEqual(" ".join(j.id for j in sets["heldout"]), HELDOUT)

    def test_no_shape_is_shared_between_sets(self) -> None:
        sets = split(all_jumps())
        shapes = {name: {shape(j) for j in jumps} for name, jumps in sets.items()}
        self.assertFalse(shapes["train"] & shapes["validation"])
        self.assertFalse(shapes["train"] & shapes["heldout"])
        self.assertFalse(shapes["validation"] & shapes["heldout"])

    def test_features_ignore_rotation_and_mirroring(self) -> None:
        jump = Jump("t", 1, Platform(0, 1, 0, 1, 0), Platform(0, 2, 3, 4, 1))
        frame: Frame = {
            "position": (0.3, 0.0, 0.6),
            "velocity": (0.04, 0.0, 0.2),
            "on_ground": True,
        }
        base = JumpFrame(frame["position"], jump).features(frame)
        x, y, z = frame["position"]
        vx, vy, vz = frame["velocity"]
        turned = Jump("t", 1, rotate(jump.source), rotate(jump.target))
        turned_frame: Frame = {
            "position": (-z, y, x),
            "velocity": (-vz, vy, vx),
            "on_ground": True,
        }
        mirrored = Jump("t", 1, mirror(jump.source), mirror(jump.target))
        mirrored_frame: Frame = {
            "position": (-x, y, z),
            "velocity": (-vx, vy, vz),
            "on_ground": True,
        }
        for other, other_frame in ((turned, turned_frame), (mirrored, mirrored_frame)):
            self.assertEqual(shape(other), shape(jump))
            seen = JumpFrame(other_frame["position"], other).features(other_frame)
            for a, b in zip(seen, base, strict=True):
                self.assertAlmostEqual(a, b)

    def test_features_point_at_the_target(self) -> None:
        jump = Jump("t", 1, Platform(0, 1, 0, 1, 0), Platform(0, 1, 3, 4, 1))
        frame: Frame = {
            "position": (0.5, 0.0, 0.5),
            "velocity": (0.0, 0.0, 0.2),
            "on_ground": True,
        }
        view = JumpFrame(frame["position"], jump)
        self.assertAlmostEqual(view.yaw, 0)  # +z
        f = view.features(frame)
        self.assertAlmostEqual(f.to_target, 2.5)
        self.assertAlmostEqual(f.to_takeoff_edge, 0.5)
        self.assertAlmostEqual(f.height, 1)
        self.assertAlmostEqual(f.forward_speed, 0.2)
        self.assertAlmostEqual(f.side_margin, 0.5)
        self.assertTrue(on_takeoff(frame, jump))
        self.assertFalse(on_takeoff({**frame, "on_ground": False}, jump))
