"""Turning, mirroring, or moving a jump must not change any outcome.

This plays real routines in the offline simulator (Node), so it is slower than
the other unit tests: a few seconds.
"""

from collections.abc import Callable
from unittest import TestCase

from .grounded import encode
from .layouts import Layout, Vec, blocks_of, two_block_layout
from .rewards import Platform
from .routines import ROUTINES, simulator

Map2D = Callable[[float, float], tuple[float, float]]
TRANSFORMS: dict[str, tuple[Map2D, int]] = {
    "rotate 90": (lambda x, z: (z, -x), 0),
    "rotate 180": (lambda x, z: (-x, -z), 0),
    "rotate 270": (lambda x, z: (-z, x), 0),
    "mirror": (lambda x, z: (-x, z), 0),
    "move": (lambda x, z: (x + 1000, z - 777), 40),
}


def transformed(layout: Layout, f: Map2D, dy: int) -> Layout:
    def box(p: Platform) -> Platform:
        (x0, z0), (x1, z1) = f(p.min_x, p.min_z), f(p.max_x, p.max_z)
        return Platform(
            min_x=min(x0, x1),
            max_x=max(x0, x1),
            min_z=min(z0, z1),
            max_z=max(z0, z1),
            top_y=p.top_y + dy,
        )

    x, y, z = layout.pose
    px, pz = f(x, z)
    pose: Vec = (px, y + dy, pz)
    start, target = box(layout.start), box(layout.target)
    return Layout(layout.name + "'", start, target, pose, blocks_of(start, target))


class InvarianceTest(TestCase):
    def test_turned_mirrored_and_moved_jumps_play_identically(self) -> None:
        jumps = [
            two_block_layout("4>2-1", 4, 2, -1),
            two_block_layout("3+1", 3, 0, 1),
        ]
        routines = ROUTINES[::40]
        with simulator() as sim:
            for jump in jumps:
                for pose in (jump.pose, (0.3, 1.0, 0.7)):
                    base = Layout(jump.name, jump.start, jump.target, pose, jump.solid)
                    expected = [sim.play(base, pose, r) for r in routines]
                    for name, (f, dy) in TRANSFORMS.items():
                        other = transformed(base, f, dy)
                        with self.subTest(jump=jump.name, transform=name):
                            self.assertEqual(
                                encode(other.pose, other), encode(pose, base)
                            )
                            got = [sim.play(other, other.pose, r) for r in routines]
                            self.assertEqual(got, expected)
