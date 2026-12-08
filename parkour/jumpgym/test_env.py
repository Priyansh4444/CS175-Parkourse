from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from ..rewards import Frame, Platform
from .env import BUTTONS, ParkourEnv, Seen, map_env, measure, practice_env
from .jumps import write_platforms

TAKEOFF, LANDING = Platform(0, 1, 0, 1, 0), Platform(0, 1, 4, 5, -1)
FRAME: Frame = {
    "position": (0.5, 0.0, 0.8),
    "velocity": (0.01, 0.0, 0.25),
    "on_ground": True,
}


def turn(p: Platform) -> Platform:
    """Rotate a block 90 degrees about the origin: (x, z) -> (-z, x)."""
    return Platform(-p.max_z, -p.min_z, p.min_x, p.max_x, p.top_y)


def mirror(p: Platform) -> Platform:
    return Platform(-p.max_x, -p.min_x, p.min_z, p.max_z, p.top_y)


def turn_frame(f: Frame) -> Frame:
    (x, y, z), (vx, vy, vz) = f["position"], f["velocity"]
    return {
        "position": (-z, y, x),
        "velocity": (-vz, vy, vx),
        "on_ground": f["on_ground"],
    }


def mirror_frame(f: Frame) -> Frame:
    (x, y, z), (vx, vy, vz) = f["position"], f["velocity"]
    return {
        "position": (-x, y, z),
        "velocity": (-vx, vy, vz),
        "on_ground": f["on_ground"],
    }


class MeasureTest(TestCase):
    def test_the_bot_sees_a_straight_jump_in_blocks(self) -> None:
        seen = measure(FRAME, TAKEOFF, LANDING)
        self.assertAlmostEqual(seen.gap, 3)
        self.assertAlmostEqual(seen.rise, -1)
        self.assertAlmostEqual(seen.to_edge, 0.2)
        self.assertAlmostEqual(seen.ahead, 3.7)
        self.assertAlmostEqual(seen.speed, 0.25)

    def test_turned_and_mirrored_copies_look_identical(self) -> None:
        expected = measure(FRAME, TAKEOFF, LANDING)
        takeoff, landing, frame = TAKEOFF, LANDING, FRAME
        for _ in range(4):
            takeoff, landing, frame = turn(takeoff), turn(landing), turn_frame(frame)
            for copy in (
                measure(frame, takeoff, landing),
                measure(mirror_frame(frame), mirror(takeoff), mirror(landing)),
            ):
                for got, want in zip(copy, expected, strict=True):
                    self.assertAlmostEqual(got, want)


class EnvTest(TestCase):
    def test_map_1_steps_and_rewards(self) -> None:
        env = map_env("1")
        try:
            observation, info = env.reset(seed=0)
            self.assertEqual(observation.shape, (len(Seen._fields),))
            self.assertEqual(info, {"jump": 1})
            _, reward, terminated, truncated, info = env.step(BUTTONS.index("idle"))
            self.assertEqual((reward, terminated, truncated), (-1, False, False))
        finally:
            env.close()

    def test_landing_moves_on_and_the_last_landing_ends_the_run(self) -> None:
        # Gap-1 hops onto 3-block-long landings, easy for repeated walk_jumps.
        course = [
            Platform(0, 1, 0, 1, 0),
            Platform(0, 1, 2, 5, 0),
            Platform(0, 1, 6, 9, 0),
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hops.csv"
            write_platforms(path, course)
            env = ParkourEnv([course], str(path))
            try:
                env.reset()
                rewards: list[float] = []
                jumps: list[object] = []
                terminated = truncated = False
                while not (terminated or truncated):
                    _, reward, terminated, truncated, info = env.step(
                        BUTTONS.index("walk_jump")
                    )
                    rewards.append(reward)
                    jumps.append(info["jump"])
                self.assertEqual(rewards.count(99), 2)
                self.assertEqual(rewards[-1], 99)
                self.assertEqual(jumps[0], 1)
                self.assertEqual(jumps[-1], 2)
                self.assertTrue(terminated)
            finally:
                env.close()

    def test_a_practice_run_ends_by_landing_falling_or_timing_out(self) -> None:
        with TemporaryDirectory() as folder:
            env = practice_env(courses=3, seed=1, folder=Path(folder))
            try:
                env.reset(seed=1)
                terminated = truncated = False
                info: dict[str, object] = {}
                while not (terminated or truncated):
                    _, reward, terminated, truncated, info = env.step(
                        env.np_random.integers(len(BUTTONS))
                    )
                    self.assertIn(reward, (-1, 99, -101))
                self.assertEqual(info["fell"] or info["landed"], terminated)
            finally:
                env.close()
