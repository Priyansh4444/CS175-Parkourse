"""A parkour course as a Gymnasium environment.

reset() stands the bot in the middle of a course's first block. Each step()
holds one of the seven buttons for two game ticks and returns what the bot
sees, the reward, and whether the run is over. Landing on the next block
gives +100 and the run carries on to the following jump. Falling gives -100
and ends the run. Every step costs -1.

The same environment runs generated practice courses (for training) and the
real Maps 1-3 (for validation and testing). Only the list of blocks differs.
"""

import subprocess
from contextlib import suppress
from math import atan2, degrees, hypot
from pathlib import Path
from random import Random
from typing import Any, NamedTuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from scripts.smoke import array_items, decode_frame

from ..courses import DATA, center, facing, load_platforms
from ..q_learning import ACTIONS
from ..rewards import (
    FALL_REWARD,
    LAND_REWARD,
    MAX_STEPS,
    STEP_PENALTY,
    Frame,
    Platform,
    is_fall,
    is_landing,
)
from ..train import ROOT, request
from .jumps import practice_course, write_platforms

BUTTONS = ACTIONS
"""idle, walk, run, walk_jump, run_jump, back, sneak."""
Observation = NDArray[np.float32]


class Seen(NamedTuple):
    """What the bot measures, in blocks and blocks per tick.

    "Ahead" means along the line from the takeoff block's centre to the
    landing block's centre, so a jump looks the same whichever way it faces.
    """

    on_ground: float  # 1 standing on a block, 0 in the air
    gap: float  # blocks of air between the two blocks, along the line
    rise: float  # landing block top minus the bot's feet
    to_edge: float  # blocks left before the takeoff block ends (negative: past it)
    ahead: float  # blocks to the landing block's centre (negative: past it)
    speed: float  # forward speed along the line
    up_speed: float  # vertical speed (positive: going up)
    side_speed: float = 0.0  # sideways speed, either way (after a 90 degree turn)
    behind: float = 0.0  # blocks left behind the bot before the takeoff block ends


def leave(p: tuple[float, float], u: tuple[float, float], box: Platform) -> float:
    """How far along u the point p can go before it leaves box."""
    return min(
        ((hi if d > 0 else lo) - c) / d
        for c, d, lo, hi in (
            (p[0], u[0], box.min_x, box.max_x),
            (p[1], u[1], box.min_z, box.max_z),
        )
        if abs(d) > 1e-9
    )


def enter(p: tuple[float, float], u: tuple[float, float], box: Platform) -> float:
    """How far along u the point p must go before it is over box."""
    return max(
        ((lo if d > 0 else hi) - c) / d
        for c, d, lo, hi in (
            (p[0], u[0], box.min_x, box.max_x),
            (p[1], u[1], box.min_z, box.max_z),
        )
        if abs(d) > 1e-9
    )


def aim(
    start: tuple[float, float, float], target: Platform, near: float | None
) -> float:
    """Yaw toward the landing block: its centre, or (near = margin in blocks)
    the closest point that is still `near` inside its edges, as a player
    aims for the near part of a far block."""
    if near is None:
        return facing(start, target)
    x = min(max(start[0], target.min_x + near), target.max_x - near)
    z = min(max(start[2], target.min_z + near), target.max_z - near)
    return degrees(atan2(-(x - start[0]), z - start[2]))


def measure(frame: Frame, takeoff: Platform, landing: Platform) -> Seen:
    (x, y, z), (vx, vy, vz) = frame["position"], frame["velocity"]
    (ax, _, az), (bx, _, bz) = center(takeoff), center(landing)
    length = hypot(bx - ax, bz - az)
    u = ((bx - ax) / length, (bz - az) / length)
    to_edge = leave((x, z), u, takeoff)
    return Seen(
        on_ground=float(frame["on_ground"]),
        gap=enter((x, z), u, landing) - to_edge,
        rise=landing.top_y - y,
        to_edge=to_edge,
        ahead=(bx - x) * u[0] + (bz - z) * u[1],
        speed=vx * u[0] + vz * u[1],
        up_speed=vy,
        side_speed=abs(vx * u[1] - vz * u[0]),
        behind=leave((x, z), (-u[0], -u[1]), takeoff),
    )


class ParkourEnv(gym.Env[Observation, np.int64]):
    def __init__(self, courses: list[list[Platform]], simulator: str) -> None:
        """courses: each a list of blocks in landing order.
        simulator: "1", "2" or "3" for a map, a platforms CSV path, or "live"."""
        self.courses = courses
        self.step_ticks = 2  # game ticks per step: 2, or 1 for finer timing
        self.aim_near: float | None = None  # None: look at the landing centre
        self.observation_space = spaces.Box(
            -np.inf, np.inf, (len(Seen._fields),), np.float32
        )
        self.action_space = spaces.Discrete(len(BUTTONS))
        command = (
            ["node", "src/minecraft.ts"]
            if simulator == "live"
            else ["node", "src/offline.ts", simulator]
        )
        self.bot = subprocess.Popen(
            command, cwd=ROOT, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
        )
        self.course: list[Platform] = courses[0]
        self.jump, self.ticks = 1, 0
        self.frame: Frame = {
            "position": (0, 0, 0),
            "velocity": (0, 0, 0),
            "on_ground": True,
        }

    def send(self, message: dict[str, object]) -> object:
        if self.bot.stdin is None or self.bot.stdout is None:
            raise RuntimeError("The simulator pipes are closed")
        return request(self.bot.stdin, self.bot.stdout, message)

    def seen(self) -> Seen:
        return measure(self.frame, self.course[self.jump - 1], self.course[self.jump])

    def observe(self) -> Observation:
        return np.array(self.seen(), dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        """options: {"course": index, "jump": first jump, from rest}."""
        super().reset(seed=seed)
        options = options or {}
        random_course = int(self.np_random.integers(len(self.courses)))
        self.course = self.courses[int(options.get("course", random_course))]
        self.jump, self.ticks = int(options.get("jump", 1)), 0
        start = center(self.course[self.jump - 1])
        yaw = facing(start, self.course[self.jump])
        self.frame = decode_frame(
            self.send({"op": "reset", "start": start, "yaw": yaw})
        )
        return self.observe(), {"jump": self.jump}

    def step(
        self, action: np.int64 | int
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        landing = self.course[self.jump]
        message: dict[str, object] = {
            "op": "step",
            "action": BUTTONS[int(action)],
            "ticks": self.step_ticks,
        }
        # Look at the landing block before each grounded step.
        if self.frame["on_ground"]:
            message["yaw"] = aim(self.frame["position"], landing, self.aim_near)
        ticks = [decode_frame(t) for t in array_items(self.send(message))]
        # Keep the last tick: that is where the simulator really is. A landing
        # on tick 1 still counts, even if a held jump takes off again on tick 2.
        self.frame = ticks[-1]
        self.ticks += len(ticks)
        landed = any(is_landing(t, landing) for t in ticks)
        fell = not landed and is_fall(self.frame, landing)
        time_cost = STEP_PENALTY * len(ticks) / 2  # -1 per two ticks
        reward = time_cost + LAND_REWARD * landed + FALL_REWARD * fell
        info = {"jump": self.jump, "landed": landed, "fell": fell}
        if landed:
            self.jump, self.ticks = self.jump + 1, 0
        finished = landed and self.jump == len(self.course)
        if finished:
            self.jump -= 1  # keep observing the last jump
        truncated = self.ticks >= 2 * MAX_STEPS  # 50 two-tick steps per jump
        return self.observe(), reward, fell or finished, truncated and not fell, info

    def close(self) -> None:
        if self.bot.stdin is not None:
            with suppress(BrokenPipeError):
                self.bot.stdin.close()
        try:
            self.bot.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.bot.kill()
            self.bot.wait()
        if self.bot.stdout is not None:
            self.bot.stdout.close()


def practice_env(
    courses: int, seed: int, folder: Path, jumps: int = 8, mix: str = "balanced"
) -> ParkourEnv:
    """Generate `courses` random practice courses, spaced 500 blocks apart.

    mix "uniform" rebuilds the courses of results made before the balanced mix.
    """
    rng = Random(seed)
    pool = [practice_course(rng, jumps, x=500 * n, mix=mix) for n in range(courses)]
    # The simulator runs from the repo root, so give it the full path.
    path = (folder / "practice-platforms.csv").resolve()
    write_platforms(path, [block for course in pool for block in course])
    return ParkourEnv(pool, str(path))


def map_env(map_number: str, live: bool = False) -> ParkourEnv:
    """One course: the whole map, in landing order."""
    course = load_platforms(DATA / f"map{map_number}-platforms.csv")
    return ParkourEnv([course], "live" if live else map_number)
