"""Gymnasium wrapper for the Parkourse JSON-lines Minecraft controller."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import replace
from math import cos, radians, sin
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .courses import DATA, center, course_for_jump, facing, load_platforms
from .q_learning import ACTIONS as BASE_ACTIONS
from .rewards import MAX_STEPS, Frame, Platform, distance_to, is_landing
from .train import _step_tick, open_bot, reset_course  # pyright: ignore[reportPrivateUsage]

ACTIONS = (*BASE_ACTIONS, "left", "right", "run_left")


def encode_observation(
    frame: Frame,
    platforms: Sequence[Platform],
    index: int,
    yaw: float,
    steps: int,
    budget: int,
) -> np.ndarray:
    """24 features shared by PPO and behavior cloning; index is target platform."""
    x, y, z = frame["position"]
    vx, vy, vz = frame["velocity"]
    source, target = platforms[index - 1], platforms[index]
    tx, ty, tz = center(target)
    a = radians(yaw)

    # Minecraft yaw zero faces +Z; right is -X at yaw zero.
    def local(dx: float, dz: float) -> tuple[float, float]:
        return -dx * cos(a) - dz * sin(a), -dx * sin(a) + dz * cos(a)

    lateral, forward = local(tx - x, tz - z)
    vl, vf = local(vx, vz)
    next_features = [0.0] * 8
    if index + 1 < len(platforms):
        nxt = platforms[index + 1]
        nx, ny, nz = center(nxt)
        nl, nf = local(nx - tx, nz - tz)
        turn = radians(facing((tx, ty, tz), nxt) - yaw)
        next_features = [
            nl,
            ny - ty,
            nf,
            nxt.max_x - nxt.min_x,
            nxt.max_z - nxt.min_z,
            1.0,
            sin(turn),
            cos(turn),
        ]
    return np.asarray(
        [
            lateral,
            ty - y,
            forward,
            vl,
            vy,
            vf,
            float(frame["on_ground"]),
            target.max_x - target.min_x,
            target.max_z - target.min_z,
            sin(a),
            cos(a),
            x - source.min_x,
            source.max_x - x,
            z - source.min_z,
            source.max_z - z,
            *next_features,
            max(0.0, 1.0 - steps / budget),
        ],
        dtype=np.float32,
    )


class ParkourEnv(gym.Env):
    """One map; fixed jump, random single jumps, or uninterrupted full course.

    Automatic heading selects the next platform in CSV order. The policy learns
    movement and jump timing, not routing or camera control. One action lasts
    up to two physics ticks, stopping immediately on a landing or fall.
    """

    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": []}  # pyright: ignore[reportIncompatibleVariableOverride]

    def __init__(
        self,
        map_number: str = "1",
        *,
        mode: str = "single",
        jump: int = 1,
        live: bool = False,
        max_steps_per_jump: int = MAX_STEPS,
        progress_weight: float = 0.02,
        sequence_length: int = 2,
        start_jitter: float = 0.0,
        max_start_speed: float = 0.0,
        random_start_prob: float = 0.5,
        prefix_prob: float = 0.5,
        start_jump: int = 15,
        end_jump: int = 20,
        focus_prob: float = 0.5,
        course_prob: float = 0.3,
        timeout_penalty: float = 10.0,
        demo_start_prob: float = 0.0,
        center_heading: bool = False,
    ) -> None:
        super().__init__()
        self.map_number = str(map_number)
        if self.map_number not in {"1", "2", "3"}:
            raise ValueError("map_number must be 1, 2 or 3")
        if mode not in {"single", "random", "sequence", "course", "mixed", "section"}:
            raise ValueError(
                "mode must be single, random, sequence, course, mixed or section"
            )
        self.platforms = load_platforms(DATA / f"map{self.map_number}-platforms.csv")
        self.total_jumps = len(self.platforms) - 1
        if not 1 <= jump <= self.total_jumps:
            raise ValueError(f"jump must be between 1 and {self.total_jumps}")
        if max_steps_per_jump < 1:
            raise ValueError("max_steps_per_jump must be positive")
        if not 1 <= sequence_length <= self.total_jumps:
            raise ValueError("Invalid sequence length")
        if start_jitter < 0 or max_start_speed < 0:
            raise ValueError("Start jitter and speed must be nonnegative")
        if not 0 <= random_start_prob <= 1 or not 0 <= prefix_prob <= 1:
            raise ValueError("Probabilities must be in [0, 1]")
        if live and (start_jitter or max_start_speed):
            raise ValueError("Randomized starts are offline-only")
        if (
            mode in ("mixed", "section")
            and not 1 <= start_jump <= end_jump <= self.total_jumps
        ):
            raise ValueError("Invalid section bounds")
        if not (
            0 <= focus_prob <= 1
            and 0 <= course_prob <= 1
            and focus_prob + course_prob <= 1
        ):
            raise ValueError("Invalid mixture probabilities")
        self.start_jump, self.end_jump = start_jump, end_jump
        self.focus_prob, self.course_prob = focus_prob, course_prob
        if not 0 <= demo_start_prob <= 1 or timeout_penalty < 0:
            raise ValueError("Invalid demonstration probability or timeout penalty")
        if live and demo_start_prob:
            raise ValueError("Demonstration starts are offline-only")
        self.timeout_penalty = timeout_penalty
        self.demo_start_prob = demo_start_prob
        self.center_heading = center_heading
        self.demo_starts: dict[
            int, tuple[tuple[float, float, float], tuple[float, float, float]]
        ] = {}
        if demo_start_prob:
            with (DATA / f"map{self.map_number}-demonstration.csv").open(
                newline="", encoding="utf8"
            ) as source:
                for row in csv.DictReader(source):
                    if row["step"] != "0" or row["on_ground"] != "1":
                        continue
                    index = int(row["platform"]) + 1
                    if not 1 <= index <= self.total_jumps:
                        continue
                    pos = (float(row["x"]), float(row["y"]), float(row["z"]))
                    vel = (float(row["vx"]), float(row["vy"]), float(row["vz"]))
                    if is_landing(
                        {"position": pos, "velocity": vel, "on_ground": True},
                        self.platforms[index - 1],
                    ):
                        self.demo_starts[index] = (pos, vel)
            if not self.demo_starts:
                raise ValueError("No valid grounded demonstration starts")
        self._episode_kind = mode
        self._last_action = ""
        self.sequence_length = sequence_length
        self.start_jitter = start_jitter
        self.max_start_speed = max_start_speed
        self.random_start_prob = random_start_prob
        self.prefix_prob = prefix_prob
        self._goal = 1
        self._initial_position = (0.0, 0.0, 0.0)
        self._initial_velocity = (0.0, 0.0, 0.0)
        self.mode, self.jump, self.live = mode, jump, live
        self.max_steps_per_jump = max_steps_per_jump
        self.progress_weight = float(progress_weight)
        # Preserve the original Q-learning action order for comparison.
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(-np.inf, np.inf, (24,), np.float32)
        self._stack = ExitStack()
        self._pipes = None
        self._frame: Frame | None = None
        self._done = True
        self._closed = False
        self._target_index = 1
        self._yaw = 0.0
        self._jump_steps = self._steps = self._completed = 0
        self._start_jump = 1

    @property
    def target(self) -> Platform:
        return self.platforms[self._target_index]

    def _observation(self) -> np.ndarray:
        assert self._frame is not None
        return encode_observation(
            self._frame,
            self.platforms,
            self._target_index,
            self._yaw,
            self._jump_steps,
            self.max_steps_per_jump,
        )

    def _info(self, outcome: str = "running") -> dict[str, Any]:
        goal = self._goal
        return {
            "map": self.map_number,
            "mode": self.mode,
            "episode_kind": self._episode_kind,
            "start_jump": self._start_jump,
            "target_jump": self._target_index,
            "jumps_completed": self._completed,
            "jumps_required": goal,
            "steps": self._steps,
            "outcome": outcome,
            "is_success": outcome == "success",
            "failed_jump": self._target_index
            if outcome in ("fell", "timeout")
            else None,
            "initial_x": self._initial_position[0],
            "initial_y": self._initial_position[1],
            "initial_z": self._initial_position[2],
            "initial_vx": self._initial_velocity[0],
            "initial_vy": self._initial_velocity[1],
            "initial_vz": self._initial_velocity[2],
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if self._closed:
            raise RuntimeError("Environment is closed")
        if self._pipes is None:
            self._pipes = self._stack.enter_context(
                open_bot(self.map_number, self.live)
            )
        self._episode_kind = self.mode
        if self.mode == "mixed":
            draw = self.np_random.random()
            self._episode_kind = (
                "section"
                if draw < self.focus_prob
                else "course"
                if draw < self.focus_prob + self.course_prob
                else "sequence"
            )
        kind = self._episode_kind
        if kind == "section":
            index = self.start_jump
        elif kind == "course":
            index = 1
        elif kind == "sequence":
            last_start = self.total_jumps - self.sequence_length + 1
            index = (
                1
                if self.np_random.random() < self.prefix_prob
                else int(self.np_random.integers(1, last_start + 1))
            )
        elif kind == "random":
            index = int(self.np_random.integers(1, self.total_jumps + 1))
        else:
            index = self.jump
        if options and "jump" in options:
            index = int(options["jump"])
            if kind == "section" and index != self.start_jump:
                raise ValueError("Section episodes must start at start_jump")
            if kind == "course" and index != 1:
                raise ValueError("Full-course episodes must start at jump 1")
        self._goal = (
            self.total_jumps
            if kind == "course"
            else self.sequence_length
            if kind == "sequence"
            else self.end_jump - self.start_jump + 1
            if kind == "section"
            else 1
        )
        if not 1 <= index <= self.total_jumps - self._goal + 1:
            raise ValueError("Starting jump does not fit episode length")
        course = course_for_jump(self.map_number, index)
        # Sample recorded grounded arrivals for non-course episodes only.
        if (
            kind != "course"
            and index in self.demo_starts
            and self.np_random.random() < self.demo_start_prob
        ):
            start, velocity = self.demo_starts[index]
            course = replace(
                course, start=start, velocity=velocity, yaw=facing(start, course.target)
            )
        # Keep some exact standing starts; perturb others within support bounds.
        elif (
            not (self.mode == "mixed" and kind == "course")
            and (self.start_jitter or self.max_start_speed)
            and self.np_random.random() < self.random_start_prob
        ):
            platform = self.platforms[index - 1]
            x, y, z = course.start
            mx = min(
                self.start_jitter,
                max(0.0, (platform.max_x - platform.min_x) / 2 - 0.31),
            )
            mz = min(
                self.start_jitter,
                max(0.0, (platform.max_z - platform.min_z) / 2 - 0.31),
            )
            start = (
                x + float(self.np_random.uniform(-mx, mx)),
                y,
                z + float(self.np_random.uniform(-mz, mz)),
            )
            angle = float(self.np_random.uniform(-np.pi, np.pi))
            speed = float(self.np_random.uniform(0, self.max_start_speed))
            velocity = (speed * cos(angle), 0.0, speed * sin(angle))
            course = replace(
                course, start=start, yaw=facing(start, course.target), velocity=velocity
            )

        self._target_index = self._start_jump = index
        self._yaw = (
            facing(center(self.platforms[index - 1]), course.target)
            if self.center_heading
            else course.yaw
        )
        course = replace(course, yaw=self._yaw)
        self._frame = reset_course(*self._pipes, course)
        self._initial_position = self._frame["position"]
        self._initial_velocity = self._frame["velocity"]
        self._jump_steps = self._steps = self._completed = 0
        self._done = False
        return self._observation(), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._done or self._frame is None or self._pipes is None:
            raise RuntimeError("Call reset() before step()")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        self._last_action = str(ACTIONS[int(action)])
        previous = self._frame
        action_yaw = self._yaw
        action_target = self._target_index
        target = self.target
        self._steps += 1
        self._jump_steps += 1
        landed = fell = False
        # Do not classify standing below a raised target as a fall. A fall
        # occurs once below both takeoff and target surfaces by one block.
        fall_y = min(self.platforms[self._target_index - 1].top_y, target.top_y) - 1.0
        for tick in range(2):
            self._frame = _step_tick(
                *self._pipes,
                ACTIONS[int(action)],  # pyright: ignore[reportArgumentType]
                self._yaw if tick == 0 else None,
            )
            landed = is_landing(self._frame, target)
            fell = self._frame["position"][1] < fall_y
            if landed or fell:
                break
        reward = -0.005 + self.progress_weight * (
            distance_to(previous, target) - distance_to(self._frame, target)
        )
        terminated = truncated = False
        result = "running"
        if landed:
            self._completed += 1
            reward += 10.0
            if self._completed >= self._goal:
                reward += 50.0 if self._episode_kind == "course" else 0.0
                terminated, result = True, "success"
            else:
                self._target_index += 1
                self._yaw = facing(
                    center(self.platforms[self._target_index - 1])
                    if self.center_heading
                    else self._frame["position"],
                    self.target,
                )
                self._jump_steps = 0
        elif fell:
            reward -= 10.0
            terminated, result = True, "fell"
        elif self._jump_steps >= self.max_steps_per_jump:
            reward -= self.timeout_penalty
            truncated, result = True, "timeout"
        self._done = terminated or truncated
        info = self._info(result)
        info.update(
            action=self._last_action,
            action_target=action_target,
            landed=landed,
            jump_steps=self._jump_steps,
            x=self._frame["position"][0],
            y=self._frame["position"][1],
            z=self._frame["position"][2],
            vx=self._frame["velocity"][0],
            vy=self._frame["velocity"][1],
            vz=self._frame["velocity"][2],
            on_ground=self._frame["on_ground"],
            yaw=action_yaw,
            next_yaw=self._yaw,
        )
        return self._observation(), float(reward), terminated, truncated, info

    def close(self) -> None:
        if not self._closed:
            self._closed = self._done = True
            self._pipes = None
            self._stack.close()
