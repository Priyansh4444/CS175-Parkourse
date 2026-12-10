"""Deep RL baselines (DQN, PPO) on the same practice courses and maps.

Two levels of action, so deep RL can be compared with both Q-tables:

- "plans": one action = one of the 150 jump plans (plans.PlanEnv), like
  plan_learn.py. The network sees the raw measurements, not a rounded row.
- "buttons": one action = one of the 7 buttons held for 2 ticks
  (env.ParkourEnv), like train.py.

Practice episodes start standing on a random jump of a random practice
course and end at a miss, or after landing the course's second-to-last
jump (the last one is never played, as in the tables).

Scores use the same streak count as the tables: from every start on a map,
jumps landed in a row until the first miss, summed.
"""

import tempfile
from collections.abc import Callable
from pathlib import Path
from random import Random
from typing import Any

import gymnasium as gym
import numpy as np

from .env import BUTTONS, Observation, ParkourEnv, Seen, map_env, practice_env
from .plan_learn import Table, choose, row
from .plans import AIMED_PLANS, PLANS, PlanEnv, button, first_phase

Act = Callable[[Observation], int]
"""A greedy policy: the action to take for one observation."""


class Practice(gym.Wrapper[Observation, np.int64, Observation, np.int64]):
    """Random standing starts on practice courses; stop before the last jump."""

    def __init__(self, env: ParkourEnv | PlanEnv) -> None:
        super().__init__(env)
        self.parkour = env if isinstance(env, ParkourEnv) else env.parkour
        self.last = 0
        self.rng = np.random.default_rng()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        del options  # this wrapper picks its own start
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        courses = self.parkour.courses
        course = int(self.rng.integers(len(courses)))
        self.last = len(courses[course]) - 1
        jump = int(self.rng.integers(1, max(self.last - 1, 1) + 1))
        return self.env.reset(options={"course": course, "jump": jump})

    def step(
        self, action: np.int64 | int
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(np.int64(action))
        done_course = bool(info["landed"]) and info["jump"] == self.last - 1
        return obs, float(reward), terminated, truncated or done_course, info


class Shape(gym.Wrapper[Observation, np.int64, Observation, np.int64]):
    """Potential-based shaping (Ng, Harada & Russell 1999) for button learners.

    Potential = -SCALE * |blocks to the landing block's centre|. Each step adds
    gamma * potential(next) - potential(now), with potential 0 after a fall
    or the course's end. The discounted shaping then sums to minus the
    starting potential, so the best policy is unchanged (Ng et al.'s
    theorem; how fast PPO finds it can change). It only says "closer to the
    landing block is warmer".
    """

    SCALE = 10.0  # 5 blocks away = -50, half a landing's +100
    AHEAD = 4  # index of Seen.ahead

    def __init__(self, env: gym.Env[Observation, np.int64], gamma: float) -> None:
        super().__init__(env)
        self.gamma, self.potential = gamma, 0.0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        self.potential = -self.SCALE * abs(float(obs[self.AHEAD]))
        return obs, info

    def step(
        self, action: np.int64 | int
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(np.int64(action))
        after = 0.0 if terminated else -self.SCALE * abs(float(obs[self.AHEAD]))
        reward = float(reward) + self.gamma * after - self.potential
        self.potential = after
        return obs, reward, terminated, truncated, info


class JumpStart(gym.Wrapper[Observation, np.int64, Observation, np.int64]):
    """Jump-Start RL (Uchendu et al. 2023) for button learners.

    After each reset a guide (a plan table trained on practice courses)
    plays the first 0..most button steps of the jump, a random number each
    time; the learner takes over from there. Late hand-overs leave only
    the landing to learn, early ones (or none) the whole jump, so landings
    (+100) are found early. The number of steps is uniform, not shrunk on a
    schedule as in the paper. The guide's table was trained at 1-tick steps
    and here plays 2-tick steps, so it lands less often than in its own
    tests. Scores never use the guide.
    """

    def __init__(
        self, env: gym.Env[Observation, np.int64], guide: Table, most: int = 30
    ) -> None:
        """most: two-tick steps; 30 is about one whole jump."""
        super().__init__(env)
        self.guide, self.most, self.rng = guide, most, np.random.default_rng()
        self.choice_rng = Random(0)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        while True:
            obs, info = self.env.reset(seed=seed, options=options)
            seed = None
            seen = Seen(*map(float, obs))
            plan = PLANS[choose(self.guide, row(seen), self.choice_rng, explore=False)]
            phase = first_phase(plan)
            for _ in range(int(self.rng.integers(self.most + 1))):
                press, phase = button(plan, seen, phase)
                obs, _, terminated, truncated, info = self.env.step(
                    np.int64(BUTTONS.index(press))
                )
                seen = Seen(*map(float, obs))
                if info["landed"] or terminated or truncated:
                    break
            else:
                return obs, info
            if not (terminated or truncated):
                return obs, info  # the guide landed: the learner plays on


def level_env(base: ParkourEnv, level: str) -> ParkourEnv | PlanEnv:
    """buttons: the bare env; plans: 150 plans; aimed: 300 plans (aim centre/near)."""
    if level == "buttons":
        return base
    return PlanEnv(base, AIMED_PLANS if level == "aimed" else PLANS)


def streak(env: ParkourEnv | PlanEnv, act: Act, jump: int, solo: bool) -> int:
    """Jumps landed in a row from standing on `jump` (one try when solo)."""
    return streak_on(env, act, 0, jump, solo)


def score_map(map_number: str, act: Act, level: str) -> dict[str, object]:
    """Route, solo and streak scores for one map, like plan_learn.score_map."""
    base = map_env(map_number)
    env = level_env(base, level)
    try:
        n = len(base.courses[0]) - 1
        streaks = [streak(env, act, j, solo=False) for j in range(1, n + 1)]
        solos = [streak(env, act, j, solo=True) for j in range(1, n + 1)]
    finally:
        env.close()
    return {
        "map": map_number,
        "jumps": n,
        "route": streaks[0],
        "solo": sum(solos),
        "streaks": sum(streaks),
        "streak_max": n * (n + 1) // 2,
        "solo_landed": solos,
    }


def score_practice(
    act: Act, level: str, courses: int = 150, seed: int = 999
) -> dict[str, int]:
    """Fresh practice courses no learner trains on (training uses other seeds).

    chain: jumps landed in a row from each course's start, summed.
    solo: every jump tried once from standing.
    """
    with tempfile.TemporaryDirectory() as folder:
        base = practice_env(courses, seed, Path(folder))
        env = level_env(base, level)
        chain = solo = tries = 0
        try:
            for c, course in enumerate(base.courses):
                chain += streak_on(env, act, c, 1, solo=False)
                for j in range(1, len(course)):
                    solo += streak_on(env, act, c, j, solo=True)
                    tries += 1
        finally:
            env.close()
    return {"chain": chain, "solo": solo, "solo_tries": tries}


def streak_on(
    env: ParkourEnv | PlanEnv, act: Act, course: int, jump: int, solo: bool
) -> int:
    obs, _ = env.reset(seed=0, options={"course": course, "jump": jump})
    landed = 0
    while True:
        obs, _, terminated, truncated, info = env.step(act(obs))
        landed += info["landed"]
        if terminated or truncated or not info["landed"] or solo:
            return landed
