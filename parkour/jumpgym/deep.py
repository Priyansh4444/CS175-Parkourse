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
from typing import Any

import gymnasium as gym
import numpy as np

from .env import Observation, ParkourEnv, map_env, practice_env
from .plans import PlanEnv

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


def streak(env: ParkourEnv | PlanEnv, act: Act, jump: int, solo: bool) -> int:
    """Jumps landed in a row from standing on `jump` (one try when solo)."""
    return streak_on(env, act, 0, jump, solo)


def score_map(map_number: str, act: Act, level: str) -> dict[str, object]:
    """Route, solo and streak scores for one map, like plan_learn.score_map."""
    base = map_env(map_number)
    env = PlanEnv(base) if level == "plans" else base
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
        env = PlanEnv(base) if level == "plans" else base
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
