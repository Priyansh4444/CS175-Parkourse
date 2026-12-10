"""Train DQN or PPO (Stable-Baselines3) on practice courses; Map 1 picks the saved copy.

uv run --group deep python -m parkour.jumpgym.deep_train --algo dqn --level plans \\
    --steps 200000 --seed 17 --out runs/dqn-plans-17
uv run --group deep python -m parkour.jumpgym.deep_train --test runs/dqn-plans-17

Settings follow the rl-baselines3-zoo defaults for small discrete tasks
(see docs/research/papers.md), with gamma 0.9 for plans (as the table)
and 0.99 for buttons (a jump takes ~20 button steps).
"""

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
    VecNormalize,
)

from .deep import (
    Act,
    JumpStart,
    Practice,
    Shape,
    level_env,
    score_map,
    score_practice,
)
from .env import Observation, practice_env
from .plan_learn import load

REWARD_SCALE = 0.01  # +-100 becomes +-1, which networks learn more easily
ALGOS = {"dqn": DQN, "ppo": PPO}


def settings(algo: str, level: str) -> dict[str, Any]:
    gamma = 0.99 if level == "buttons" else 0.9
    if algo == "dqn":
        return {
            "learning_rate": 1e-3,
            "buffer_size": 100_000,
            "learning_starts": 1000,
            "batch_size": 64,
            "gamma": gamma,
            "train_freq": 4,
            "gradient_steps": 1,
            "target_update_interval": 1000,
            "exploration_fraction": 0.3,
            "exploration_final_eps": 0.04,
            "policy_kwargs": {"net_arch": [256, 256]},
        }
    return {
        "learning_rate": 3e-4,
        "n_steps": 512 if level == "buttons" else 128,
        "batch_size": 256,
        "n_epochs": 10,
        "gamma": gamma,
        "gae_lambda": 0.9,
        "clip_range": 0.2,
        "ent_coef": 0.01,
        "policy_kwargs": {"net_arch": [256, 256]},
    }


def make_env(
    level: str,
    seed: int,
    folder: str,
    shape: bool = False,
    guide: Path | None = None,
) -> gym.Env[Observation, np.int64]:
    # Each process writes its own course file: a shared one could be read
    # by one simulator while another process rewrites it.
    base = practice_env(2000, seed, Path(tempfile.mkdtemp(dir=folder)))
    env: gym.Env[Observation, np.int64] = Practice(level_env(base, level))
    if guide is not None:
        env = JumpStart(env, load(guide))
    if shape:
        env = Shape(env, settings("ppo", level)["gamma"])
    return Monitor(gym.wrappers.TransformReward(env, lambda r: float(r) * REWARD_SCALE))


def greedy(model: BaseAlgorithm, norm: VecNormalize) -> Act:
    def act(obs: Observation) -> int:
        action, _ = model.predict(norm.normalize_obs(obs[None]), deterministic=True)
        return int(action[0])

    return act


class Validate(BaseCallback):
    """Every `every` steps, and once after the last update, score Map 1
    streaks; keep the best model."""

    def __init__(self, level: str, out: Path, every: int) -> None:
        super().__init__()
        self.level, self.out, self.every = level, out, every
        self.best, self.history = -1, list[dict[str, int]]()

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every < self.training_env.num_envs:
            self.check()
        return True

    def _on_training_end(self) -> None:
        self.check()

    def check(self) -> None:
        norm = self.model.get_vec_normalize_env()
        assert norm is not None
        score = int(score_map("1", greedy(self.model, norm), self.level)["streaks"])  # type: ignore[arg-type]
        self.history.append({"steps": self.num_timesteps, "validation": score})
        print(json.dumps(self.history[-1]), flush=True)
        if score > self.best:
            self.best = score
            self.model.save(self.out / "model.zip")
            norm.save(str(self.out / "normalize.pkl"))
        (self.out / "history.json").write_text(json.dumps(self.history))


def train(
    algo: str,
    level: str,
    steps: int,
    seed: int,
    out: Path,
    envs: int,
    shape: bool,
    guide: Path | None,
) -> None:
    torch.set_num_threads(1)  # small networks: the simulator is the slow part
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        vec: VecEnv = SubprocVecEnv(
            [lambda: make_env(level, seed, folder, shape, guide) for _ in range(envs)]
        )
        vec.seed(seed)
        norm = VecNormalize(vec, norm_obs=True, norm_reward=False, gamma=0.99)
        model = ALGOS[algo]("MlpPolicy", norm, seed=seed, **settings(algo, level))
        (out / "settings.json").write_text(
            json.dumps(
                {
                    "algo": algo,
                    "level": level,
                    "steps": steps,
                    "seed": seed,
                    "shape": shape,
                    "guide": str(guide) if guide else None,
                }
            )
        )
        try:
            every = 100_000 if level == "buttons" else 10_000
            model.learn(steps, callback=Validate(level, out, every))  # pyright: ignore[reportUnknownMemberType]
        finally:
            norm.close()


def test(out: Path, maps: str = "1") -> None:
    """Score the saved best model on fresh practice courses and on `maps`.
    Maps 2-3 are the test maps: score them once, at the very end."""
    meta = json.loads((out / "settings.json").read_text())
    model = ALGOS[meta["algo"]].load(out / "model.zip")  # pyright: ignore[reportUnknownMemberType]
    with tempfile.TemporaryDirectory() as folder:
        dummy = DummyVecEnv([lambda: make_env(meta["level"], 0, folder)])
        norm = VecNormalize.load(str(out / "normalize.pkl"), dummy)
        norm.training = False
        act = greedy(model, norm)
        held_out = score_practice(act, meta["level"])
        scores = [score_map(m, act, meta["level"]) for m in maps]
        norm.close()
    name = "eval.json" if maps == "123" else f"eval-{maps}.json"
    (out / name).write_text(
        json.dumps({"held_out": held_out, "maps": scores}, indent=1)
    )
    print(json.dumps(held_out))
    for s in scores:
        print(json.dumps({k: v for k, v in s.items() if k != "solo_landed"}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=tuple(ALGOS), default="dqn")
    parser.add_argument(
        "--level", choices=("plans", "aimed", "buttons"), default="plans"
    )
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("deep-run"))
    parser.add_argument(
        "--shape", action="store_true", help="potential-based shaping (buttons)"
    )
    parser.add_argument(
        "--guide", type=Path, help="plan table for Jump-Start RL (buttons)"
    )
    parser.add_argument("--test", type=Path, help="score a saved run")
    parser.add_argument(
        "--maps", default="1", help='maps for --test; "123" adds the test maps'
    )
    options = parser.parse_args()
    if options.test:
        test(options.test, options.maps)
        return
    train(
        options.algo,
        options.level,
        options.steps,
        options.seed,
        options.out,
        options.envs,
        options.shape,
        options.guide,
    )


if __name__ == "__main__":
    main()
