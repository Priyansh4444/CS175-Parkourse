"""DQN over plans, scored on held-out practice at fixed step counts.

No copy is picked on Map 1: each point is the model as it is at that step,
so the curve can be put next to the plan table's (results/parallel.py).

uv run --group deep python -m experiments.e05_parallel_table.dqn_curve --seed 17 --out runs/dqn-curve-17
"""

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from parkour.jumpgym.deep import score_practice
from parkour.jumpgym.deep_train import greedy, make_env, settings

AT = (25_000, 50_000, 100_000, 200_000, 300_000, 600_000)


class Curve(BaseCallback):
    def __init__(self, out: Path) -> None:
        super().__init__()
        self.out, self.history, self.next = out, list[dict[str, Any]](), 0

    def _on_step(self) -> bool:
        if self.next < len(AT) and self.num_timesteps >= AT[self.next]:
            self.next += 1
            norm = self.model.get_vec_normalize_env()
            assert norm is not None
            score = score_practice(greedy(self.model, norm), "plans")
            self.history.append({"steps": self.num_timesteps} | score)
            print(json.dumps(self.history[-1]), flush=True)
            (self.out / "curve.json").write_text(json.dumps(self.history))
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    o = parser.parse_args()
    o.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        vec = SubprocVecEnv(
            [lambda: make_env("plans", o.seed, folder) for _ in range(o.envs)]
        )
        vec.seed(o.seed)
        norm = VecNormalize(vec, norm_obs=True, norm_reward=False, gamma=0.99)
        model = DQN("MlpPolicy", norm, seed=o.seed, **settings("dqn", "plans"))
        try:
            model.learn(AT[-1], callback=Curve(o.out))  # pyright: ignore[reportUnknownMemberType]
        finally:
            norm.close()


if __name__ == "__main__":
    main()
