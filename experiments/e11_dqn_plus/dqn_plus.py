# Stable-Baselines3 and torch internals are untyped here:
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false
"""Can DQN over the 150 plans do better? Standard extensions, scored the usual way.

Variants (each from the same settings as e04's DQN, simulator only):
- base: the e04 settings, trained the same way.
- double: Double DQN (van Hasselt et al., 2016): the online net picks the next
  plan, the target net scores it, which curbs over-optimistic values.
- nstep: 3-step returns, so a set-up that ruins the next jump is felt sooner.
- double-nstep: both.
- ppo: PPO (Schulman et al., 2017) over the same plans with e04's PPO settings,
  trained and checked exactly like the DQN variants (run it with --envs 4, as e04 did).

At 25k and 50k steps, then every 100k, the greedy policy is scored on the 150 validation courses
(seed 999) and the model is saved, so a copy can be picked on validation and
then scored once on fresh courses (seed 5151).

uv run --group deep python -m experiments.e11_dqn_plus.dqn_plus --variant double --seed 17 --out runs/dqn-plus/double-17
"""

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from parkour.jumpgym.deep import score_practice
from parkour.jumpgym.deep_train import greedy, make_env, settings

STEPS = 600_000
CHECKS = (25_000, 50_000, *range(100_000, STEPS + 1, 100_000))


class DoubleDQN(DQN):
    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        assert self.replay_buffer is not None
        for _ in range(gradient_steps):
            data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = data.discounts if data.discounts is not None else self.gamma
            with torch.no_grad():
                pick = self.q_net(data.next_observations).argmax(dim=1, keepdim=True)
                nxt = torch.gather(self.q_net_target(data.next_observations), 1, pick)
                target = data.rewards + (1 - data.dones) * discounts * nxt
            current = torch.gather(
                self.q_net(data.observations), 1, data.actions.long()
            )
            loss = F.smooth_l1_loss(current, target)
            losses.append(loss.item())
            self.policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record("train/loss", np.mean(losses))


class Checkpoints(BaseCallback):
    def __init__(self, out: Path) -> None:
        super().__init__()
        self.out, self.history, self.left = out, list[dict[str, Any]](), list(CHECKS)

    def _on_step(self) -> bool:
        if self.left and self.num_timesteps >= self.left[0]:
            self.left.pop(0)
            norm = self.model.get_vec_normalize_env()
            assert norm is not None
            score = score_practice(greedy(self.model, norm), "plans")
            step = self.out / f"step-{self.num_timesteps // 1000}k"
            step.mkdir(exist_ok=True)
            self.model.save(step / "model.zip")
            norm.save(str(step / "normalize.pkl"))
            self.history.append({"steps": self.num_timesteps} | score)
            print(json.dumps(self.history[-1]), flush=True)
            (self.out / "curve.json").write_text(json.dumps(self.history))
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--variant", choices=("base", "double", "nstep", "double-nstep", "ppo")
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--envs", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    o = parser.parse_args()
    o.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    kwargs = settings("ppo" if o.variant == "ppo" else "dqn", "plans")
    if "nstep" in o.variant:
        kwargs["n_steps"] = 3
    algo = PPO if o.variant == "ppo" else DoubleDQN if "double" in o.variant else DQN
    with tempfile.TemporaryDirectory() as folder:
        vec = SubprocVecEnv(
            [lambda: make_env("plans", o.seed, folder) for _ in range(o.envs)]
        )
        vec.seed(o.seed)
        norm = VecNormalize(vec, norm_obs=True, norm_reward=False, gamma=0.99)
        model = algo("MlpPolicy", norm, seed=o.seed, **kwargs)
        try:
            model.learn(STEPS, callback=Checkpoints(o.out))
        finally:
            norm.close()


if __name__ == "__main__":
    main()
