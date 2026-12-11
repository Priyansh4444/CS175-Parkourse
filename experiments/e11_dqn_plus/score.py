# Stable-Baselines3 internals are untyped here:
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Compare the e11 DQN variants on validation, then score picked copies once.

summary: per variant, the mean of the last 3 validation checks (seed 999) for
each seed, the way the slides score plateaus, and each seed's best checkpoint.

final: score the given checkpoints once on fresh courses (seed 5151) and on
Maps 1-3 with the live protocol (restart on the next block after a miss).

uv run --group deep python -m experiments.e11_dqn_plus.score summary RUNS
uv run --group deep python -m experiments.e11_dqn_plus.score final OUT.json RUNS/double-17/step-500k ...
"""

import json
import sys
import tempfile
from pathlib import Path
from statistics import mean
from typing import Any

import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from parkour.jumpgym.deep import Act, score_practice
from parkour.jumpgym.deep_train import greedy, make_env
from parkour.jumpgym.env import map_env
from parkour.jumpgym.plans import PlanEnv

torch.set_num_threads(1)


def summary(runs: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for run in sorted(p for p in runs.iterdir() if (p / "curve.json").exists()):
        variant, seed = run.name.rsplit("-", 1)
        curve = json.loads((run / "curve.json").read_text())
        chains = [c["chain"] for c in curve]
        best = max(curve, key=lambda c: c["chain"])
        out.setdefault(variant, {})[seed] = {
            "checks": chains,
            "last3": round(mean(chains[-3:]), 1),
            "best": best["chain"],
            "best_step": f"step-{best['steps'] // 1000}k",
        }
    for v in out.values():
        seeds = [s for k, s in v.items() if k.isdigit()]
        v["mean_last3"] = round(mean(s["last3"] for s in seeds), 1)
    return out


def maps(act: Act) -> dict[str, Any]:
    out = {}
    for m in ("1", "2", "3"):
        env = PlanEnv(map_env(m))
        n = len(env.parkour.courses[0]) - 1
        obs, _ = env.reset(options={"jump": 1})
        misses, j = [], 1
        while j <= n:
            obs, _, term, _, info = env.step(act(obs))
            if not info["landed"]:
                misses.append(j)
            j += 1
            if j <= n and (not info["landed"] or term):
                obs, _ = env.reset(options={"jump": j})
        env.close()
        out[f"map{m}"] = {"jumps": n, "landed": n - len(misses), "misses": misses}
    return out


def final(dest: Path, checkpoints: list[Path]) -> None:
    folder = tempfile.mkdtemp()
    out = {}
    for ck in checkpoints:
        norm = VecNormalize.load(
            str(ck / "normalize.pkl"),
            DummyVecEnv([lambda: make_env("plans", 0, folder)]),
        )
        norm.training = False
        algo = PPO if ck.parent.name.startswith("ppo") else DQN
        act = greedy(algo.load(ck / "model.zip"), norm)
        name = f"{ck.parent.name}/{ck.name}"
        out[name] = {"fresh_5151": score_practice(act, "plans", seed=5151)} | maps(act)
        print(name, json.dumps(out[name]), flush=True)
    dest.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        print(json.dumps(summary(Path(sys.argv[2])), indent=1))
    else:
        final(Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]])
