# scikit-learn ships no type stubs:
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Fitted Q Iteration with Extra-Trees (Ernst, Geurts & Wehenkel 2005) over jump plans.

A middle ground between the plan Q-table and DQN: the trees read the raw
measurements, like the networks, but choose their own bins, like a table
that learns where to cut. Same practice courses, same 150 plans.

1. collect: play practice runs with the plan Q-table's own exploring
   learner (it tries every plan) and keep every jump as
   (what the bot saw, plan, reward, what it saw next, run over?).
2. fit: Q_0 = 0; Q_k+1 = trees fitted to reward + gamma * max_plan Q_k(next).
3. score on fresh practice courses and Map 1, like the other learners.

uv run --group deep python -m parkour.jumpgym.fqi --runs 60000 --seed 17 --out runs/fqi-17
"""

import argparse
import json
import pickle
import tempfile
from pathlib import Path
from random import Random

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import ExtraTreesRegressor  # pyright: ignore[reportMissingTypeStubs]

from .deep import score_map, score_practice
from .env import Observation, Seen, practice_env
from .plan_learn import GAMMA, Table, choose, learn, row
from .plans import PLANS, PlanEnv

Array = NDArray[np.float32]
PLAN_FEATURES = np.array(
    [
        (p.runup, p.pace == "run", p.takeoff, ("go", "stop", "brake").index(p.air))
        for p in PLANS
    ],
    dtype=np.float32,
)
REWARD_SCALE = 0.01


def collect(runs: int, seed: int) -> dict[str, Array]:
    rng, table = Random(seed), Table()
    seen, plans, rewards, after, ends = [], [], [], [], []
    with tempfile.TemporaryDirectory() as folder:
        env = PlanEnv(practice_env(2000, seed, Path(folder)))
        courses = env.parkour.courses
        try:
            for _ in range(runs):
                course = rng.randrange(len(courses))
                last = len(courses[course]) - 1
                obs, _ = env.reset(
                    options={"course": course, "jump": rng.randint(1, max(last - 1, 1))}
                )
                while True:
                    r = row(Seen(*map(float, obs)))
                    plan = choose(table, r, rng, explore=True)
                    nxt, reward, terminated, truncated, info = env.step(plan)
                    learn(
                        table,
                        r,
                        plan,
                        reward,
                        None if terminated else row(Seen(*map(float, nxt))),
                    )
                    seen.append(obs)
                    plans.append(plan)
                    rewards.append(reward * REWARD_SCALE)
                    after.append(nxt)
                    ends.append(terminated)
                    obs = nxt
                    if (
                        terminated
                        or truncated
                        or (info["landed"] and info["jump"] == last - 1)
                    ):
                        break
        finally:
            env.close()
    return {
        "seen": np.array(seen, dtype=np.float32),
        "plan": np.array(plans, dtype=np.float32),  # small ints
        "reward": np.array(rewards, dtype=np.float32),
        "after": np.array(after, dtype=np.float32),
        "end": np.array(ends, dtype=np.float32),
    }


def features(seen: Array, plans: NDArray[np.int64]) -> Array:
    return np.hstack([seen, PLAN_FEATURES[plans]])


def best_value(model: ExtraTreesRegressor | None, seen: Array) -> Array:
    """max over plans of Q(seen, plan), in chunks to bound memory."""
    if model is None:
        return np.zeros(len(seen), dtype=np.float32)
    out = np.empty(len(seen), dtype=np.float32)
    every = np.arange(len(PLANS))
    for start in range(0, len(seen), 4000):
        part = seen[start : start + 4000]
        x = features(np.repeat(part, len(PLANS), axis=0), np.tile(every, len(part)))
        out[start : start + len(part)] = (
            model.predict(x).reshape(len(part), -1).max(axis=1)
        )
    return out


def fit(data: dict[str, Array], iterations: int, seed: int) -> ExtraTreesRegressor:
    x = features(data["seen"], data["plan"].astype(np.int64))
    model: ExtraTreesRegressor | None = None
    for k in range(iterations):
        target = data["reward"] + GAMMA * (1 - data["end"]) * best_value(
            model, data["after"]
        )
        model = ExtraTreesRegressor(
            n_estimators=30, min_samples_leaf=5, n_jobs=4, random_state=seed
        )
        model.fit(x, target)
        print(
            json.dumps({"iteration": k + 1, "mean_target": float(target.mean())}),
            flush=True,
        )
    assert model is not None
    return model


def greedy(model: ExtraTreesRegressor):  # noqa: ANN201
    every = np.arange(len(PLANS))

    def act(obs: Observation) -> int:
        x = features(np.repeat(obs[None], len(PLANS), axis=0), every)
        return int(np.argmax(model.predict(x)))

    return act


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=60_000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--out", type=Path, default=Path("fqi-run"))
    options = parser.parse_args()
    out: Path = options.out
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "data.npz"
    if saved.exists():
        data = dict(np.load(saved))
    else:
        data = collect(options.runs, options.seed)
        np.savez_compressed(saved, allow_pickle=False, **data)
    print(json.dumps({"jumps": len(data["plan"])}), flush=True)
    model = fit(data, options.iterations, options.seed)
    (out / "model.pkl").write_bytes(pickle.dumps(model))
    act = greedy(model)
    scores = {
        "held_out": score_practice(act, "plans"),
        "map1": score_map("1", act, "plans"),
    }
    scores["map1"].pop("solo_landed")
    (out / "eval-1.json").write_text(json.dumps(scores, indent=1))
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
