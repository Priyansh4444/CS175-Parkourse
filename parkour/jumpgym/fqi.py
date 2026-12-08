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
from .plan_learn import GAMMA, Row, Table, choose, learn, row, save, scores_of, shape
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


def rows_of(seen: Array) -> Array:
    return np.array([row(Seen(*map(float, s))) for s in seen], dtype=np.float32)


def bot_features(seen: Array, state: str) -> Array:
    """What the trees see of the bot: the "raw" measurements, or the plan
    table's rounded "row" (to tell the table's bins from its learning rule)."""
    return rows_of(seen) if state == "row" else seen


def features(bot: Array, plans: NDArray[np.int64]) -> Array:
    return np.hstack([bot, PLAN_FEATURES[plans]])


def best_value(model: ExtraTreesRegressor | None, bot: Array) -> Array:
    """max over plans of Q(bot, plan), in chunks to bound memory."""
    if model is None:
        return np.zeros(len(bot), dtype=np.float32)
    out = np.empty(len(bot), dtype=np.float32)
    every = np.arange(len(PLANS))
    for start in range(0, len(bot), 4000):
        part = bot[start : start + 4000]
        x = features(np.repeat(part, len(PLANS), axis=0), np.tile(every, len(part)))
        out[start : start + len(part)] = (
            model.predict(x).reshape(len(part), -1).max(axis=1)
        )
    return out


def fit(
    data: dict[str, Array], iterations: int, seed: int, state: str = "raw"
) -> ExtraTreesRegressor:
    x = features(bot_features(data["seen"], state), data["plan"].astype(np.int64))
    after = bot_features(data["after"], state)
    model: ExtraTreesRegressor | None = None
    for k in range(iterations):
        target = data["reward"] + GAMMA * (1 - data["end"]) * best_value(model, after)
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


def batch_table(data: dict[str, Array], iterations: int) -> Table:
    """Tabular Q-iteration on the same logged jumps, with the plan table's own
    rows and shape-row borrowing: each score is the average target of every
    logged jump with that row and plan, recomputed for `iterations` sweeps
    (30 in the reported runs; no convergence test).
    Same bins as the table; only the learning rule differs."""
    rows = [row(Seen(*map(float, s))) for s in data["seen"]]
    nexts = [row(Seen(*map(float, s))) for s in data["after"]]
    plans = data["plan"].astype(np.int64)
    table = Table()
    for k in range(iterations):
        sums: dict[tuple[Row, int], list[float]] = {}
        for i, (r, n) in enumerate(zip(rows, nexts, strict=True)):
            future = 0.0
            if not data["end"][i]:
                known = [v for v in scores_of(table, n) if v is not None]
                future = GAMMA * max(known, default=0.0)
            target = float(data["reward"][i]) / REWARD_SCALE + future
            for key in dict.fromkeys((r, shape(r))):
                total = sums.setdefault((key, int(plans[i])), [0.0, 0.0])
                total[0] += target
                total[1] += 1
        table = Table()
        for (key, plan), (total, count) in sums.items():
            table.setdefault(key, [None] * len(PLANS))[plan] = total / count
        print(json.dumps({"iteration": k + 1, "rows": len(table)}), flush=True)
    return table


def greedy(model: ExtraTreesRegressor, state: str = "raw"):  # noqa: ANN201
    every = np.arange(len(PLANS))

    def act(obs: Observation) -> int:
        bot = bot_features(obs[None], state)
        x = features(np.repeat(bot, len(PLANS), axis=0), every)
        return int(np.argmax(model.predict(x)))

    return act


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=60_000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--out", type=Path, default=Path("fqi-run"))
    parser.add_argument(
        "--learner",
        choices=("trees", "trees-row", "table"),
        default="trees",
        help="trees on raw measurements, trees on table rows, or batch table",
    )
    parser.add_argument("--data", type=Path, help="reuse another run's data.npz")
    options = parser.parse_args()
    state = "row" if options.learner == "trees-row" else "raw"
    out: Path = options.out
    out.mkdir(parents=True, exist_ok=True)
    saved = options.data or out / "data.npz"
    if saved.exists():
        data = dict(np.load(saved))
    else:
        data = collect(options.runs, options.seed)
        np.savez_compressed(saved, allow_pickle=False, **data)
    print(json.dumps({"jumps": len(data["plan"])}), flush=True)
    if options.learner == "table":
        table = batch_table(data, options.iterations)
        save(out / "plans.json", table, {"learner": "batch table", "data": str(saved)})

        def act(obs: Observation) -> int:
            return choose(table, row(Seen(*map(float, obs))), Random(0), explore=False)
    else:
        model = fit(data, options.iterations, options.seed, state)
        (out / "model.pkl").write_bytes(pickle.dumps(model))
        act = greedy(model, state)
    scores = {
        "held_out": score_practice(act, "plans"),
        "map1": score_map("1", act, "plans"),
    }
    scores["map1"].pop("solo_landed")
    (out / "eval-1.json").write_text(json.dumps(scores, indent=1))
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
