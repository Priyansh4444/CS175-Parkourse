# scikit-learn ships no type stubs:
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingTypeStubs=false
"""Can learning replace the simulator lookahead? Next-jump features and a learned model.

The learners see only the current jump, so they cannot avoid "set-up" misses
(landing somewhere no plan can leave). Lookahead-2 avoids them by trying plans
in the simulator at decision time. Here the simulator only collects practice
data on training courses; at decision time nothing calls it.

1. Next-jump features (NEXT_FIELDS): the geometry of the jump after this one,
   read from the course (zeros and has_next = 0 on the last jump). Fitted Q
   Iteration trees (fqi.py settings) are trained with and without them on the
   same practice jumps.
2. Learned one-jump lookahead: from the same practice jumps learn
   P(land | seen, plan) (classifier) and the next observation after a landing
   (regressor, given the next jump's geometry). At decision time, for every
   plan, predict the landing chance and where the bot lands, then score that
   predicted state with a learned value (the classifier's best landing chance
   for the next jump, or the trees' best Q).

Data differs from fqi.py in one way: practice runs also play each course's
last jump (fqi.py stops before it), so has_next = 0 appears in training.
Both tree learners use exactly the same data (60,000 runs, seed-17 courses).
lookahead_hindsight.py adds labels for "can the next jump be landed from
here"; its agents are scored here too. Scoring uses experiments/e08_decisions/gap.py's play
(chain and miss taxonomy).
Seed 999 is validation; seed 5151 was scored once at the end.

D=/home/pronsh/School/parkour-runs/lookahead-20261209
M=experiments.e10_learned_lookahead.lookahead_learned
uv run --locked --group deep python -m $M collect --part 0 --parts 1 --dir $D
uv run --locked --group deep python -m $M fit --dir $D
uv run --locked --group deep python -m $M chain --seed 999 --tag new --part 0 --parts 5 --dir $D
uv run --locked --group deep python -m $M ceiling --seed 5151 --part 0 --parts 5 --dir $D
uv run --locked --group deep python -m $M chain --seed 5151 --tag base --part 0 --parts 1 \
    --agents "Q-table,DQN,PPO,Trees,Lookahead-1,Lookahead-2" --dir $D
uv run --locked --group deep python -m $M summary --seed 999 --dir $D
(chain parts run in parallel, one process each; --agents picks agents by name.)
"""

import argparse
import json
import os
import pickle
import statistics
import tempfile
import time
from pathlib import Path
from random import Random
from typing import Any, TypeVar

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
)

from experiments.e08_decisions.gap import Act, play
from parkour.courses import center
from parkour.jumpgym.env import Observation, Seen, leave, measure, practice_env
from parkour.jumpgym.fqi import PLAN_FEATURES, REWARD_SCALE, best_value
from parkour.jumpgym.jumps import shape_of
from parkour.jumpgym.plan_learn import GAMMA, Table, choose, learn, row
from parkour.jumpgym.plans import PLANS, PlanEnv
from parkour.rewards import Platform

Array = NDArray[np.float32]
M = TypeVar("M")
TRAIN_SEED, TRAIN_COURSES, RUNS = 17, 2000, 60_000
NEXT_FIELDS = (
    "has_next",  # 1 if there is a jump after this one
    "gap",  # whole blocks of air ahead (jumps.shape_of)
    "side",  # whole blocks of air sideways
    "rise",  # landing height change
    "turn",  # 1 - cos(angle between this jump's line and the next one's)
    "room",  # blocks from the landing block's centre to its edge, along the next line
    "back",  # blocks from the landing block's centre to its back edge, along the next line
    "length",  # the next landing block's length along the next line
)
EVERY = np.arange(len(PLANS))
JOBS = int(os.environ.get("JOBS", "4"))
"""Threads for fitting trees (results do not depend on it)."""


def unit(a: Platform, b: Platform) -> tuple[float, float]:
    (ax, _, az), (bx, _, bz) = center(a), center(b)
    n = float(np.hypot(bx - ax, bz - az))
    return (bx - ax) / n, (bz - az) / n


def next_features(course: list[Platform], jump: int) -> Array:
    """Geometry of the jump after `jump` (from course[jump] to course[jump + 1])."""
    if jump + 1 >= len(course):
        return np.zeros(len(NEXT_FIELDS), dtype=np.float32)
    here, there = course[jump], course[jump + 1]
    s = shape_of(here, there)
    u, v = unit(course[jump - 1], here), unit(here, there)
    x, y, z = center(here)
    seen = measure(
        {"position": (x, y, z), "velocity": (0, 0, 0), "on_ground": True}, here, there
    )
    length = 2 * (seen.ahead - seen.to_edge - seen.gap)
    turn = 1 - (u[0] * v[0] + u[1] * v[1])
    room = leave((x, z), v, here)
    return np.array(
        (1, s.gap, s.side, s.rise, turn, room, seen.behind, length), dtype=np.float32
    )


def features_now(env: PlanEnv) -> Array:
    return next_features(env.parkour.course, env.parkour.jump)


class NextJump(gym.ObservationWrapper[Observation, np.int64, Observation]):
    """Append the next jump's geometry (NEXT_FIELDS) to every observation."""

    def __init__(self, env: gym.Env[Observation, np.int64], plans: PlanEnv) -> None:
        super().__init__(env)
        self.plans = plans
        n = len(Seen._fields) + len(NEXT_FIELDS)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)

    def observation(self, observation: Observation) -> Observation:
        return np.concatenate([observation, features_now(self.plans)]).astype(
            np.float32
        )


# ---------------------------------------------------------------- collect


def collect(runs: int, seed: int) -> dict[str, Array]:
    """fqi.collect's practice (the plan table's own exploring learner), but
    each run plays to the course's end, and every jump also keeps the
    next-jump features before and after it and whether it landed."""
    rng, table = Random(seed), Table()
    keep: dict[str, list[Any]] = {
        k: [] for k in ("seen", "seen_next", "plan", "reward", "after")
    } | {k: [] for k in ("after_next", "end", "landed", "course", "jump")}
    with tempfile.TemporaryDirectory() as folder:
        env = PlanEnv(practice_env(TRAIN_COURSES, TRAIN_SEED, Path(folder)))
        courses = env.parkour.courses
        try:
            for _ in range(runs):
                course = rng.randrange(len(courses))
                last = len(courses[course]) - 1
                obs, _ = env.reset(
                    options={"course": course, "jump": rng.randint(1, last)}
                )
                while True:
                    r = row(Seen(*map(float, obs)))
                    before, jump = features_now(env), env.parkour.jump
                    plan = choose(table, r, rng, explore=True)
                    nxt, reward, terminated, truncated, info = env.step(plan)
                    learn(
                        table,
                        r,
                        plan,
                        reward,
                        None if terminated else row(Seen(*map(float, nxt))),
                    )
                    for k, value in (
                        ("seen", obs),
                        ("seen_next", before),
                        ("plan", plan),
                        ("reward", reward * REWARD_SCALE),
                        ("after", nxt),
                        ("after_next", features_now(env)),
                        ("end", terminated),
                        ("landed", info["landed"]),
                        ("course", course),
                        ("jump", jump),
                    ):
                        keep[k].append(value)
                    obs = nxt
                    if terminated or truncated:
                        break
        finally:
            env.close()
    return {k: np.array(v, dtype=np.float32) for k, v in keep.items()}


# ---------------------------------------------------------------- models


def with_plans(x: Array, plans: NDArray[np.int64]) -> Array:
    return np.hstack([x, PLAN_FEATURES[plans]]).astype(np.float32)


def all_plans(x: Array) -> Array:
    """Each row of x paired with each of the 150 plans (row-major)."""
    return with_plans(np.repeat(x, len(PLANS), axis=0), np.tile(EVERY, len(x)))


def fqi_fit(
    seen: Array, plans: NDArray[np.int64], data: dict[str, Array], after: Array
) -> ExtraTreesRegressor:
    """fqi.fit (12 iterations, 30 trees, leaf 5) on any state features."""
    x = with_plans(seen, plans)
    model: ExtraTreesRegressor | None = None
    for k in range(12):
        target = data["reward"] + GAMMA * (1 - data["end"]) * best_value(model, after)
        model = ExtraTreesRegressor(
            n_estimators=30, min_samples_leaf=5, n_jobs=JOBS, random_state=TRAIN_SEED
        )
        model.fit(x, target)
        print(
            json.dumps({"iteration": k + 1, "mean": float(target.mean())}), flush=True
        )
    assert model is not None
    return model


RISE = Seen._fields.index("rise")
BOT_INDEX = [i for i in range(len(Seen._fields)) if i != RISE]
"""Everything after a landing but the rise, which the course gives exactly."""


def landing_inputs(seen: Array, nexts: Array) -> Array:
    return np.hstack([seen, nexts]).astype(np.float32)


def fit_models(data: dict[str, Array], out: Path) -> None:
    plans = data["plan"].astype(np.int64)
    seen, after = data["seen"], data["after"]
    both, after_both = (
        np.hstack([seen, data["seen_next"]]),
        np.hstack([after, data["after_next"]]),
    )
    t0 = time.time()
    # Landing classifier: does `plan` land from `seen`? (current jump only)
    clf = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.1, max_leaf_nodes=63, random_state=TRAIN_SEED
    )
    clf.fit(with_plans(seen, plans), data["landed"].astype(np.int64))
    (out / "land.pkl").write_bytes(pickle.dumps(clf))
    print(json.dumps({"fitted": "land", "s": round(time.time() - t0)}), flush=True)
    # Landing-state regressor: the observation after a landing that leaves a
    # next jump, from (seen, next-jump geometry, plan).
    ok = (data["landed"] > 0) & (data["end"] == 0)
    reg = ExtraTreesRegressor(
        n_estimators=30, min_samples_leaf=3, n_jobs=JOBS, random_state=TRAIN_SEED
    )
    reg.fit(with_plans(both[ok], plans[ok]), after[ok][:, BOT_INDEX])
    (out / "state.pkl").write_bytes(pickle.dumps(reg))
    print(json.dumps({"fitted": "state", "rows": int(ok.sum())}), flush=True)
    for name, x, xa in (("trees", seen, after), ("trees-next", both, after_both)):
        model = fqi_fit(x, plans, data, xa)
        (out / f"{name}.pkl").write_bytes(pickle.dumps(model))
        print(json.dumps({"fitted": name, "s": round(time.time() - t0)}), flush=True)


# ---------------------------------------------------------------- agents


def tree_act(model: ExtraTreesRegressor, env: PlanEnv, next_jump: bool) -> Act:
    def act(obs: Observation) -> int:
        x = np.concatenate([obs, features_now(env)]) if next_jump else obs
        return int(np.argmax(model.predict(all_plans(np.asarray(x)[None]))))

    return act


class Model:
    """The learned one-jump lookahead. Nothing here calls the simulator."""

    def __init__(self, folder: Path) -> None:
        self.land: HistGradientBoostingClassifier = pickle.loads(
            (folder / "land.pkl").read_bytes()
        )
        self.state: ExtraTreesRegressor = pickle.loads(
            (folder / "state.pkl").read_bytes()
        )
        self.trees: ExtraTreesRegressor = pickle.loads(
            (folder / "trees-next.pkl").read_bytes()
        )

    def p_land(self, seen: Array) -> Array:
        """P(land) for every (row of seen, plan): shape (len(seen), 150)."""
        return self.land.predict_proba(all_plans(seen))[:, 1].reshape(len(seen), -1)

    def landing(self, obs: Observation, nxt: Array) -> Array:
        """Predicted observation after each plan lands: shape (150, 9)."""
        bot = self.state.predict(all_plans(landing_inputs(obs[None], nxt[None])))
        out = np.zeros((len(PLANS), len(Seen._fields)), dtype=np.float32)
        out[:, BOT_INDEX] = bot
        out[:, RISE] = nxt[NEXT_FIELDS.index("rise")]  # feet on the block top
        return out


def model_act(model: Model, env: PlanEnv, score: str, top: int = 30) -> Act:
    """score: "land" argmax P(land); "both" P(land) * best next P(land);
    "plus" P(land) * (1 + best next P(land)); "q" P(land) * (1 + gamma *
    best next Q of the next-jump trees). Only the `top` plans by P(land) are
    looked ahead (to bound decision time)."""

    def act(obs: Observation) -> int:
        p = model.p_land(np.asarray(obs, dtype=np.float32)[None])[0]
        nxt = features_now(env)
        if score == "land" or nxt[0] == 0:
            return int(np.argmax(p))
        cand = np.argsort(-p)[:top]
        after = model.landing(obs, nxt)[cand]
        if score == "q":
            # the trees need the jump after next, which the course also gives
            bot = env.parkour
            nn = next_features(bot.course, bot.jump + 1)
            x = np.hstack([after, np.repeat(nn[None], len(cand), axis=0)])
            v = model.trees.predict(all_plans(x)).reshape(len(cand), -1).max(axis=1)
            value = p[cand] * (1 + GAMMA * v)
        else:
            v = model.p_land(after).max(axis=1)
            value = p[cand] * (v if score == "both" else 1 + v)
        return int(cand[int(np.argmax(value))])

    return act


# ---------------------------------------------------------------- scoring

RUNS_DIR = Path("/home/pronsh/School/parkour-runs")
TABLE = RUNS_DIR / "jumpgym-parallel-20261208" / "base-own-1.2m" / "plans.json"
NEW = (
    *("Trees (same data)", "Trees + next jump", "Model: land"),
    *("Model: both", "Model: plus", "Model: q"),
)


def one_thread(model: M) -> M:
    """Score with one thread, so parallel parts do not fight for cores."""
    if hasattr(model, "n_jobs"):
        setattr(model, "n_jobs", 1)  # noqa: B010
    return model


def agents(names: list[str], env: PlanEnv, folder: Path) -> dict[str, Act]:
    acts: dict[str, Act] = {}
    if any(n.startswith(("Model", "Hindsight")) for n in names):
        from .lookahead_hindsight import hindsight_act

        model = Model(folder)
        for m in (model.state, model.trees):
            one_thread(m)
        for n in names:
            if n.startswith("Model: "):
                acts[n] = model_act(model, env, n.removeprefix("Model: "))
            if n.startswith("Hindsight: "):
                kind = n.removeprefix("Hindsight: ")
                acts[n] = hindsight_act(model, folder, env, kind)
    for n, file, nj in (
        ("Trees (same data)", "trees.pkl", False),
        ("Trees + next jump", "trees-next.pkl", True),
    ):
        if n in names:
            trees = one_thread(pickle.loads((folder / file).read_bytes()))
            acts[n] = tree_act(trees, env, nj)
    base = [n for n in names if n not in acts]
    if base:
        import torch

        from experiments.e06_hard_maps.hard_maps import learners
        from experiments.e08_decisions.gap import planner
        from parkour.jumpgym.hill import Learner, Variant
        from parkour.jumpgym.plan_learn import load

        torch.set_num_threads(1)
        table = Learner(Variant.parse("base"), Random(0))
        table.table = load(TABLE)
        old, _ = learners(table)
        fqi = RUNS_DIR / "jumpgym-deep-20261208" / "fqi-17" / "model.pkl"
        old["Trees"] = tree_act(one_thread(pickle.loads(fqi.read_bytes())), env, False)
        old["Lookahead-1"] = planner(env, table, 1)
        old["Lookahead-2"] = planner(env, table, 2)
        acts |= {n: old[n] for n in base}
    return {n: acts[n] for n in names}


def ceilings(seed: int, folder: Path) -> dict[str, Any]:
    if seed == 999:
        path = Path(__file__).parent / "optimality.json"
        return json.loads(path.read_text())["ceiling"]["chain_per_course"]
    out: dict[str, Any] = {}
    for f in folder.glob(f"ceiling-{seed}-*.json"):
        out |= json.loads(f.read_text())
    return out


def chain(o: argparse.Namespace) -> None:
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    per_course = ceilings(o.seed, o.dir)
    out: dict[str, Any] = {}
    path = o.dir / f"chain-{o.seed}-{o.tag}-{o.part}.json"
    with tempfile.TemporaryDirectory() as d:
        env = PlanEnv(practice_env(150, o.seed, Path(d)))
        try:
            acts = agents(o.agents.split(","), env, o.dir)
            for name, act in acts.items():
                rows = []
                for c in range(o.part, len(env.parkour.courses), o.parts):
                    landed, kind, times = play(env, act, c, per_course[str(c)])
                    rows.append(
                        {"course": c, "landed": landed, "end": kind}
                        | {"times_us": [round(t * 1e6, 1) for t in times]}
                    )
                out[name] = rows
                path.write_text(json.dumps(out))
                print(name, sum(r["landed"] for r in rows), flush=True)
        finally:
            env.close()


def summary(files: list[Path]) -> dict[str, Any]:
    merged: dict[str, list[dict[str, Any]]] = {}
    for f in files:
        for name, rows in json.loads(f.read_text()).items():
            merged.setdefault(name, []).extend(rows)
    out: dict[str, Any] = {}
    for name, rows in merged.items():
        ends: dict[str, int] = {}
        for r in rows:
            ends[r["end"]] = ends.get(r["end"], 0) + 1
        times = [t for r in rows for t in r["times_us"]]
        out[name] = {
            "chain": sum(r["landed"] for r in rows),
            "courses": len(rows),
            "ends": dict(sorted(ends.items())),
            "decision_us_median": round(statistics.median(times), 1),
            "decision_us_p95": round(sorted(times)[int(0.95 * len(times))], 1),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("collect", "fit", "chain", "ceiling", "summary")
    )
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--runs", type=int, default=RUNS)
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--agents", default=",".join(NEW))
    parser.add_argument("--tag", default="new")
    o = parser.parse_args()
    o.dir.mkdir(parents=True, exist_ok=True)
    if o.mode == "collect":
        # Each part plays its share of the runs with its own table and rng.
        data = collect(o.runs // o.parts, TRAIN_SEED + 1000 * o.part)
        np.savez_compressed(o.dir / f"data-{o.part}.npz", allow_pickle=False, **data)
        print(json.dumps({"jumps": len(data["plan"])}))
    elif o.mode == "fit":
        parts = [dict(np.load(f)) for f in sorted(o.dir.glob("data-*.npz"))]
        data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        print(json.dumps({"jumps": len(data["plan"])}), flush=True)
        fit_models(data, o.dir)
    elif o.mode == "ceiling":
        from parkour.jumpgym.ceiling import chain as search

        with tempfile.TemporaryDirectory() as d:
            env = PlanEnv(practice_env(150, o.seed, Path(d)))
            try:
                search(env, o.part, o.parts, o.dir / f"ceiling-{o.seed}-{o.part}.json")
            finally:
                env.close()
    elif o.mode == "chain":
        chain(o)
    else:
        files = sorted(o.dir.glob(f"chain-{o.seed}-*.json"))
        result = summary(files)
        (o.dir / f"summary-{o.seed}.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
