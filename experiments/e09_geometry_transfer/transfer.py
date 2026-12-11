# Stable-Baselines3, scikit-learn and torch internals are untyped here:
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false
"""What does each learner learn, and what transfers to jump shapes it never practised?

A "shape group" is held out of training: no practice run starts on a jump of
that shape, and a run ends (as if it fell off the world: terminal, value 0
afterwards) as soon as the next jump to play has that shape. The held-out
jump itself is never played. Each learner is also trained once with nothing
held out (the control), on the same courses with the same budget.

Groups (shapes from jumps.shape_of, folded to 0-45 degrees):
- gap3: straight jumps over exactly 3 blocks of air, any rise. Interpolation:
  straight gaps of 2 and 4, and the sideways 3-gaps, are still practised.
- up1: every jump that lands 1 block higher (gap 1-3, straight or sideways).
  Extrapolation: the highest rise; nothing above it is practised.
- drop3: every jump that lands 3 blocks lower. Interpolation in rise: drops
  of 2 and 4 are still practised. Unlike gap3, no table row ever sees it
  (every row keeps the rounded rise), so it tests the tables' fallback.
- gap4: straight jumps over exactly 4 blocks of air, any rise (like gap3).
- flat4: 4-block gaps landing at the same height, straight or sideways. The
  longest flat gap; flat 3-gaps and 4-gaps one block up or down are practised.
- flat: every jump landing at the same height. Rises of -1 and +1 are
  practised; like drop3, no table row sees it.

Learners:
- table-base: the plan Q-table (parkour/jumpgym/hill.py, variant base)
- table-backoff: the same, borrowing from ever coarser rows down to (gap, rise)
- table-count: the slides' Q-table (step 1/visits, hill.py variant count)
- fqi-raw: fitted Q-iteration with Extra-Trees on the raw measurements,
  on the jumps of table-base's first 60,000 runs (fqi.py's usual data)
- fqi-row: the same trees and jumps, but seeing only the table's rounded row
- dqn: DQN over plans (deep_train.py settings, 300k plan steps, 4 simulators);
  the copy kept is the best on a selection set (seed 31 practice courses,
  practised shapes only); "dqn-final" is the last copy
- ppo: PPO over plans, the same way (deep_train.py PPO settings, same
  steps, simulators and kept-copy rule); "ppo-final" is the last copy

Scores, on 150 practice courses no learner trains on: every jump once from
standing (solo) and each course from its start until the first miss (chain).
The search ceiling tries all 150 plans on every standing jump. Seed 999 is
the validation yardstick; seed 5151 is scored once at the end.

R=/path/to/runs
uv run --locked --group deep python -m experiments.e09_geometry_transfer.transfer ceiling --seed 999 --part 0 --parts 3 --out $R/ceiling-999-0.json
uv run --locked --group deep python -m experiments.e09_geometry_transfer.transfer table --variant base --group gap3 --runs 120000 --log-runs 60000 --out $R/table-base-gap3
uv run --locked --group deep python -m experiments.e09_geometry_transfer.transfer fqi --state raw --workers 2 --data $R/table-base-gap3/data.npz --out $R/fqi-raw-gap3
uv run --locked --group deep python -m experiments.e09_geometry_transfer.transfer dqn --group gap3 --steps 300000 --out $R/dqn-gap3
uv run --locked --group deep python -m experiments.e09_geometry_transfer.transfer score --learner fqi-raw --path $R/fqi-raw-gap3 --seed 999 --out $R/score-999/fqi-raw-gap3.json
uv run --locked --group deep python -m experiments.e09_geometry_transfer.transfer summary --path $R --out experiments/e09_geometry_transfer/transfer.json
"""

import argparse
import json
import pickle
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from random import Random
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor  # pyright: ignore[reportMissingTypeStubs]
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from parkour.jumpgym.deep_train import REWARD_SCALE, settings
from parkour.jumpgym.deep_train import greedy as net_greedy
from parkour.jumpgym.env import Observation, Seen, practice_env
from parkour.jumpgym.fqi import best_value, bot_features, features
from parkour.jumpgym.fqi import greedy as tree_greedy
from parkour.jumpgym.hill import Learner, Variant
from parkour.jumpgym.jumps import JumpShape, shape_of
from parkour.jumpgym.plan_learn import GAMMA, load, save
from parkour.jumpgym.plans import AT_ONCE, FARTHEST, KEEP, PLANS, Plan, PlanEnv
from parkour.rewards import Platform

Act = Callable[[Observation], int]
Course = list[Platform]

GROUPS: dict[str, Callable[[JumpShape], bool]] = {
    "control": lambda _: False,
    "gap3": lambda s: s.gap == 3 and s.side == 0,
    "up1": lambda s: s.rise == 1,
    "drop3": lambda s: s.rise == -3,
    "gap4": lambda s: s.gap == 4 and s.side == 0,
    "flat4": lambda s: s.gap == 4 and s.rise == 0,
    "flat": lambda s: s.rise == 0,
}
NEIGHBOURS: dict[str, Callable[[JumpShape], list[JumpShape]]] = {
    "gap3": lambda s: [JumpShape(2, 0, s.rise), JumpShape(4, 0, s.rise)],
    "up1": lambda s: [JumpShape(s.gap, s.side, 0)],
    "drop3": lambda s: [JumpShape(s.gap, s.side, -2), JumpShape(s.gap, s.side, -4)],
    "gap4": lambda s: [JumpShape(3, 0, s.rise), JumpShape(5, 0, s.rise)],
    "flat4": lambda s: [
        JumpShape(3, min(s.side, 3), 0),
        JumpShape(4, s.side, -1),
        JumpShape(4, s.side, 1),
    ],
    "flat": lambda s: [JumpShape(s.gap, s.side, -1), JumpShape(s.gap, s.side, 1)],
}
"""The practised shapes closest to a held-out one."""
DESCRIPTIONS = {
    "gap3": "straight 3-block gaps, any rise (interpolation in gap)",
    "up1": "every jump landing 1 block up (extrapolation: the highest rise)",
    "drop3": "every jump landing 3 blocks down (interpolation in rise)",
    "gap4": "straight 4-block gaps, any rise (interpolation in gap)",
    "flat4": "4-block gaps at the same height, any angle (the longest flat gap)",
    "flat": "every jump landing at the same height (interpolation in rise)",
}
TRAIN_COURSES, TRAIN_SEED = 2000, 17
SELECT_COURSES, SELECT_SEED = 60, 31
"""DQN picks its kept copy on these courses, counting seen shapes only."""
FQI_ITERATIONS = 12
LEVEL_NAMES = {
    "base": ("row", "shape row"),
    "count": ("row", "shape row"),
    "backoff": ("row", "row without speed", "shape row", "gap and rise"),
}


def held(course: Course, jump: int, group: str) -> bool:
    """Is jump `jump` (from block jump-1 to block jump) in the held-out group?"""
    return GROUPS[group](shape_of(course[jump - 1], course[jump]))


def start_jumps(courses: list[Course], group: str) -> list[list[int]]:
    """Per course, the jumps a practice run may start on (never the last)."""
    return [
        [j for j in range(1, max(len(c) - 2, 1) + 1) if not held(c, j, group)]
        for c in courses
    ]


def ends_at_held(
    course: Course, info: dict[str, Any], terminated: bool, group: str
) -> bool:
    """After a landing: is the next jump held out? Then the run ends here."""
    nxt = int(info["jump"]) + 1
    return (
        bool(info["landed"])
        and not terminated
        and nxt < len(course)
        and held(course, nxt, group)
    )


def row_of(learner: Learner, obs: Observation) -> tuple[int, ...]:
    return learner.variant.row(Seen(*map(float, obs)))


# ---------------------------------------------------------------- training


def train_table(
    variant: str, group: str, seed: int, runs: int, log_runs: int, out: Path
) -> None:
    """hill.py's training loop with the group held out. The first `log_runs`
    runs are also logged as fitted-Q-iteration data (fqi.collect's format)."""
    rng = Random(seed)
    learner = Learner(Variant.parse(variant), rng)
    log: dict[str, list[Any]] = {
        k: [] for k in ("seen", "plan", "reward", "after", "end")
    }
    out.mkdir(parents=True, exist_ok=True)
    began, jumps, cut = time.time(), 0, 0
    with tempfile.TemporaryDirectory() as folder:
        env = PlanEnv(practice_env(TRAIN_COURSES, seed, Path(folder)))
        courses = env.parkour.courses
        starts = start_jumps(courses, group)
        usable = [c for c, s in enumerate(starts) if s]
        try:
            for n in range(runs):
                c = rng.choice(usable)
                course, last = courses[c], len(courses[c]) - 1
                obs, _ = env.reset(options={"course": c, "jump": rng.choice(starts[c])})
                while True:
                    r = row_of(learner, obs)
                    plan = learner.choose(r, True)
                    nxt, reward, terminated, truncated, info = env.step(plan)
                    jumps += 1
                    stop = ends_at_held(course, info, terminated, group)
                    cut += stop
                    end = terminated or stop
                    learner.learn(
                        r, plan, reward, None if end else row_of(learner, nxt)
                    )
                    if n < log_runs:
                        for key, value in zip(
                            log,
                            (obs, plan, reward * REWARD_SCALE, nxt, end),
                            strict=True,
                        ):
                            log[key].append(value)
                    obs = nxt
                    done = info["landed"] and info["jump"] == last - 1
                    if end or truncated or done:
                        break
                if n + 1 == log_runs:
                    save_log(out, log, {"group": group, "seed": seed, "runs": log_runs})
                if (n + 1) % 20_000 == 0:
                    print(
                        json.dumps(
                            {"runs": n + 1, "jumps": jumps, "rows": len(learner.table)}
                        ),
                        flush=True,
                    )
        finally:
            env.close()
    save(
        out / "plans.json",
        learner.table,
        {"variant": variant, "group": group, "seed": seed},
    )
    meta = {
        "learner": f"table-{variant}",
        "group": group,
        "seed": seed,
        "runs": runs,
        "jumps": jumps,
        "runs_cut_at_held_out": cut,
        "logged_runs": log_runs,
        "logged_jumps": len(log["plan"]),
        "rows": len(learner.table),
        "seconds": round(time.time() - began),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


def save_log(out: Path, log: dict[str, list[Any]], meta: dict[str, Any]) -> None:
    """The logged jumps, as soon as they are complete, so trees can start."""
    arrays = {k: np.array(v, dtype=np.float32) for k, v in log.items()}
    np.savez_compressed(out / "data.npz", allow_pickle=False, **arrays)
    meta["jumps"] = len(log["plan"])
    (out / "data-meta.json").write_text(json.dumps(meta))


def fit_trees(
    data: dict[str, Any], seed: int, state: str, workers: int
) -> ExtraTreesRegressor:
    """fqi.fit with a chosen number of worker threads (same trees, same seed)."""
    x = features(bot_features(data["seen"], state), data["plan"].astype(np.int64))
    after = bot_features(data["after"], state)
    model: ExtraTreesRegressor | None = None
    for _ in range(FQI_ITERATIONS):
        target = data["reward"] + GAMMA * (1 - data["end"]) * best_value(model, after)
        model = ExtraTreesRegressor(
            n_estimators=30, min_samples_leaf=5, n_jobs=workers, random_state=seed
        )
        model.fit(x, target)
    assert model is not None
    return model


def train_fqi(state: str, data_path: Path, workers: int, out: Path) -> None:
    began = time.time()
    data = dict(np.load(data_path))
    meta_in = json.loads((data_path.parent / "data-meta.json").read_text())
    model = fit_trees(data, meta_in["seed"], state, workers)
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.pkl").write_bytes(pickle.dumps(model))
    meta = {
        "learner": f"fqi-{state}",
        "group": meta_in["group"],
        "seed": meta_in["seed"],
        "data": str(data_path),
        "runs": meta_in["runs"],
        "jumps": len(data["plan"]),
        "workers": workers,
        "iterations": FQI_ITERATIONS,
        "seconds": round(time.time() - began),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


class HeldOutPractice(gym.Wrapper[Observation, np.int64, Observation, np.int64]):
    """deep.Practice with a group held out: starts only on practised shapes,
    and the episode ends (terminal) when the next jump is held out."""

    def __init__(self, env: PlanEnv, group: str) -> None:
        super().__init__(env)
        self.plan_env, self.group = env, group
        self.starts = start_jumps(env.parkour.courses, group)
        self.usable = [c for c, s in enumerate(self.starts) if s]
        self.course = 0
        self.rng = np.random.default_rng()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        del options  # this wrapper picks its own start
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.course = int(self.usable[int(self.rng.integers(len(self.usable)))])
        starts = self.starts[self.course]
        jump = int(starts[int(self.rng.integers(len(starts)))])
        return self.plan_env.reset(options={"course": self.course, "jump": jump})

    def step(
        self, action: np.int64 | int
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.plan_env.step(np.int64(action))
        course = self.plan_env.parkour.courses[self.course]
        stop = ends_at_held(course, info, terminated, self.group)
        done_course = bool(info["landed"]) and info["jump"] == len(course) - 2
        return (
            obs,
            float(reward),
            terminated or stop,
            truncated or (done_course and not stop),
            info,
        )


def make_deep_env(group: str, seed: int, folder: str) -> gym.Env[Observation, np.int64]:
    base = practice_env(TRAIN_COURSES, seed, Path(tempfile.mkdtemp(dir=folder)))
    env = HeldOutPractice(PlanEnv(base), group)
    return Monitor(gym.wrappers.TransformReward(env, lambda r: float(r) * REWARD_SCALE))


def selection_score(env: PlanEnv, act: Act, group: str) -> int:
    """Solo landings on practised shapes, plus chains from each course's
    start that stop (without counting) at the first held-out jump."""
    total = 0
    for c, course in enumerate(env.parkour.courses):
        for j in range(1, len(course)):
            if not held(course, j, group):
                obs, _ = env.reset(options={"course": c, "jump": j})
                total += bool(env.step(act(obs))[4]["landed"])
        obs, _ = env.reset(options={"course": c, "jump": 1})
        while not held(course, env.parkour.jump, group):
            obs, _, terminated, truncated, info = env.step(act(obs))
            total += bool(info["landed"])
            if terminated or truncated or not info["landed"]:
                break
    return total


class Select(BaseCallback):
    """Every `every` steps, score the selection set; keep the best copy."""

    def __init__(self, group: str, out: Path, every: int, folder: str) -> None:
        super().__init__()
        self.group, self.out, self.every = group, out, every
        self.env = PlanEnv(
            practice_env(
                SELECT_COURSES, SELECT_SEED, Path(tempfile.mkdtemp(dir=folder))
            )
        )
        self.best, self.history = -1, list[dict[str, int]]()

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every < self.training_env.num_envs:
            self.check()
        return True

    def _on_training_end(self) -> None:
        self.check()
        norm = self.model.get_vec_normalize_env()
        assert norm is not None
        self.model.save(self.out / "final.zip")
        norm.save(str(self.out / "final-normalize.pkl"))
        self.env.close()

    def check(self) -> None:
        norm = self.model.get_vec_normalize_env()
        assert norm is not None
        score = selection_score(self.env, net_greedy(self.model, norm), self.group)
        self.history.append({"steps": self.num_timesteps, "selection": score})
        print(json.dumps(self.history[-1]), flush=True)
        if score > self.best:
            self.best = score
            self.model.save(self.out / "model.zip")
            norm.save(str(self.out / "normalize.pkl"))
        (self.out / "history.json").write_text(json.dumps(self.history))


def train_net(
    algo: str, group: str, seed: int, steps: int, envs: int, every: int, out: Path
) -> None:
    """DQN or PPO over plans with `group` held out of practice."""
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    began = time.time()
    with tempfile.TemporaryDirectory() as folder:
        vec = SubprocVecEnv(
            [lambda: make_deep_env(group, seed, folder) for _ in range(envs)]
        )
        vec.seed(seed)
        norm = VecNormalize(vec, norm_obs=True, norm_reward=False, gamma=0.99)
        cls = PPO if algo == "ppo" else DQN
        model = cls("MlpPolicy", norm, seed=seed, **settings(algo, "plans"))
        select = Select(group, out, every, folder)
        try:
            model.learn(steps, callback=select)
        finally:
            norm.close()
    best = max(select.history, key=lambda h: h["selection"])
    meta = {
        "learner": algo,
        "group": group,
        "seed": seed,
        "steps": steps,
        "envs": envs,
        "kept_at_steps": best["steps"],
        "seconds": round(time.time() - began),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


# ---------------------------------------------------------------- scoring


class _Stub(gym.Env[Observation, np.int64]):
    """Only the spaces, so VecNormalize.load can restore saved statistics."""

    observation_space = gym.spaces.Box(
        -np.inf, np.inf, (len(Seen._fields),), np.float32
    )
    action_space = gym.spaces.Discrete(len(PLANS))


def policy(
    kind: str, path: Path
) -> tuple[Act, Callable[[Observation, int], str] | None]:
    """A greedy policy, and (tables only) which row supplied a plan's score."""
    if kind.startswith("table-"):
        learner = Learner(Variant.parse(kind.removeprefix("table-")), Random(0))
        learner.table = load(path / "plans.json")
        names = LEVEL_NAMES[kind.removeprefix("table-")]
        rng = Random(0)

        def act(obs: Observation) -> int:
            return learner.choose(row_of(learner, obs), False, rng)

        def source(obs: Observation, plan: int) -> str:
            for name, key in zip(
                names, learner.levels(row_of(learner, obs)), strict=True
            ):
                scores = learner.table.get(key)
                if scores is not None and scores[plan] is not None:
                    return name
            return "nothing (random plan)"

        return act, source
    if kind.startswith("fqi-"):
        model = pickle.loads((path / "model.pkl").read_bytes())
        return tree_greedy(model, kind.removeprefix("fqi-")), None
    prefix = "final-" if kind.endswith("-final") else ""
    norm = VecNormalize.load(str(path / f"{prefix}normalize.pkl"), DummyVecEnv([_Stub]))
    norm.training = False
    cls = PPO if kind.startswith("ppo") else DQN
    model = cls.load(path / ("final.zip" if prefix else "model.zip"), device="cpu")
    return net_greedy(model, norm), None


def score(kind: str, path: Path, seed: int, out: Path) -> None:
    torch.set_num_threads(1)
    act, source = policy(kind, path)
    solo: list[dict[str, Any]] = []
    chains: list[dict[str, Any]] = []
    began = time.time()
    with tempfile.TemporaryDirectory() as folder:
        env = PlanEnv(practice_env(150, seed, Path(folder)))
        try:
            for c, course in enumerate(env.parkour.courses):
                for j in range(1, len(course)):
                    obs, _ = env.reset(options={"course": c, "jump": j})
                    plan = act(obs)
                    landed = bool(env.step(plan)[4]["landed"])
                    s = shape_of(course[j - 1], course[j])
                    record = (
                        {"course": c, "jump": j}
                        | vars(s)
                        | {"plan": plan, "landed": landed}
                    )
                    if source is not None:
                        record["source"] = source(obs, plan)
                    solo.append(record)
                obs, _ = env.reset(options={"course": c, "jump": 1})
                landed_run = 0
                while True:
                    jump = env.parkour.jump
                    obs, _, terminated, truncated, info = env.step(act(obs))
                    landed_run += bool(info["landed"])
                    if terminated or truncated or not info["landed"]:
                        break
                end = None
                if not info["landed"]:
                    end = vars(shape_of(course[jump - 1], course[jump]))
                chains.append({"course": c, "landed": landed_run, "missed": end})
        finally:
            env.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "learner": kind,
                "path": str(path),
                "seed": seed,
                "solo": solo,
                "chains": chains,
            }
        )
    )
    print(
        json.dumps(
            {
                "learner": kind,
                "path": str(path),
                "seed": seed,
                "solo": sum(r["landed"] for r in solo),
                "chain": sum(r["landed"] for r in chains),
                "seconds": round(time.time() - began),
            }
        ),
        flush=True,
    )


def ceiling(seed: int, part: int, parts: int, out: Path) -> None:
    """For every standing jump of this part, the plans that land it."""
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as folder:
        env = PlanEnv(practice_env(150, seed, Path(folder)))
        try:
            for c in range(part, len(env.parkour.courses), parts):
                course = env.parkour.courses[c]
                for j in range(1, len(course)):
                    working = []
                    for p in range(len(PLANS)):
                        env.reset(options={"course": c, "jump": j})
                        if env.step(p)[4]["landed"]:
                            working.append(p)
                    s = shape_of(course[j - 1], course[j])
                    rows.append(
                        {"course": c, "jump": j} | vars(s) | {"working": working}
                    )
        finally:
            env.close()
    out.write_text(json.dumps(rows))


# ---------------------------------------------------------------- summary


def describe(plan: Plan) -> str:
    """A plan in plain words."""
    if plan.runup == KEEP:
        start = "no stop"
    elif plan.runup == FARTHEST:
        start = "stop, back up fully"
    else:
        start = f"stop, back up to {plan.runup:g} from edge"
    jump = (
        "jump at once"
        if plan.takeoff == AT_ONCE
        else f"jump {plan.takeoff:+g} from edge"
    )
    air = {"go": "keep pressing", "stop": "let go", "brake": "brake"}[plan.air]
    return f"{start}, {'sprint' if plan.pace == 'run' else 'walk'}, {jump}, {air}"


def family(plan: int) -> tuple[float, str, float]:
    """Run-up, pace and takeoff: the plan without its in-air habit."""
    p = PLANS[plan]
    return (p.runup, p.pace, p.takeoff)


def shape_key(r: dict[str, Any]) -> tuple[int, int, int]:
    return (r["gap"], r["side"], r["rise"])


def rate(hits: int, total: int) -> float | None:
    return round(hits / total, 3) if total else None


def compare(
    group: str,
    trained: dict[str, Any],
    control: dict[str, Any],
    ceil: dict[tuple[int, int], dict[str, Any]],
) -> dict[str, Any]:
    """Held-out-trained vs control on the group's jumps and on the rest."""
    test = GROUPS[group]
    out: dict[str, Any] = {}
    for name, run in (("held_out_trained", trained), ("control", control)):
        groups: dict[str, list[dict[str, Any]]] = {
            "held_out_shapes": [],
            "seen_shapes": [],
        }
        for r in run["solo"]:
            kind = (
                "held_out_shapes" if test(JumpShape(*shape_key(r))) else "seen_shapes"
            )
            groups[kind].append(r)
        part: dict[str, Any] = {}
        for kind, rows in groups.items():
            landable = [r for r in rows if ceil[(r["course"], r["jump"])]["working"]]
            part[kind] = {
                "jumps": len(rows),
                "landable": len(landable),
                "landed": sum(r["landed"] for r in rows),
                "landed_of_landable": rate(
                    sum(r["landed"] for r in landable), len(landable)
                ),
            }
        chains = run["chains"]
        part["chain"] = sum(c["landed"] for c in chains)
        part["chain_breaks_on_held_out_shapes"] = sum(
            1 for c in chains if c["missed"] and test(JumpShape(**c["missed"]))
        )
        out[name] = part
    held_rows = {
        (r["course"], r["jump"]): r
        for r in trained["solo"]
        if test(JumpShape(*shape_key(r)))
    }
    ctrl_rows = {(r["course"], r["jump"]): r for r in control["solo"]}
    landable = [k for k in held_rows if ceil[k]["working"]]
    a = out["held_out_trained"]["held_out_shapes"]["landed_of_landable"]
    b = out["control"]["held_out_shapes"]["landed_of_landable"]
    out["transfer_gap"] = round(b - a, 3) if a is not None and b is not None else None
    out["random_plan_expectation"] = rate(
        round(sum(len(ceil[k]["working"]) for k in landable) / len(PLANS)),
        len(landable),
    )
    out["same_plan_as_control"] = rate(
        sum(held_rows[k]["plan"] == ctrl_rows[k]["plan"] for k in landable),
        len(landable),
    )
    out["same_runup_pace_takeoff_as_control"] = rate(
        sum(
            family(held_rows[k]["plan"]) == family(ctrl_rows[k]["plan"])
            for k in landable
        ),
        len(landable),
    )
    # Does the held-out learner play a held-out shape like its practised neighbour?
    by_shape: dict[tuple[int, int, int], Counter[tuple[float, str, float]]] = {}
    for r in trained["solo"]:
        by_shape.setdefault(shape_key(r), Counter())[family(r["plan"])] += 1
    neighbour_like = 0
    for k in landable:
        r = held_rows[k]
        near = NEIGHBOURS[group](JumpShape(*shape_key(r)))
        habits = {
            by_shape[(n.gap, n.side, n.rise)].most_common(1)[0][0]
            for n in near
            if (n.gap, n.side, n.rise) in by_shape
        }
        neighbour_like += family(r["plan"]) in habits
    out["plays_like_a_neighbour_shape"] = rate(neighbour_like, len(landable))
    if any("source" in r for r in held_rows.values()):
        sources = Counter(r["source"] for r in held_rows.values())
        landed = Counter(r["source"] for r in held_rows.values() if r["landed"])
        out["table_score_source_on_held_out_shapes"] = {
            s: {"jumps": n, "landed": landed[s]} for s, n in sources.most_common()
        }
    shapes: dict[str, dict[str, Any]] = {}
    for k in landable:
        r = held_rows[k]
        name = f"gap {r['gap']} side {r['side']} rise {r['rise']:+d}"
        s = shapes.setdefault(
            name,
            {"landable": 0, "held_out_trained": 0, "control": 0, "plans": Counter()},
        )
        s["landable"] += 1
        s["held_out_trained"] += r["landed"]
        s["control"] += ctrl_rows[k]["landed"]
        s["plans"][describe(PLANS[r["plan"]])] += 1
    for s in shapes.values():
        s["plans"] = dict(s["plans"].most_common(2))
    out["per_shape"] = dict(sorted(shapes.items()))
    return out


def summary(runs: Path, out: Path) -> None:
    result: dict[str, Any] = {
        "notes": (
            "Simulator only. Held-out groups: see 'groups'. Training seed 17, "
            "2000 practice courses. Seed 999 = validation yardstick (150 courses), seed 5151 = "
            "fresh set scored once at the end. landed_of_landable: share of the jumps some plan "
            "lands from standing (the search ceiling) that the learner's one greedy plan lands. "
            "transfer_gap = control minus held-out-trained, on held-out-shape jumps."
        ),
        "plans": {str(p): describe(plan) for p, plan in enumerate(PLANS)},
        "groups": {},
        "training": {},
        "seeds": {},
    }
    for meta in sorted(runs.glob("*/meta.json")):
        result["training"][meta.parent.name] = json.loads(meta.read_text())
    for seed in (999, 5151):
        parts = sorted(runs.glob(f"ceiling-{seed}-*.json"))
        if not parts:
            continue
        ceil = {
            (r["course"], r["jump"]): r
            for f in parts
            for r in json.loads(f.read_text())
        }
        scores = {
            f.stem: json.loads(f.read_text())
            for f in sorted((runs / f"score-{seed}").glob("*.json"))
        }
        seed_out: dict[str, Any] = {
            "ceiling_solo": sum(bool(r["working"]) for r in ceil.values()),
            "jumps": len(ceil),
            "overall": {
                name: {
                    "solo": sum(r["landed"] for r in s["solo"]),
                    "chain": sum(c["landed"] for c in s["chains"]),
                }
                for name, s in scores.items()
            },
        }
        for group, description in DESCRIPTIONS.items():
            shapes = [
                r for r in ceil.values() if GROUPS[group](JumpShape(*shape_key(r)))
            ]
            result["groups"][group] = description
            per_group: dict[str, Any] = {
                "jumps": len(shapes),
                "share_of_jumps": rate(len(shapes), len(ceil)),
                "landable": sum(bool(r["working"]) for r in shapes),
            }
            for learner in (
                "table-base",
                "table-backoff",
                "table-count",
                "fqi-raw",
                "fqi-row",
                "dqn",
                "dqn-final",
                "ppo",
                "ppo-final",
            ):
                trained, control = (
                    scores.get(f"{learner}-{group}"),
                    scores.get(f"{learner}-control"),
                )
                if trained and control:
                    per_group[learner] = compare(group, trained, control, ceil)
            seed_out[group] = per_group
        result["seeds"][str(seed)] = seed_out
    out.write_text(json.dumps(result, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "mode", choices=("table", "fqi", "dqn", "ppo", "score", "ceiling", "summary")
    )
    parser.add_argument("--group", choices=tuple(GROUPS), default="control")
    parser.add_argument(
        "--variant", choices=("base", "backoff", "count"), default="base"
    )
    parser.add_argument("--state", choices=("raw", "row"), default="raw")
    parser.add_argument(
        "--learner",
        help="table-base, table-backoff, table-count, fqi-raw, fqi-row, dqn, dqn-final, ppo, ppo-final",
    )
    parser.add_argument("--seed", type=int, default=TRAIN_SEED)
    parser.add_argument("--runs", type=int, default=120_000)
    parser.add_argument("--log-runs", type=int, default=0)
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2, help="threads for trees")
    parser.add_argument("--every", type=int, default=25_000)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    o = parser.parse_args()
    if o.mode == "table":
        train_table(o.variant, o.group, o.seed, o.runs, o.log_runs, o.out)
    elif o.mode == "fqi":
        train_fqi(o.state, o.data, o.workers, o.out)
    elif o.mode in ("dqn", "ppo"):
        train_net(o.mode, o.group, o.seed, o.steps, o.envs, o.every, o.out)
    elif o.mode == "score":
        score(o.learner, o.path, o.seed, o.out)
    elif o.mode == "ceiling":
        ceiling(o.seed, o.part, o.parts, o.out)
    else:
        summary(o.path, o.out)


if __name__ == "__main__":
    main()
