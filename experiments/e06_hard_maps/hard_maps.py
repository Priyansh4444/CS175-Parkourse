# Stable-Baselines3 and torch internals are untyped here:
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false
"""Read the plan table like an encyclopedia, then build hard maps from it.

1. For every jump shape the practice courses use (gap, side, rise, landing
   size), stand the bot on a 1x1 block, look up its row, and read:
   - value: the best score in the row, the table's own guess of how the jump
     goes (+100 land, -100 fall, minus time);
   - tries: how many practice tries that row has (visits.json);
   - working: how many of the 150 plans really land it (a search);
   - whether the table's own pick lands it.
2. Hard maps: chain the landable shapes the table rates lowest, with random
   turns. Easy maps: the shapes it rates highest. Score every learner on
   them, plus random practice courses and, as the fair baseline, random
   practice-mix courses of landable shapes only ("landable").

uv run --group deep python -m experiments.e06_hard_maps.hard_maps \
    --table runs/par/plans.json --visits runs/par/visits.json --out hard.json
"""

import argparse
import json
import pickle
import tempfile
from collections.abc import Callable
from pathlib import Path
from random import Random
from typing import Any

import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from parkour.jumpgym.deep_train import greedy as net_greedy
from parkour.jumpgym.deep_train import make_env
from parkour.jumpgym.env import Observation, ParkourEnv, Seen
from parkour.jumpgym.fqi import greedy as tree_greedy
from parkour.jumpgym.hill import Learner, Variant
from parkour.jumpgym.jumps import (
    CATALOG,
    JumpShape,
    place,
    practice_course,
    practice_shape,
    too_close,
    write_platforms,
)
from parkour.jumpgym.plan_learn import load
from parkour.jumpgym.plans import PLANS, PlanEnv
from parkour.rewards import Platform

SIZES = ((1, 1), (2, 1), (1, 2))  # landing length x width, as in practice
Spec = tuple[JumpShape, int, int]
Act = Callable[[Observation], int]
RUNS = Path("/home/pronsh/School/parkour-runs")


def env_for(courses: list[list[Platform]], folder: Path) -> PlanEnv:
    path = (folder / f"courses-{len(courses)}-{id(courses)}.csv").resolve()
    write_platforms(path, [b for c in courses for b in c])
    return PlanEnv(ParkourEnv(courses, str(path)))


def course_of(specs: list[Spec], rng: Random, x: float) -> list[Platform]:
    """Chain the jumps in order, turning at random but never overlapping."""
    course = [Platform(x, x + 1, 0, 1, 100)]
    heading = 0
    for shape, length, width in specs:
        if rng.random() < 0.5:
            shape = JumpShape(shape.gap, -shape.side, shape.rise)
        for turn in rng.sample((0, 1, -1), 3):
            landing = place(course[-1], shape, heading + turn, length, width)
            if not any(too_close(landing, old) for old in course[:-1]):
                course.append(landing)
                heading += turn
                break
    return course


def learners(
    table: Learner, dqn_copy: Path | None = None, ppo_copy: Path | None = None
) -> tuple[dict[str, Act], Callable[[Observation], float]]:
    """Greedy policies of the saved learners, and DQN's best Q-value.

    With `dqn_copy` (a folder holding model.zip and normalize.pkl), only the
    Q-table and that DQN copy (plus `ppo_copy`, if given); otherwise the e04
    DQN, PPO and trees.
    """
    folder = tempfile.mkdtemp()
    deep = RUNS / "jumpgym-deep-20261208"
    acts: dict[str, Act] = {}
    rng = Random(0)
    acts["Q-table"] = lambda o: table.choose(
        table.variant.row(Seen(*map(float, o))), False, rng
    )
    norms = {}
    nets = (
        (("DQN", DQN, dqn_copy),)
        + ((("PPO", PPO, ppo_copy),) if ppo_copy is not None else ())
        if dqn_copy is not None
        else (
            ("DQN", DQN, deep / "dqn-plans-17"),
            ("PPO", PPO, deep / "ppo-plans-43"),
        )
    )
    for name, algo, run in nets:
        norm = VecNormalize.load(
            str(run / "normalize.pkl"),
            DummyVecEnv([lambda: make_env("plans", 0, folder)]),
        )
        norm.training = False
        model = algo.load(run / "model.zip")  # pyright: ignore[reportUnknownMemberType]
        acts[name] = net_greedy(model, norm)
        norms[name] = (model, norm)
    if dqn_copy is None:
        trees = pickle.loads((deep / "fqi-17" / "model.pkl").read_bytes())
        acts["Trees"] = tree_greedy(trees, "raw")
    dqn, dqn_norm = norms["DQN"]

    def dqn_value(obs: Observation) -> float:
        x = torch.as_tensor(dqn_norm.normalize_obs(obs[None]), dtype=torch.float32)
        with torch.no_grad():
            q = dqn.q_net(x)  # pyright: ignore[reportAttributeAccessIssue]
        return float(q.max()) / 0.01  # back to the +-100 reward scale

    return acts, dqn_value


def encyclopedia(
    table: Learner,
    visits: dict[str, list[int]],
    acts: dict[str, Act],
    dqn_value: Callable[[Observation], float],
    folder: Path,
) -> list[dict[str, Any]]:
    specs = [(s, length, width) for s in CATALOG for length, width in SIZES]
    courses = [
        [
            start := Platform(500 * n, 500 * n + 1, 0, 1, 100),
            place(start, s, 0, length, width),
        ]
        for n, (s, length, width) in enumerate(specs)
    ]
    env = env_for(courses, folder)
    out = []
    try:
        for c, (shape, length, width) in enumerate(specs):
            obs, _ = env.reset(options={"course": c, "jump": 1})
            r = table.variant.row(Seen(*map(float, obs)))
            scores = table.scores(r)
            known = [(v, p) for p, v in enumerate(scores) if v is not None]
            value, pick = max(known) if known else (None, None)
            own = table.table.get(r)
            tried = sum(visits.get(",".join(map(str, r)), [])) if own else 0
            dqn_v = dqn_value(obs)
            working, lands = 0, {}
            for p in range(len(PLANS)):
                env.reset(options={"course": c, "jump": 1})
                working += bool(env.step(p)[4]["landed"])
            for name, act in acts.items():
                obs, _ = env.reset(options={"course": c, "jump": 1})
                lands[name] = bool(env.step(act(obs))[4]["landed"])
            out.append(
                {"gap": shape.gap, "side": shape.side, "rise": shape.rise}
                | {"length": length, "width": width, "row": list(r)}
                | {"value": value, "plan": pick, "own_row": own is not None}
                | {"tries": tried, "dqn_value": round(dqn_v, 1), "working": working}
                | {"lands": lands}
            )
    finally:
        env.close()
    return out


def chain_and_solo(env: PlanEnv, act: Act) -> dict[str, int]:
    chain = solo = tries = 0
    for c, course in enumerate(env.parkour.courses):
        obs, _ = env.reset(options={"course": c, "jump": 1})
        while True:
            obs, _, terminated, truncated, info = env.step(act(obs))
            chain += bool(info["landed"])
            if not info["landed"] or terminated or truncated:
                break
        for j in range(1, len(course)):
            obs, _ = env.reset(options={"course": c, "jump": j})
            solo += bool(env.step(act(obs))[4]["landed"])
            tries += 1
    return {"chain": chain, "solo": solo, "jumps": tries}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--visits", type=Path, required=True)
    parser.add_argument("--variant", default="base")
    parser.add_argument("--pick", type=int, default=15, help="shapes per pool")
    parser.add_argument("--courses", type=int, default=40)
    parser.add_argument(
        "--dqn", type=Path, help="score this DQN copy, without PPO and the trees"
    )
    parser.add_argument("--ppo", type=Path, help="with --dqn: also score this PPO copy")
    parser.add_argument("--out", type=Path, required=True)
    o = parser.parse_args()
    torch.set_num_threads(2)
    table = Learner(Variant.parse(o.variant), Random(0))
    table.table = load(o.table)
    visits = json.loads(o.visits.read_text())
    acts, dqn_value = learners(table, o.dqn, o.ppo)
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        book = encyclopedia(table, visits, acts, dqn_value, folder)
        landable = [e for e in book if e["working"] > 0 and e["value"] is not None]
        landable.sort(key=lambda e: e["value"])
        pools = {"hard": landable[: o.pick], "easy": landable[-o.pick :]}
        results: dict[str, Any] = {"encyclopedia": book, "pools": {}, "scores": {}}
        rng = Random(2026)
        sets: dict[str, list[list[Platform]]] = {}
        for name, pool in pools.items():
            results["pools"][name] = [
                {k: e[k] for k in ("gap", "side", "rise", "length", "width", "value")}
                for e in pool
            ]
            specs = [
                (JumpShape(e["gap"], e["side"], e["rise"]), e["length"], e["width"])
                for e in pool
            ]
            sets[name] = [
                course_of([rng.choice(specs) for _ in range(8)], rng, 500 * n)
                for n in range(o.courses)
            ]
        sets["random"] = [
            practice_course(Random(7_000 + n), 8, x=500 * n) for n in range(o.courses)
        ]
        # The fair baseline: practice-mix jumps, but only shapes some plan can land,
        # since the hard pool holds only landable shapes.
        works = {
            (e["gap"], e["side"], e["rise"], e["length"], e["width"]): e["working"]
            for e in book
        }
        lrng = Random(9_000)

        def landable_spec() -> Spec:
            while True:
                shape = practice_shape(lrng)
                length, width = lrng.choice(((1, 1), (1, 1), (1, 1), (2, 1), (1, 2)))
                if works[(shape.gap, shape.side, shape.rise, length, width)] > 0:
                    return shape, length, width

        sets["landable"] = [
            course_of([landable_spec() for _ in range(8)], lrng, 500 * n)
            for n in range(o.courses)
        ]
        results["courses"] = {
            k: [[[p.min_x, p.max_x, p.min_z, p.max_z, p.top_y] for p in c] for c in v]
            for k, v in sets.items()
        }
        for name, courses in sets.items():
            env = env_for(courses, folder)
            try:
                results["scores"][name] = {
                    who: chain_and_solo(env, act) for who, act in acts.items()
                }
            finally:
                env.close()
            print(name, json.dumps(results["scores"][name]), flush=True)
    o.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
