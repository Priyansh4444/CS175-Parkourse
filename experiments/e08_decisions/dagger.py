# scikit-learn is untyped here:
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingTypeStubs=false
"""Copy the lookahead planner into fast learners (DAgger, Ross et al. 2011).

Lookahead-2 (results/gap.py) checks plans in the simulator before choosing,
so it lands about as many jumps in a row as the full search, but each
decision costs milliseconds and needs the simulator. Here fast students
learn to copy its choices:

- table student: one plan per table row (the planner's most common choice
  in that row; the plan table's own pick where the planner never went).
  Same speed as the Q-table, same rows.
- tree student: an extra-trees classifier on the raw measurements.

Round 0 records the states the planner itself visits on training practice
courses (a fresh seed, never the held-out 999). Each later round lets the
newest tree student drive, asks the planner what it would have done in every
state the student reaches, and retrains on all the data so far. That is the
DAgger fix for imitation's compounding errors.

uv run --group deep python -m experiments.e08_decisions.dagger collect --round 0 --part 0 --parts 12 --table T --dir D
uv run --group deep python -m experiments.e08_decisions.dagger train --round 0 --table T --dir D
uv run --group deep python -m experiments.e08_decisions.dagger eval --round 0 --part 0 --parts 10 --table T --dir D
"""

import argparse
import json
import pickle
import tempfile
from collections import Counter
from pathlib import Path
from random import Random
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

from experiments.e08_decisions.gap import Act, planner, play
from parkour.jumpgym.ceiling import held_out
from parkour.jumpgym.env import Observation, Seen, practice_env
from parkour.jumpgym.hill import Learner, Variant
from parkour.jumpgym.plan_learn import load
from parkour.jumpgym.plans import PlanEnv

TRAIN_SEED, COURSES = 31_337, 600


def teacher_and_table(o: argparse.Namespace, env: PlanEnv) -> tuple[Learner, Act]:
    table = Learner(Variant.parse("base"), Random(0))
    table.table = load(o.table)
    return table, planner(env, table, 2)


def tree_act(model: ExtraTreesClassifier) -> Act:
    def act(obs: Observation) -> int:
        return int(model.predict(np.asarray(obs, dtype=np.float32)[None])[0])

    return act


def collect(o: argparse.Namespace) -> None:
    """Roll out the driver on training courses; label each state with the planner."""
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as d:
        env = PlanEnv(practice_env(COURSES, TRAIN_SEED + o.round, Path(d)))
        try:
            _, teacher = teacher_and_table(o, env)
            driver = teacher
            if o.round > 0:
                model = pickle.loads((o.dir / f"trees-{o.round - 1}.pkl").read_bytes())
                driver = tree_act(model)
            for c in range(o.part, COURSES, o.parts):
                obs, _ = env.reset(options={"course": c, "jump": 1})
                while True:
                    label = teacher(obs)
                    rows.append({"obs": [float(v) for v in obs], "plan": label})
                    plan = label if o.round == 0 else driver(obs)
                    obs, _, terminated, truncated, info = env.step(plan)
                    if not info["landed"] or terminated or truncated:
                        break
        finally:
            env.close()
    (o.dir / f"data-{o.round}-{o.part}.json").write_text(json.dumps(rows))
    print("states", len(rows), flush=True)


def dataset(o: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for k in range(o.round + 1):
        for f in sorted(o.dir.glob(f"data-{k}-*.json")):
            rows.extend(json.loads(f.read_text()))
    return rows


def train(o: argparse.Namespace) -> None:
    rows = dataset(o)
    x = np.asarray([r["obs"] for r in rows], dtype=np.float32)
    y = np.asarray([r["plan"] for r in rows])
    model = ExtraTreesClassifier(n_estimators=50, min_samples_leaf=2, random_state=0)
    model.fit(x, y)
    (o.dir / f"trees-{o.round}.pkl").write_bytes(pickle.dumps(model))
    table = Learner(Variant.parse("base"), Random(0))
    votes: dict[str, Counter[int]] = {}
    for r in rows:
        key = ",".join(map(str, table.variant.row(Seen(*r["obs"]))))
        votes.setdefault(key, Counter())[r["plan"]] += 1
    best = {k: v.most_common(1)[0][0] for k, v in votes.items()}
    (o.dir / f"table-{o.round}.json").write_text(json.dumps(best))
    print("states", len(rows), "rows", len(best), flush=True)


def evaluate(o: argparse.Namespace) -> None:
    ceilings = json.loads(
        (
            Path(__file__).parents[1] / "e04_deep_rl_and_ceiling" / "optimality.json"
        ).read_text()
    )
    per_course = ceilings["ceiling"]["chain_per_course"]
    model = pickle.loads((o.dir / f"trees-{o.round}.pkl").read_bytes())
    copied: dict[str, int] = json.loads((o.dir / f"table-{o.round}.json").read_text())
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as d:
        env = held_out(d)
        try:
            table, _ = teacher_and_table(o, env)
            rng = Random(0)

            def table_student(obs: Observation) -> int:
                r = table.variant.row(Seen(*map(float, obs)))
                plan = copied.get(",".join(map(str, r)))
                return plan if plan is not None else table.choose(r, False, rng)

            for name, act in (
                ("table student", table_student),
                ("tree student", tree_act(model)),
            ):
                rows = []
                for c in range(o.part, len(env.parkour.courses), o.parts):
                    landed, kind, times = play(env, act, c, per_course[str(c)])
                    rows.append(
                        {"course": c, "landed": landed, "end": kind}
                        | {"times_us": [round(t * 1e6, 1) for t in times]}
                    )
                out[name] = rows
        finally:
            env.close()
    (o.dir / f"eval-{o.round}-{o.part}.json").write_text(json.dumps(out))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "train", "eval"))
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--dir", type=Path, required=True)
    o = parser.parse_args()
    o.dir.mkdir(parents=True, exist_ok=True)
    {"collect": collect, "train": train, "eval": evaluate}[o.mode](o)


if __name__ == "__main__":
    main()
