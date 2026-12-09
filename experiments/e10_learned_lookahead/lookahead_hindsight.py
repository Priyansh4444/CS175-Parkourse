# scikit-learn ships no type stubs:
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportMissingTypeStubs=false
"""Learn Lookahead-2's check itself: "after this plan lands, can any plan land the next jump?"

lookahead_learned.py's model scores a predicted landing with the landing
classifier's best chance for the next jump. That value is nearly 1 almost
everywhere, so it barely separates good landings from set-up traps. Here the
simulator (on training courses only, while collecting data) labels it
directly: at each practice landing, try plans in the landing classifier's
order until one lands the next jump (all 150 if none does).

Practice runs choose uniformly among the landing classifier's top TOP plans,
the same candidates the agents rank at decision time. Each jump keeps
(seen, next-jump geometry, plan, landed, next_landable, after, after's
next-jump geometry). Three learned scorers, none calling the simulator:

- "Hindsight: joint": one classifier P(land and next landable | seen, next, plan).
- "Hindsight: split": P(land | seen, plan) from lookahead_learned (more data)
  times P(next landable | seen, next, plan, landed).
- "Hindsight: model": P(land) times P(landable | predicted landing state),
  the landing state from lookahead_learned's regressor (model-based).

D=/home/pronsh/School/parkour-runs/lookahead-20261209
uv run --locked --group deep python -m experiments.e10_learned_lookahead.lookahead_hindsight \
    collect --part 0 --parts 5 --runs 4000 --dir $D     # one per part
uv run --locked --group deep python -m experiments.e10_learned_lookahead.lookahead_hindsight fit --dir $D
then score with lookahead_learned chain --agents "Hindsight: joint,...".
"""

import argparse
import json
import pickle
import tempfile
from pathlib import Path
from random import Random
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from parkour.jumpgym.env import practice_env
from parkour.jumpgym.plans import PLANS, PlanEnv
from parkour.jumpgym.ceiling import restore
from experiments.e08_decisions.gap import Act
from experiments.e10_learned_lookahead.lookahead_learned import (
    TRAIN_COURSES,
    TRAIN_SEED,
    Array,
    Model,
    features_now,
    next_features,
    with_plans,
)

TOP = 20


def collect(runs: int, seed: int, folder: Path) -> dict[str, Array]:
    model = Model(folder)
    rng = Random(seed)
    fields = ("seen", "seen_next", "plan", "landed", "next_landable")
    fields += ("after", "after_next", "tries")
    keep: dict[str, list[Any]] = {k: [] for k in fields}
    with tempfile.TemporaryDirectory() as d:
        env = PlanEnv(practice_env(TRAIN_COURSES, TRAIN_SEED, Path(d)))
        bot = env.parkour
        try:
            for _ in range(runs):
                course = rng.randrange(len(bot.courses))
                last = len(bot.courses[course]) - 1
                obs, _ = env.reset(
                    options={"course": course, "jump": rng.randint(1, last)}
                )
                while True:
                    p = model.p_land(np.asarray(obs, dtype=np.float32)[None])[0]
                    plan = int(rng.choice(list(np.argsort(-p)[:TOP])))
                    before, jump = features_now(env), bot.jump
                    after, _, terminated, truncated, info = env.step(plan)
                    landable, tries = -1, 0
                    if info["landed"] and not terminated:
                        frame = dict(bot.frame)
                        q = model.p_land(np.asarray(after, dtype=np.float32)[None])[0]
                        landable = 0
                        for nxt in np.argsort(-q):
                            restore(env, course, jump + 1, frame)  # type: ignore[arg-type]
                            tries += 1
                            if env.step(int(nxt))[4]["landed"]:
                                landable = 1
                                break
                        restore(env, course, jump + 1, frame)  # type: ignore[arg-type]
                    elif info["landed"]:
                        landable = 1  # the course is finished
                    for k, value in (
                        ("seen", obs),
                        ("seen_next", before),
                        ("plan", plan),
                        ("landed", info["landed"]),
                        ("next_landable", landable),
                        ("after", after),
                        ("after_next", features_now(env)),
                        ("tries", tries),
                    ):
                        keep[k].append(value)
                    obs = after
                    if terminated or truncated or not info["landed"]:
                        break
        finally:
            env.close()
    return {k: np.array(v, dtype=np.float32) for k, v in keep.items()}


def classifier(x: Array, y: Array) -> HistGradientBoostingClassifier:
    clf = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.1, max_leaf_nodes=63, random_state=TRAIN_SEED
    )
    return clf.fit(x, y.astype(np.int64))


def fit(folder: Path) -> None:
    parts = [dict(np.load(f)) for f in sorted(folder.glob("hind-*.npz"))]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    plans = d["plan"].astype(np.int64)
    both = np.hstack([d["seen"], d["seen_next"]])
    landed = d["landed"] > 0
    joint = landed & (d["next_landable"] > 0)
    models = {
        "joint": classifier(with_plans(both, plans), joint.astype(np.float32)),
        "split": classifier(
            with_plans(both[landed], plans[landed]), d["next_landable"][landed]
        ),
        # Value of a landing state: can any plan land the next jump from it?
        "value": classifier(
            np.hstack([d["after"], d["after_next"]])[landed & (d["tries"] > 0)],
            d["next_landable"][landed & (d["tries"] > 0)],
        ),
    }
    (folder / "hindsight.pkl").write_bytes(pickle.dumps(models))
    stats = {
        "jumps": len(plans),
        "landed": int(landed.sum()),
        "next_unlandable": int((landed & (d["next_landable"] == 0)).sum()),
        "label_plan_steps": int(d["tries"].sum()),
    }
    (folder / "hindsight-stats.json").write_text(json.dumps(stats))
    print(json.dumps(stats))


def hindsight_act(model: Model, folder: Path, env: PlanEnv, score: str) -> Act:
    models: dict[str, HistGradientBoostingClassifier] = pickle.loads(
        (folder / "hindsight.pkl").read_bytes()
    )
    every = np.arange(len(PLANS))

    def act(obs: Array) -> int:
        nxt = features_now(env)
        x = np.concatenate([obs, nxt]).astype(np.float32)[None]
        p = model.p_land(np.asarray(obs, dtype=np.float32)[None])[0]
        if score == "joint":
            # Only the plans practice chose among: over all 150 the joint
            # classifier extrapolates to plans it never saw (chain 117).
            cand = np.argsort(-p)[:TOP]
            xs = with_plans(np.repeat(x, len(cand), axis=0), cand)
            return int(cand[int(np.argmax(models["joint"].predict_proba(xs)[:, 1]))])
        if nxt[0] == 0:
            return int(np.argmax(p))
        if score == "split":
            xs = with_plans(np.repeat(x, len(PLANS), axis=0), every)
            v = models["split"].predict_proba(xs)[:, 1]
            return int(np.argmax(p * v))
        cand = np.argsort(-p)[:30]
        after = model.landing(obs, nxt)[cand]
        nn = next_features(env.parkour.course, env.parkour.jump + 1)
        xa = np.hstack([after, np.repeat(nn[None], len(cand), axis=0)])
        v = models["value"].predict_proba(xa)[:, 1]
        return int(cand[int(np.argmax(p[cand] * v))])

    return act


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "fit"))
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--runs", type=int, default=4000)
    o = parser.parse_args()
    if o.mode == "collect":
        data = collect(o.runs, 50_000 + o.part, o.dir)
        np.savez_compressed(o.dir / f"hind-{o.part}.npz", allow_pickle=False, **data)
        print(
            json.dumps({"jumps": len(data["plan"]), "tries": int(data["tries"].sum())})
        )
    else:
        fit(o.dir)


if __name__ == "__main__":
    main()
