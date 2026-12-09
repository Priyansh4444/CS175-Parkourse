"""Train the plan Q-table with many workers at once, then merge what they learned.

Each round, every worker plays `--round` practice runs on its own simulator
with its own copy of the table, and sends back the rows it touched. The rows are
merged by visit-weighted averaging: a score is the average of the workers'
scores, weighted by how many new tries each worker gave it. Visit counts add
up. Then every worker gets the merged rows, so all copies match again
before the next round. This is synchronous parallel Q-learning: the same update rule as
hill.py, only with more practice per minute. (A worker's choices use a table
at most one round old; Q-learning learns from any behaviour, so this only
changes which plans get explored.)

Courses: "same" gives every worker the 2,000 practice courses hill.py uses;
"own" gives each worker its own 2,000, so more workers also means more
different jumps.

Judged like hill.py: held-out practice (seed 999) chain and solo, plus Map 1.

uv run python -m experiments.e05_parallel_table.parallel --variant count --workers 14 \
    --runs 1200000 --out runs/par-count
"""

import argparse
import json
import multiprocessing as mp
import tempfile
import time
from pathlib import Path
from random import Random
from typing import Any

from parkour.jumpgym.env import Seen, practice_env
from parkour.jumpgym.hill import Learner, Variant, held_out_score, map1_streaks
from parkour.jumpgym.plan_learn import EPSILON, Row, save
from parkour.jumpgym.plans import PLANS, PlanEnv

Scores = list[float | None]
Rows = dict[Row, tuple[Scores, list[int]]]

_worker: dict[str, Any] = {}


def _start(variant: str, course_seed: int, seed: int, folder: str) -> None:
    """Runs once in each worker process: its own simulator and table copy."""
    env = PlanEnv(practice_env(2000, course_seed, Path(tempfile.mkdtemp(dir=folder))))
    _worker.update(env=env, learner=Learner(Variant.parse(variant), Random(seed)))


def practise(job: tuple[Rows, int, float]) -> tuple[Rows, int]:
    """Take the rows merged last round, play `runs` runs, return touched rows."""
    merged, runs, epsilon = job
    env: PlanEnv = _worker["env"]
    learner: Learner = _worker["learner"]
    variant = learner.variant
    learner.epsilon = epsilon
    for r, (scores, visits) in merged.items():
        learner.table[r] = list(scores)
        learner.visits[r] = list(visits)
    before = {r: list(v) for r, v in learner.visits.items()}
    courses, rng, steps = env.parkour.courses, learner.rng, 0
    for _ in range(runs):
        c = rng.randrange(len(courses))
        j = rng.randint(1, max(len(courses[c]) - 2, 1))
        last = len(courses[c]) - 1
        obs, _ = env.reset(options={"course": c, "jump": j})
        while True:
            r = variant.row(Seen(*map(float, obs)))
            plan = learner.choose(r, True)
            obs, reward, terminated, truncated, info = env.step(plan)
            steps += 1
            after = None if terminated else variant.row(Seen(*map(float, obs)))
            learner.learn(r, plan, reward, after)
            done = info["landed"] and info["jump"] == last - 1
            if terminated or truncated or done:
                break
    touched = {
        r: (
            learner.table[r],
            [n - b for n, b in zip(v, before.get(r, [0] * len(v)), strict=True)],
        )
        for r, v in learner.visits.items()
        if v != before.get(r)
    }
    return touched, steps


def merge(learner: Learner, results: list[Rows]) -> Rows:
    """Visit-weighted average of the workers' scores; visit counts add up.

    Returns the merged rows, to send back to every worker."""
    changed = {r for rows in results for r in rows}
    for r in changed:
        scores = learner.table.setdefault(r, [None] * len(PLANS))
        visits = learner.visits[r]
        for p in range(len(PLANS)):
            new = [(rows[r][0][p], rows[r][1][p]) for rows in results if r in rows]
            new = [(s, n) for s, n in new if n and s is not None]
            if not new:
                continue
            weight = sum(n for _, n in new)
            scores[p] = sum(s * n for s, n in new) / weight
            visits[p] += weight
    return {r: (learner.table[r], learner.visits[r]) for r in changed}


def train(
    name: str,
    seed: int,
    workers: int,
    runs: int,
    per_round: int,
    courses: str,
    check_every: int,
    out: Path,
) -> list[dict[str, Any]]:
    variant = Variant.parse(name)
    if variant.prio:
        raise ValueError("prio is not supported in parallel training")
    learner = Learner(variant, Random(seed))
    out.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    done = steps = 0
    started = time.time()
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as b:
        ctx = mp.get_context("fork")
        pools = [
            ctx.Pool(
                1,
                _start,
                (
                    name,
                    seed if courses == "same" else seed * 1000 + w,
                    seed * 1000 + w,
                    folder,
                ),
            )
            for w in range(workers)
        ]
        judge = PlanEnv(practice_env(150, 999, Path(b)))
        try:
            merged: Rows = {}
            while done < runs:
                epsilon = (
                    max(0.01, EPSILON * (1 - done / runs)) if variant.decay else EPSILON
                )
                jobs = [
                    pool.apply_async(practise, ((merged, per_round, epsilon),))
                    for pool in pools
                ]
                results = [job.get() for job in jobs]
                merged = merge(learner, [rows for rows, _ in results])
                steps += sum(s for _, s in results)
                before, done = done, done + per_round * workers
                if done // check_every > before // check_every or done >= runs:
                    chain, solo, tries = held_out_score(learner, judge)
                    history.append(
                        {"runs": done, "steps": steps}
                        | {"minutes": round((time.time() - started) / 60, 1)}
                        | {
                            "heldout_chain": chain,
                            "heldout_solo": solo,
                            "solo_n": tries,
                        }
                        | {"map1_streaks": map1_streaks(learner)}
                        | {"rows": len(learner.table)}
                    )
                    print(json.dumps(history[-1]), flush=True)
                    (out / "hist.json").write_text(json.dumps(history))
        finally:
            for pool in pools:
                pool.terminate()
            judge.close()
    notes: dict[str, object] = {"name": name, "seed": seed}
    notes |= {"workers": workers, "courses": courses}
    save(out / "plans.json", learner.table, notes)
    visits = {",".join(map(str, r)): v for r, v in learner.visits.items()}
    (out / "visits.json").write_text(json.dumps(visits))
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="base")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--runs", type=int, default=1_200_000)
    parser.add_argument(
        "--round", type=int, default=1000, help="runs per worker per round"
    )
    parser.add_argument("--courses", choices=("same", "own"), default="own")
    parser.add_argument("--check-every", type=int, default=100_000)
    parser.add_argument("--out", type=Path, required=True)
    o = parser.parse_args()
    train(
        o.variant, o.seed, o.workers, o.runs, o.round, o.courses, o.check_every, o.out
    )


if __name__ == "__main__":
    main()
