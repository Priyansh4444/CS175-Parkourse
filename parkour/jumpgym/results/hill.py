"""Hill-climbing harness: train the plan Q-table with one change, judge it fairly.

Every variant trains on the same practice courses as plan_learn.py and is
judged every 10,000 runs on the 150 held-out practice courses (chain and
solo, as in ceiling.py) and on Map 1 streaks. The variant name lists its
changes, joined by "-":

  learning:  count  step size max(1/visits, 0.05) instead of 0.1
             decay  epsilon falls from 0.1 to 0.01 over training
             prio   half the runs start on jump shapes the table misses most
             own    the next jump's value uses only that arrival's own row
             lcb    when playing for real, score - K / sqrt(visits)
  actions:   nogo   drop the plans that keep pressing forward in the air
  states:    gap4 / gap10   gap in quarter / tenth blocks (not half blocks)
             ahead          landing distance in quarter blocks, not depth
  sharing:   backoff  an untried plan borrows from the nearest of four
                      ever coarser rows (full, no arrival speed, shape,
                      gap and rise only), not just the shape row

uv run python -m parkour.jumpgym.results.hill --variant lcb --seed 17 --out runs/lcb-17
"""

import argparse
import json
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from math import floor
from pathlib import Path
from random import Random
from typing import Any

from ..env import Seen, map_env, practice_env
from ..jumps import JumpShape, shape_of
from ..plan_learn import ALPHA, EPSILON, GAMMA, Row, Table, save, scores_of, shape
from ..plan_learn import row as plain_row
from ..plans import PLANS, PlanEnv

K = 100.0  # lcb: how strongly a little-tried plan is distrusted (score units)
CHECK_EVERY = 10_000
FLAGS = (
    "count",
    "decay",
    "prio",
    "own",
    "lcb",
    "nogo",
    "gap4",
    "gap10",
    "ahead",
    "backoff",
)


@dataclass(frozen=True)
class Variant:
    count: bool = False
    decay: bool = False
    prio: bool = False
    own: bool = False
    lcb: bool = False
    nogo: bool = False
    gap4: bool = False
    gap10: bool = False
    ahead: bool = False
    backoff: bool = False

    @staticmethod
    def parse(name: str) -> "Variant":
        parts = [p for p in name.split("-") if p != "base"]
        unknown = set(parts) - set(FLAGS)
        if unknown:
            raise ValueError(f"unknown variant parts: {sorted(unknown)}")
        return Variant(**dict.fromkeys(parts, True))

    def allowed(self) -> list[int]:
        return [
            p for p, plan in enumerate(PLANS) if not (self.nogo and plan.air == "go")
        ]

    def row(self, seen: Seen) -> Row:
        r = list(plain_row(seen))
        bins = 10 if self.gap10 else 4 if self.gap4 else 2
        r[1] = floor(seen.gap * bins)
        if self.ahead:
            r[3] = floor(seen.ahead * 4)
        return tuple(r)


class Learner:
    """The plan table plus the variant's extra bookkeeping (visit counts)."""

    def __init__(self, variant: Variant, rng: Random) -> None:
        self.variant, self.rng = variant, rng
        self.table: Table = {}
        self.visits: defaultdict[Row, list[int]] = defaultdict(lambda: [0] * len(PLANS))
        self.allowed = variant.allowed()
        self.epsilon = EPSILON

    def levels(self, r: Row) -> list[Row]:
        """The rows a result updates, finest first; each borrows from the next."""
        if not self.variant.backoff:
            return list(dict.fromkeys((r, shape(r))))
        return list(dict.fromkeys((r, r[:6], shape(r), (r[1], r[2]))))

    def scores(self, r: Row) -> list[float | None]:
        if not self.variant.backoff:
            return scores_of(self.table, r)
        out: list[float | None] = [None] * len(PLANS)
        for key in reversed(self.levels(r)):  # finer levels overwrite coarser
            for p, v in enumerate(self.table.get(key, ())):
                if v is not None:
                    out[p] = v
        return out

    def choose(self, r: Row, explore: bool, rng: Random | None = None) -> int:
        """rng: tie-breaks when judging, kept apart from the training stream."""
        rng = rng or self.rng
        scores = self.scores(r)
        tried = [p for p in self.allowed if scores[p] is not None]
        if explore:
            untried = [p for p in self.allowed if scores[p] is None]
            if untried:
                return rng.choice(untried)
            if rng.random() < self.epsilon:
                return rng.choice(self.allowed)
        if not tried:
            return rng.choice(self.allowed)

        def value(p: int) -> float:
            score = scores[p]
            assert score is not None
            if not self.variant.lcb or explore:
                return score
            own, borrowed = self.visits.get(r), self.visits.get(shape(r))
            n = own[p] if own and own[p] else (borrowed[p] if borrowed else 0)
            return score - (K / n**0.5 if n else 0.0)

        if (self.variant.lcb or self.variant.nogo) and not explore:
            return max(tried, key=value)  # first best, as in the runs reported
        best = max(value(p) for p in tried)
        return rng.choice([p for p in tried if value(p) == best])

    def learn(self, r: Row, plan: int, reward: float, next_row: Row | None) -> None:
        future = 0.0
        if next_row is not None:
            own = self.table.get(next_row) if self.variant.own else None
            pool = (
                own
                if own and any(v is not None for v in own)
                else self.scores(next_row)
            )
            known = [v for p in self.allowed if (v := pool[p]) is not None]
            future = GAMMA * max(known, default=0.0)
        target = reward + future
        for key in self.levels(r):
            scores = self.table.setdefault(key, [None] * len(PLANS))
            visits = self.visits[key]
            visits[plan] += 1
            alpha = max(1 / visits[plan], 0.05) if self.variant.count else ALPHA
            old = scores[plan]
            scores[plan] = target if old is None else old + alpha * (target - old)


def held_out_score(learner: Learner, env: PlanEnv) -> tuple[int, int, int]:
    """Greedy chain from each course's start, and solo from every jump."""
    chain = solo = tries = 0
    rng = Random(0)
    for c, course in enumerate(env.parkour.courses):
        obs, _ = env.reset(options={"course": c, "jump": 1})
        while True:
            plan = learner.choose(
                learner.variant.row(Seen(*map(float, obs))), False, rng
            )
            obs, _, terminated, truncated, info = env.step(plan)
            chain += bool(info["landed"])
            if not info["landed"] or terminated or truncated:
                break
        for j in range(1, len(course)):
            obs, _ = env.reset(options={"course": c, "jump": j})
            plan = learner.choose(
                learner.variant.row(Seen(*map(float, obs))), False, rng
            )
            solo += bool(env.step(plan)[4]["landed"])
            tries += 1
    return chain, solo, tries


def map1_streaks(learner: Learner) -> int:
    env = PlanEnv(map_env("1"))
    total, rng = 0, Random(0)
    try:
        for j in range(1, len(env.parkour.courses[0])):
            obs, _ = env.reset(options={"jump": j})
            while True:
                plan = learner.choose(
                    learner.variant.row(Seen(*map(float, obs))), False, rng
                )
                obs, _, terminated, truncated, info = env.step(plan)
                total += bool(info["landed"])
                if not info["landed"] or terminated or truncated:
                    break
    finally:
        env.close()
    return total


def train(name: str, seed: int, runs: int, out: Path) -> list[dict[str, Any]]:
    variant, rng = Variant.parse(name), Random(seed)
    learner, history = Learner(variant, rng), list[dict[str, Any]]()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        env = PlanEnv(practice_env(2000, seed, Path(a)))
        judge = PlanEnv(practice_env(150, 999, Path(b)))
        courses = env.parkour.courses
        starts: defaultdict[JumpShape, list[tuple[int, int]]] = defaultdict(list)
        for c, course in enumerate(courses):
            for j in range(1, len(course) - 1):
                starts[shape_of(course[j - 1], course[j])].append((c, j))
        miss: defaultdict[JumpShape, float] = defaultdict(lambda: 0.5)
        try:
            for n in range(1, runs + 1):
                if variant.decay:
                    learner.epsilon = max(0.01, EPSILON * (1 - n / runs))
                if variant.prio and rng.random() < 0.5:
                    shapes = list(starts)
                    weights = [miss[s] + 0.05 for s in shapes]
                    c, j = rng.choice(starts[rng.choices(shapes, weights)[0]])
                else:
                    c = rng.randrange(len(courses))
                    j = rng.randint(1, max(len(courses[c]) - 2, 1))
                last = len(courses[c]) - 1
                obs, _ = env.reset(options={"course": c, "jump": j})
                while True:
                    jump = env.parkour.jump
                    r = variant.row(Seen(*map(float, obs)))
                    plan = learner.choose(r, True)
                    obs, reward, terminated, truncated, info = env.step(plan)
                    after = None if terminated else variant.row(Seen(*map(float, obs)))
                    learner.learn(r, plan, reward, after)
                    s = shape_of(courses[c][jump - 1], courses[c][jump])
                    miss[s] = 0.9 * miss[s] + 0.1 * (not info["landed"])
                    done = info["landed"] and info["jump"] == last - 1
                    if terminated or truncated or done:
                        break
                if n % CHECK_EVERY == 0 or n == runs:
                    chain, solo, tries = held_out_score(learner, judge)
                    history.append(
                        {"runs": n, "heldout_chain": chain, "heldout_solo": solo}
                        | {"solo_n": tries, "map1_streaks": map1_streaks(learner)}
                    )
                    print(json.dumps(history[-1]), flush=True)
        finally:
            env.close()
            judge.close()
    save(out / "plans.json", learner.table, {"name": name, "seed": seed})
    (out / "hist.json").write_text(json.dumps(history))
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="base")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--runs", type=int, default=60_000)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    train(options.variant, options.seed, options.runs, options.out)


if __name__ == "__main__":
    main()
