# Stable-Baselines3 and torch internals are untyped here:
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false
"""Where do the missing chain landings go, and what does a decision cost?

On the 150 held-out practice courses (seed 999), every learner plays each
course greedily from jump 1 until its first miss. Each miss is sorted by
trying all 150 plans from the exact state the learner was in:

- choice: some plan lands from here; the learner picked a wrong one.
- set-up: no plan lands from here, but the search got further on this
  course, so an earlier plan left the bot somewhere bad (needs lookahead).
- unavoidable: no plan lands, and the search stopped here too.

Besides the learners, two planners that use the simulator as a model:
- lookahead-1: try plans in the table's order and take the first that lands.
- lookahead-2: also require that some plan then lands the next jump.

Every decision is timed (wall clock, one thread), simulator calls included
for the planners. "solo2" counts, from standing, how many jumps any plan
lands when the plan presses a button every 2 ticks instead of every tick.

uv run --group deep python -m experiments.e08_decisions.gap chain --part 0 --parts 8 \
    --table runs/par/plans.json --out gap-0.json
uv run --group deep python -m experiments.e08_decisions.gap solo2 --part 0 --parts 8 --out solo2-0.json
"""

import argparse
import json
import statistics
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from random import Random
from typing import Any

import torch

from experiments.e06_hard_maps.hard_maps import learners
from parkour.jumpgym.ceiling import held_out, restore
from parkour.jumpgym.env import Observation, Seen
from parkour.jumpgym.hill import Learner, Variant
from parkour.jumpgym.plan_learn import load
from parkour.jumpgym.plans import PLANS, PlanEnv
from parkour.rewards import Frame

Act = Callable[[Observation], int]


def ranked(table: Learner, obs: Observation) -> list[int]:
    """Plans from the table's best score to its worst; untried plans last."""
    scores = table.scores(table.variant.row(Seen(*map(float, obs))))
    return sorted(
        range(len(PLANS)),
        key=lambda p: (scores[p] is None, -(scores[p] or 0.0), p),
    )


def lands(env: PlanEnv, course: int, jump: int, frame: Frame, plan: int) -> bool:
    restore(env, course, jump, frame)
    return bool(env.step(plan)[4]["landed"])


Rank = Callable[[Learner, Observation], list[int]]


def planner(env: PlanEnv, table: Learner, depth: int, rank: Rank = ranked) -> Act:
    """Take the first plan in `rank` order that lands (and, at depth 2, leaves a
    landable next jump), checked in the simulator from the current state."""

    def act(obs: Observation) -> int:
        bot = env.parkour
        course = bot.courses.index(bot.course)
        jump, frame = bot.jump, dict(bot.frame)
        last = len(bot.course) - 1
        fallback = None
        for p in rank(table, obs):
            if not lands(env, course, jump, frame, p):  # type: ignore[arg-type]
                continue
            if depth == 1 or jump == last:
                choice = p
                break
            fallback = p if fallback is None else fallback
            after = dict(bot.frame)
            nxt = rank(table, bot.observe())
            if any(lands(env, course, jump + 1, after, q) for q in nxt):  # type: ignore[arg-type]
                choice = p
                break
        else:
            choice = fallback if fallback is not None else rank(table, obs)[0]
        restore(env, course, jump, frame)  # type: ignore[arg-type]
        return choice

    return act


def play(
    env: PlanEnv, act: Act, course: int, ceiling: dict[str, Any]
) -> tuple[int, str, list[float]]:
    """Greedy chain from jump 1; returns landings, how it ended, decision times."""
    obs, _ = env.reset(options={"course": course, "jump": 1})
    landed, times = 0, []
    while True:
        jump, frame = env.parkour.jump, dict(env.parkour.frame)
        t0 = time.perf_counter()
        plan = act(obs)
        times.append(time.perf_counter() - t0)
        obs, _, terminated, truncated, info = env.step(plan)
        if info["landed"]:
            landed += 1
            if terminated or truncated:
                return landed, "finished", times
            continue
        best = ceiling["ceiling"]
        if any(lands(env, course, jump, frame, p) for p in range(len(PLANS))):  # type: ignore[arg-type]
            kind = "choice"
        elif best >= jump:
            kind = "set-up"
        elif ceiling.get("lower_bound"):
            kind = "unknown"
        else:
            kind = "unavoidable"
        return landed, kind, times


def chain(o: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(1)
    ceilings = json.loads(
        (
            Path(__file__).parents[1] / "e04_deep_rl_and_ceiling" / "optimality.json"
        ).read_text()
    )
    per_course = ceilings["ceiling"]["chain_per_course"]
    table = Learner(Variant.parse(o.variant), Random(0))
    table.table = load(o.table)
    acts, _ = learners(table)
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as d:
        env = held_out(d)
        try:
            acts["Lookahead-1"] = planner(env, table, 1)
            acts["Lookahead-2"] = planner(env, table, 2)
            for name, act in acts.items():
                rows = []
                for c in range(o.part, len(env.parkour.courses), o.parts):
                    landed, kind, times = play(env, act, c, per_course[str(c)])
                    rows.append(
                        {"course": c, "landed": landed, "end": kind}
                        | {"times_us": [round(t * 1e6, 1) for t in times]}
                    )
                out[name] = rows
                print(name, sum(r["landed"] for r in rows), flush=True)
        finally:
            env.close()
    return out


def solo2(o: argparse.Namespace) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as d:
        env = held_out(d)
        env.parkour.step_ticks = 2
        try:
            for c in range(o.part, len(env.parkour.courses), o.parts):
                for j in range(1, len(env.parkour.courses[c])):
                    working = 0
                    for p in range(len(PLANS)):
                        env.reset(options={"course": c, "jump": j})
                        working += bool(env.step(p)[4]["landed"])
                    out.append({"course": c, "jump": j, "working": working})
        finally:
            env.close()
    return out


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
            "ends": ends,
            "decision_us_median": round(statistics.median(times), 1),
            "decision_us_p95": round(sorted(times)[int(0.95 * len(times))], 1),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("chain", "solo2", "summary"))
    parser.add_argument("--table", type=Path)
    parser.add_argument("--variant", default="base")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--files", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    o = parser.parse_args()
    result: Any
    if o.mode == "chain":
        result = chain(o)
    elif o.mode == "solo2":
        result = solo2(o)
    else:
        result = summary(o.files)
    o.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
