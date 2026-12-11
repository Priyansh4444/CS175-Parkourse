"""Buttons vs plans on Maps 1-3, counted as jumps landed with restarts.

Each table plays the map from jump 1. After a miss it restarts, standing on
the next jump's takeoff block, the same rule the live runs and the final
learners use. Simulator only. Replaces the streak-from-every-start count,
where one late miss cuts every streak that started before it.

    uv run --locked python -m experiments.e12_balanced_mix.jumps OUT.json RUNS
"""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from random import Random
from statistics import mean

from parkour.jumpgym import plan_learn
from parkour.jumpgym.env import ParkourEnv, Seen, map_env
from parkour.jumpgym.plans import PlanEnv
from parkour.jumpgym.qtable import QTable, row

SEEDS = (17, 43, 71)


def with_restarts(
    env: ParkourEnv | PlanEnv, jumps: int, act: Callable[[Seen], int]
) -> list[int]:
    """Play every jump once in order; return the jumps missed."""
    misses: list[int] = []
    j = 1
    obs, _ = env.reset(seed=0, options={"jump": 1})
    while j <= jumps:
        obs, _, terminated, truncated, info = env.step(act(Seen(*obs)))
        if info["landed"]:
            j += 1
            if terminated and j <= jumps:  # never expected: finished early
                obs, _ = env.reset(seed=0, options={"jump": j})
        elif terminated or truncated:
            misses.append(j)
            j += 1
            if j <= jumps:
                obs, _ = env.reset(seed=0, options={"jump": j})
    return misses


def buttons(path: Path, m: str) -> list[int]:
    table, rng = QTable.load(path), Random(0)
    env = map_env(m)
    try:
        n = len(env.courses[0]) - 1
        return with_restarts(env, n, lambda s: table.best_button(row(s), rng))
    finally:
        env.close()


def plans(path: Path, m: str) -> list[int]:
    table, rng = plan_learn.load(path), Random(0)
    env = PlanEnv(map_env(m))
    try:
        n = len(env.parkour.courses[0]) - 1
        return with_restarts(
            env, n, lambda s: plan_learn.choose(table, plan_learn.row(s), rng, False)
        )
    finally:
        env.close()


def main() -> None:
    out, runs = Path(sys.argv[1]), Path(sys.argv[2])
    jumps = {"1": 28, "2": 24, "3": 28}
    result: dict[str, object] = {
        "notes": "Simulator. Jumps landed playing each map once from jump 1, "
        "restarting on the next block after a miss. Buttons: 600k runs. "
        "Plans: 60k runs. Kept copy best on Map 1.",
        "jumps": jumps,
    }
    for name, score in (("buttons", buttons), ("plans", plans)):
        per_seed: dict[str, dict[str, dict[str, object]]] = {}
        landed: dict[str, list[int]] = {m: [] for m in jumps}
        for s in SEEDS:
            misses = {m: score(runs / f"{name}-{s}.json", m) for m in jumps}
            per_seed[str(s)] = {
                m: {"landed": jumps[m] - len(x), "misses": x} for m, x in misses.items()
            }
            for m, x in misses.items():
                landed[m].append(jumps[m] - len(x))
            print(name, s, {m: jumps[m] - len(x) for m, x in misses.items()})
        result[name] = per_seed
        result[f"{name}_pct"] = [round(100 * mean(landed[m]) / jumps[m]) for m in jumps]
    out.write_text(json.dumps(result, indent=1))
    print(result["buttons_pct"], result["plans_pct"])


if __name__ == "__main__":
    main()
