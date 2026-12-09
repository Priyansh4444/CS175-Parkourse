"""How many tries does the plan table need before it lands each kind of jump?

Trains one fresh table on practice courses, counting every try per jump
shape, and saves a copy at a few points. Then it asks the encyclopedia
survey whether each copy's favourite plan lands each straight jump type.

uv run --locked python -m experiments.e03_encyclopedia.learn_speed --seed 17
"""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path
from random import Random

from experiments.e03_encyclopedia.encyclopedia import HERE, survey
from parkour.jumpgym import plan_learn
from parkour.jumpgym.env import practice_env
from parkour.jumpgym.plans import PlanEnv

CHECKS = (250, 500, 1000, 2000, 4000, 8000, 16000, 30000)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    seed = parser.parse_args().seed
    tries: Counter[tuple[int, ...]] = Counter()
    learn = plan_learn.learn

    def counting_learn(
        table: plan_learn.Table,
        r: plan_learn.Row,
        plan: int,
        reward: float,
        next_row: plan_learn.Row | None,
    ) -> None:
        tries[plan_learn.shape(r)] += 1
        learn(table, r, plan, reward, next_row)

    plan_learn.learn = counting_learn  # count, then learn as usual
    rng, table = Random(seed), plan_learn.Table()
    tries_at: dict[int, Counter[tuple[int, ...]]] = {}
    with tempfile.TemporaryDirectory() as folder:
        copies: dict[str, Path] = {}
        env = PlanEnv(practice_env(2000, seed, Path(folder)))
        try:
            for n in range(1, CHECKS[-1] + 1):
                plan_learn.practice_run(env, table, rng)
                if n in CHECKS:
                    copies[str(n)] = Path(folder) / f"copy-{n}.json"
                    plan_learn.save(copies[str(n)], table, {"runs": n})
                    tries_at[n] = tries.copy()
        finally:
            env.close()
        entries = survey(copies)
    result = [
        {
            "gap": e["gap"],
            "rise": e["rise"],
            "working_plans": e["working_plans"],
            "checks": [
                {
                    "runs": n,
                    "tries": tries_at[n][tuple(e["row"][:5])],
                    "favourite_lands": e["tables"][str(n)]["best_lands"],
                }
                for n in CHECKS
            ],
        }
        for e in entries
        if e["working_plans"]
    ]
    (HERE / "learn-speed.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
