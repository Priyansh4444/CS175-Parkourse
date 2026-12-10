"""Score the Q-table trained on the balanced jump mix, and read one of its rows.

table: the table's greedy plan on fresh courses (seed 5151) and on Maps 1-3
with the live protocol (restart on the next block after a miss), the same
scoring e11 gives the DQN copies.

row: one row of the table (its best plans, its worst, and how often each was
tried), plus how many of the table's (row, plan) cells were ever tried.

uv run --group deep python -m experiments.e12_balanced_mix.score table OUT.json RUNS/table-17
uv run --group deep python -m experiments.e12_balanced_mix.score row OUT.json RUNS/table-17 1,6,0,1,1,1,0,0
"""

import json
import sys
from pathlib import Path
from random import Random

from experiments.e09_geometry_transfer.transfer import describe
from experiments.e11_dqn_plus.score import maps
from parkour.jumpgym.deep import score_practice
from parkour.jumpgym.env import Observation, Seen
from parkour.jumpgym.hill import Learner, Variant
from parkour.jumpgym.plan_learn import load
from parkour.jumpgym.plans import PLANS


def table(dest: Path, run: Path) -> None:
    learner = Learner(Variant.parse("count"), Random(0))
    learner.table = load(run / "plans.json")
    rng = Random(0)

    def act(obs: Observation) -> int:
        return learner.choose(learner.variant.row(Seen(*map(float, obs))), False, rng)

    out = {"fresh_5151": score_practice(act, "plans", seed=5151)} | maps(act)
    print(json.dumps(out), flush=True)
    dest.write_text(json.dumps(out, indent=1))


def row(dest: Path, run: Path, key: str) -> None:
    own: list[float | None] = load(run / "plans.json")[tuple(map(int, key.split(",")))]
    visits: dict[str, list[int]] = json.loads((run / "visits.json").read_text())
    full = {k: v for k, v in visits.items() if k.count(",") == 7}
    tried = sum(n > 0 for v in full.values() for n in v)
    tried_plans = [
        (s, p) for p, s in enumerate(own) if s is not None and visits[key][p] > 0
    ]
    tried_plans.sort(reverse=True)
    plans = [
        {"plan": p, "words": describe(PLANS[p]), "score": s, "tries": visits[key][p]}
        for s, p in tried_plans
    ]
    out = {
        "row": key,
        "plans_tried": len(plans),
        "top": plans[:3],
        "worst": plans[-1],
        "rows": len(full),
        "cells": len(full) * len(PLANS),
        "cells_tried": tried,
    }
    print(json.dumps(out, indent=1))
    dest.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        row(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
