# Stable-Baselines3 and torch internals are untyped here:
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false
"""Landable-only scoring (sim, seed 999, 150 validation courses).
Each agent plays its own chain; at every decision we try all 150 plans from the exact state.
Decisions where no plan lands (impossible jump or bad set-up) are skipped: the bot restarts
standing on the next block, as after any miss. We count only wrong choices: some plan lands,
the agent's plan does not. For the tables, each wrong choice is sorted by what the row knew."""

import argparse
import json
import tempfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from random import Random

import torch

from experiments.e06_hard_maps.hard_maps import learners
from experiments.e08_decisions.gap import lands
from parkour.jumpgym.ceiling import held_out
from parkour.jumpgym.env import Observation, Seen
from parkour.jumpgym.hill import Learner, Variant
from parkour.jumpgym.plan_learn import load
from parkour.jumpgym.plans import PLANS

torch.set_num_threads(1)
RUNS = Path("/home/pronsh/School/parkour-runs/jumpgym-parallel-20261208")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=Path)
parser.add_argument("--table", type=Path, help="a step-1/visits table to score alone")
parser.add_argument("--dqn", type=Path, help="the DQN copy to score with it")
parser.add_argument("--ppo", type=Path, help="a PPO copy to score as well")
o = parser.parse_args()
tables: dict[str, Learner] = {}
for name, path, var in (
    (("Q-table (step 1/visits)", o.table, "count"),)
    if o.table
    else (
        ("Q-table (step 0.1)", RUNS / "base-own-1.2m/plans.json", "base"),
        ("Q-table (step 1/visits)", RUNS / "count-own-1.2m/plans.json", "count"),
    )
):
    t = Learner(Variant.parse(var), Random(0))
    t.table = load(path)
    tables[name] = t
acts, _ = learners(next(iter(tables.values())), o.dqn, o.ppo)
rng = Random(0)


def greedy(t: Learner) -> Callable[[Observation], int]:
    def act(o: Observation) -> int:
        return t.choose(t.variant.row(Seen(*map(float, o))), False, rng)

    return act


agents = {n: greedy(t) for n, t in tables.items()}
agents["DQN"] = acts["DQN"]
if "PPO" in acts:
    agents["PPO"] = acts["PPO"]
out = {}
with tempfile.TemporaryDirectory() as d:
    env = held_out(d)
    for name, act in agents.items():
        tab = tables.get(name)
        c = Counter()
        rows = []
        for course in range(len(env.parkour.courses)):
            n = len(env.parkour.courses[course]) - 1
            obs, _ = env.reset(options={"course": course, "jump": 1})
            j = 1
            while j <= n:
                bot = env.parkour
                frame = bot.frame.copy()
                good = [p for p in range(len(PLANS)) if lands(env, course, j, frame, p)]
                from parkour.jumpgym.ceiling import restore

                restore(env, course, j, frame)
                obs = env.last
                if not good:
                    c["no plan lands (skipped)"] += 1
                    j += 1
                    if j <= n:
                        obs, _ = env.reset(options={"course": course, "jump": j})
                    continue
                p = act(obs)
                c["landable decisions"] += 1
                if p in good:
                    c["right"] += 1
                    obs, _, term, _, info = env.step(p)
                    assert info["landed"]
                    j += 1
                    continue
                c["wrong"] += 1
                if tab is not None:
                    sc = tab.scores(tab.variant.row(Seen(*map(float, obs))))
                    tried = [q for q in range(len(PLANS)) if sc[q] is not None]
                    if not tried:
                        kind = "row never visited"
                    elif not any(sc[q] is not None for q in good):
                        kind = "right plan never tried in this row"
                    else:
                        kind = "right plan tried but scored lower"
                    c[kind] += 1
                    best_good = max(
                        (v for q in good if (v := sc[q]) is not None), default=None
                    )
                    rows.append(
                        {
                            "course": course,
                            "jump": j,
                            "chosen": p,
                            "chosen_score": sc[p],
                            "best_landing_score": best_good,
                            "landing_plans": len(good),
                            "tried_in_row": len(tried),
                            "kind": kind,
                        }
                    )
                else:
                    rows.append(
                        {
                            "course": course,
                            "jump": j,
                            "chosen": p,
                            "landing_plans": len(good),
                        }
                    )
                j += 1
                if j <= n:
                    obs, _ = env.reset(options={"course": course, "jump": j})
        out[name] = {"counts": dict(c), "wrong": rows}
        print(name, dict(c), flush=True)
    env.close()
o.out.write_text(json.dumps(out, indent=1))
