# Stable-Baselines3 and torch internals are untyped here:
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false
"""Sim: Q-table, DQN, lookahead-1/2 on Maps 1-3, restart after a miss (live protocol)."""

import json
import sys
import time
from pathlib import Path
from random import Random

import torch

from experiments.e06_hard_maps.hard_maps import learners
from experiments.e08_decisions.gap import planner
from parkour.jumpgym.env import map_env
from parkour.jumpgym.hill import Learner, Variant
from parkour.jumpgym.plan_learn import load
from parkour.jumpgym.plans import PlanEnv

torch.set_num_threads(1)
TABLE = "/home/pronsh/School/parkour-runs/jumpgym-parallel-20261208/base-own-1.2m/plans.json"
table = Learner(Variant.parse("base"), Random(0))
table.table = load(Path(TABLE))
acts, _ = learners(table)
out = {}
for m in ("1", "2", "3"):
    env = PlanEnv(map_env(m))
    n = len(env.parkour.courses[0]) - 1
    agents = {
        "Q-table": acts["Q-table"],
        "DQN": acts["DQN"],
        "Trees": acts["Trees"],
        "Lookahead-1": planner(env, table, 1),
        "Lookahead-2": planner(env, table, 2),
    }
    for name, act in agents.items():
        obs, _ = env.reset(options={"jump": 1})
        misses, times = [], []
        j = 1
        while j <= n:
            t0 = time.perf_counter()
            p = act(obs)
            times.append(time.perf_counter() - t0)
            obs, _, term, _, info = env.step(p)
            if not info["landed"]:
                misses.append(j)
            j += 1
            if j <= n and (not info["landed"] or term):
                obs, _ = env.reset(options={"jump": j})
        times.sort()
        out.setdefault(f"map{m}", {})[name] = {
            "jumps": n,
            "landed": n - len(misses),
            "misses": misses,
            "median_ms": round(times[len(times) // 2] * 1e3, 2),
            "max_ms": round(times[-1] * 1e3, 1),
        }
        print(m, name, out[f"map{m}"][name], flush=True)
    env.close()
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
