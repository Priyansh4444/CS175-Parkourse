# Stable-Baselines3 and torch internals are untyped here:
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAttributeAccessIssue=false
"""Lookahead-2 on the exact hard / easy / random course sets of e06 (sim)."""

import json
import sys
import tempfile
from pathlib import Path
from random import Random

from experiments.e06_hard_maps.hard_maps import chain_and_solo, env_for
from experiments.e08_decisions.gap import planner
from parkour.jumpgym.hill import Learner, Variant
from parkour.jumpgym.plan_learn import load
from parkour.rewards import Platform

d = json.loads(
    Path(
        "/home/pronsh/School/CS175-Parkourse-merge/experiments/e06_hard_maps/hard-maps.json"
    ).read_text()
)
table = Learner(Variant.parse("base"), Random(0))
table.table = load(
    Path(
        "/home/pronsh/School/parkour-runs/jumpgym-parallel-20261208/base-own-1.2m/plans.json"
    )
)
name = sys.argv[1]
out = {}
courses = [[Platform(*p) for p in c] for c in d["courses"][name]]
with tempfile.TemporaryDirectory() as f:
    env = env_for(courses, Path(f))
    try:
        out = chain_and_solo(env, planner(env, table, 2))
    finally:
        env.close()
print(name, json.dumps(out), flush=True)
Path(sys.argv[2]).write_text(json.dumps(out))
