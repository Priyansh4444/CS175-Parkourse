"""Lookahead-2 on the exact hard / easy / random course sets of e06 (sim)."""
import json, sys, tempfile
from pathlib import Path
from random import Random
from parkour.rewards import Platform
from parkour.jumpgym.plan_learn import load
from parkour.jumpgym.results.gap import planner
from parkour.jumpgym.results.hard_maps import env_for, chain_and_solo
from parkour.jumpgym.results.hill import Learner, Variant
d = json.load(open("/home/pronsh/School/CS175-Parkourse-merge/experiments/e06_hard_maps/hard-maps.json"))
table = Learner(Variant.parse("base"), Random(0))
table.table = load(Path("/home/pronsh/School/parkour-runs/jumpgym-parallel-20261208/base-own-1.2m/plans.json"))
name = sys.argv[1]; out = {}
courses = [[Platform(*p) for p in c] for c in d["courses"][name]]
with tempfile.TemporaryDirectory() as f:
    env = env_for(courses, Path(f))
    try:
        out = chain_and_solo(env, planner(env, table, 2))
    finally:
        env.close()
print(name, json.dumps(out), flush=True)
Path(sys.argv[2]).write_text(json.dumps(out))
