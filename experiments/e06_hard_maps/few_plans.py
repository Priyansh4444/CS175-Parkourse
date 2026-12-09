"""Courses hard for a checker: the 15 landable jump shapes the FEWEST plans land (e06 encyclopedia),
chained exactly like e06's hard courses (40 courses x 8 jumps, Random(2026)). Scores Q-table, DQN, lookahead-2 (sim)."""
import json, sys, tempfile
from pathlib import Path
from random import Random
import torch
from parkour.jumpgym.jumps import JumpShape
from parkour.jumpgym.plan_learn import load
from parkour.jumpgym.results.gap import planner
from parkour.jumpgym.results.hard_maps import env_for, chain_and_solo, course_of, learners
from parkour.jumpgym.results.hill import Learner, Variant
torch.set_num_threads(2)
book = json.load(open("/home/pronsh/School/CS175-Parkourse-merge/experiments/e06_hard_maps/hard-maps.json"))["encyclopedia"]
pool = sorted([e for e in book if e["working"] > 0], key=lambda e: (e["working"], e["value"] if e["value"] is not None else 0))[:15]
table = Learner(Variant.parse("base"), Random(0))
table.table = load(Path("/home/pronsh/School/parkour-runs/jumpgym-parallel-20261208/base-own-1.2m/plans.json"))
acts, _ = learners(table)
rng = Random(2026)
specs = [(JumpShape(e["gap"], e["side"], e["rise"]), e["length"], e["width"]) for e in pool]
courses = [course_of([rng.choice(specs) for _ in range(8)], rng, 500 * n) for n in range(40)]
out = {"pool": [{k: e[k] for k in ("gap", "side", "rise", "length", "width", "working", "value")} for e in pool], "scores": {}}
with tempfile.TemporaryDirectory() as f:
    env = env_for(courses, Path(f))
    try:
        for name, act in (("Q-table", acts["Q-table"]), ("DQN", acts["DQN"]), ("2-jump lookahead", planner(env, table, 2))):
            out["scores"][name] = chain_and_solo(env, act); print(name, out["scores"][name], flush=True)
    finally:
        env.close()
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
