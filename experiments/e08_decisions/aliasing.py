"""How much does a table row hide? A test of "a table with every row filled
would be optimal".

Along the held-out chains played by the plan table and by Lookahead-2, every
decision state is saved with the set of plans that land from it (all 150
tried in the simulator). Then, for a way of cutting states into rows:

- state ceiling: decisions where at least one plan lands (an agent that
  sees the exact state could land all of these);
- row ceiling: if every row may hold only one plan, the most decisions the
  best plan per row can land. This is what a table with unlimited practice
  could reach on these states; the difference is lost to aliasing (different
  states sharing a row).

uv run --group deep python -m experiments.e08_decisions.aliasing collect --part 0 --parts 12 --table T --out a-0.json
uv run --group deep python -m experiments.e08_decisions.aliasing summary --files a-*.json --out aliasing.json
"""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path
from random import Random
from typing import Any

from experiments.e08_decisions.gap import Act, planner
from parkour.jumpgym.ceiling import held_out, restore
from parkour.jumpgym.env import Observation, Seen
from parkour.jumpgym.hill import Learner, Variant
from parkour.jumpgym.plan_learn import load
from parkour.jumpgym.plans import PLANS

ROWS = ("base", "gap4", "gap10", "gap10-ahead")


def collect(o: argparse.Namespace) -> None:
    out: list[dict[str, Any]] = []
    table = Learner(Variant.parse("base"), Random(0))
    table.table = load(o.table)
    rng = Random(0)
    with tempfile.TemporaryDirectory() as d:
        env = held_out(d)
        try:

            def table_act(obs: Observation) -> int:
                return table.choose(
                    table.variant.row(Seen(*map(float, obs))), False, rng
                )

            drivers: dict[str, Act] = {"table": table_act}
            if not o.table_only:
                drivers["lookahead-2"] = planner(env, table, 2)
            for who, act in drivers.items():
                for c in range(o.part, len(env.parkour.courses), o.parts):
                    obs, _ = env.reset(options={"course": c, "jump": 1})
                    while True:
                        jump, frame = env.parkour.jump, dict(env.parkour.frame)
                        landing: list[int] = []
                        for p in range(len(PLANS)):
                            restore(env, c, jump, frame)  # type: ignore[arg-type]
                            if env.step(p)[4]["landed"]:
                                landing.append(p)
                        restore(env, c, jump, frame)  # type: ignore[arg-type]
                        obs = env.last
                        out.append(
                            {"who": who, "course": c, "jump": jump}
                            | {"obs": [float(v) for v in obs], "landing": landing}
                        )
                        obs, _, terminated, truncated, info = env.step(act(obs))
                        if not info["landed"] or terminated or truncated:
                            break
        finally:
            env.close()
    o.out.write_text(json.dumps(out))


def summary(o: argparse.Namespace) -> None:
    states = [s for f in o.files for s in json.loads(f.read_text())]
    result: dict[str, Any] = {
        "decisions": len(states),
        "state_ceiling": sum(bool(s["landing"]) for s in states),
    }
    for name in ROWS:
        variant = Variant.parse(name)
        rows: dict[tuple[int, ...], list[list[int]]] = {}
        for s in states:
            rows.setdefault(variant.row(Seen(*s["obs"])), []).append(s["landing"])
        best = 0
        mixed = 0
        for sets in rows.values():
            votes = Counter(p for landing in sets for p in landing)
            best += votes.most_common(1)[0][1] if votes else 0
            if (
                len(sets) > 1
                and votes
                and votes.most_common(1)[0][1] < sum(bool(x) for x in sets)
            ):
                mixed += 1
        result[name] = {"rows": len(rows), "row_ceiling": best, "mixed_rows": mixed}
    o.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("collect", "summary"))
    parser.add_argument("--table", type=Path)
    parser.add_argument(
        "--table-only", action="store_true", help="collect along table chains only"
    )
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--files", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    o = parser.parse_args()
    collect(o) if o.mode == "collect" else summary(o)


if __name__ == "__main__":
    main()
