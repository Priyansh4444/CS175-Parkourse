"""Does the 2-jump lookahead need the Q-table, or only the simulator?

Runs Lookahead-2 on the 150 validation courses (seed 999) three times, trying
plans in a different order each time: the Q-table's ranking, plan index, and a
random shuffle. If the chain barely changes, the lookahead's result comes from
checking plans in the simulator (planning), and the table only sets how soon
it finds one that works (decision time).

uv run --group deep python -m experiments.e08_decisions.order run --part 0 --parts 14 \\
    --table runs/par/plans.json --out order-0.json
uv run python -m experiments.e08_decisions.order summary --files order-*.json --out order.json
"""

import argparse
import json
import statistics
import tempfile
from pathlib import Path
from random import Random
from typing import Any

import torch

from experiments.e08_decisions.gap import Rank, planner, play, ranked
from parkour.jumpgym.ceiling import held_out
from parkour.jumpgym.hill import Learner, Variant
from parkour.jumpgym.plan_learn import load
from parkour.jumpgym.plans import PLANS


def run(o: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(1)
    ceilings = json.loads(
        (
            Path(__file__).parents[1] / "e04_deep_rl_and_ceiling" / "optimality.json"
        ).read_text()
    )
    per_course = ceilings["ceiling"]["chain_per_course"]
    table = Learner(Variant.parse("base"), Random(0))
    table.table = load(o.table)
    rng = Random(o.part)
    orders: dict[str, Rank] = {
        "q-table": ranked,
        "index": lambda _t, _o: list(range(len(PLANS))),
        "random": lambda _t, _o: rng.sample(range(len(PLANS)), len(PLANS)),
    }
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as d:
        env = held_out(d)
        try:
            for name, rank in orders.items():
                act = planner(env, table, 2, rank)
                rows: list[dict[str, Any]] = []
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


def summary(files: list[Path]) -> dict[str, Any]:
    merged: dict[str, list[dict[str, Any]]] = {}
    for f in files:
        for name, rows in json.loads(f.read_text()).items():
            merged.setdefault(name, []).extend(rows)
    out: dict[str, Any] = {
        "notes": "Lookahead-2 on the 150 validation courses (seed 999), simulator only, "
        "with three plan orders. Times: one CPU thread, wall clock per decision."
    }
    for name, rows in merged.items():
        ends: dict[str, int] = {}
        for r in rows:
            ends[r["end"]] = ends.get(r["end"], 0) + 1
        times = sorted(t for r in rows for t in r["times_us"])
        out[name] = {
            "chain": sum(r["landed"] for r in rows),
            "courses": len(rows),
            "ends": ends,
            "decision_ms_median": round(statistics.median(times) / 1e3, 1),
            "decision_ms_p95": round(times[int(0.95 * len(times))] / 1e3, 1),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "summary"))
    parser.add_argument("--table", type=Path)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--files", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path, required=True)
    o = parser.parse_args()
    result = run(o) if o.mode == "run" else summary(o.files)
    o.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
