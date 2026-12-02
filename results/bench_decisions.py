"""Time one decision for each controller and write results/runs/speed.json.

Run from the repo root after `python -m parkour.experiments train`:
    uv run --locked --with numpy python results/bench_decisions.py
"""

import json
import platform
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from parkour import grounded, q_learning, trajectory
from parkour.courses import COURSES
from parkour.routines import ROUTINES, simulator
from parkour.splits import map_cases
from parkour.train import ROOT
from parkour.train import load as load_per_step


def timed(fn: Callable[[], object], n: int) -> dict[str, float]:
    samples = []
    for _ in range(n):
        t = time.perf_counter_ns()
        fn()
        samples.append(time.perf_counter_ns() - t)
    samples.sort()
    return {
        "median_us": round(statistics.median(samples) / 1000, 2),
        "p95_us": round(samples[int(0.95 * n)] / 1000, 2),
    }


def main() -> None:
    cases = map_cases()
    k = iter(range(10**9))
    policy = grounded.greedy_policy(grounded.load(grounded.checkpoint("maps")))

    def table_lookup() -> object:
        c = cases[next(k) % len(cases)]
        return grounded.chooser(policy, c.layout)(c.pose)

    _, per_step = load_per_step(ROOT / "checkpoints" / "shared.json")
    course = COURSES["3"]
    frame: q_learning.Frame = {
        "position": course.start,
        "velocity": (0.0, -0.0784, 0.0),
        "on_ground": True,
    }
    rng = Random(0)

    def per_step_lookup() -> object:
        state = q_learning.encode(frame, course.target)
        return q_learning.choose_action(per_step, state, epsilon=0, rng=rng)

    weights = [
        np.random.randn(5, 64),
        np.random.randn(64, 64),
        np.random.randn(64, len(ROUTINES)),
    ]
    x = np.random.randn(5)

    def mlp() -> object:
        h = np.maximum(x @ weights[0], 0)
        h = np.maximum(h @ weights[1], 0)
        return int(np.argmax(h @ weights[2]))

    with trajectory.decider() as pipes:

        def trajectory_lookup() -> object:
            c = cases[next(k) % len(cases)]
            return trajectory.chooser(pipes, c.layout)(c.pose)

        rows = {
            "Grounded Q-table, one lookup per jump": timed(table_lookup, 30000),
            "Per-step Q-table, one lookup per 2-tick step": timed(
                per_step_lookup, 30000
            ),
            "Trajectory table, one decision per jump (includes the Node pipe)": timed(
                trajectory_lookup, 3000
            ),
            "Neural net 5-64-64-825, numpy, random weights (timing reference)": timed(
                mlp, 30000
            ),
        }
    searched = []
    with simulator() as sim:
        for c in cases[::10]:
            t = time.perf_counter_ns()
            sim.reachable(c.layout, c.pose)
            searched.append((time.perf_counter_ns() - t) / 1000)
    searched.sort()
    rows["Simulator search over all 825 routines"] = {
        "median_us": round(statistics.median(searched), 2),
        "p95_us": round(searched[int(0.95 * len(searched))], 2),
    }
    cpu = platform.machine()
    info = Path("/proc/cpuinfo")
    if info.exists():
        names = [
            line
            for line in info.read_text().splitlines()
            if line.startswith("model name")
        ]
        cpu = names[0].split(":", 1)[1].strip() if names else cpu
    out = {"cpu": cpu, "rows": rows}
    path = ROOT / "results" / "runs" / "speed.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
