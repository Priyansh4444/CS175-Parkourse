"""Time one decision for each controller, on this machine.

Run from the repo root after training both checkpoints:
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

from parkour import q_learning
from parkour.courses import COURSES
from parkour.grounded import (
    ROUTINES,
    act,
    encode,
    greedy_policy,
    load,
    shifted,
    simulator,
)
from parkour.layouts import course_layout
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
    rng = Random(1)
    policy = greedy_policy(load(Path("checkpoints/grounded-maps.json")))
    layouts = [course_layout(n) for n in "123"]
    poses = [(L, shifted(L, rng, 0.2)) for L in layouts for _ in range(300)]
    k = iter(range(10**9))

    def grounded() -> object:
        layout, pose = poses[next(k) % len(poses)]
        return act(policy, encode(pose, layout), rng)

    _, table = load_per_step(Path("checkpoints/shared.json"))
    course = COURSES["3"]
    frame: q_learning.Frame = {
        "position": course.start,
        "velocity": (0.0, -0.0784, 0.0),
        "on_ground": True,
    }

    def per_step() -> object:
        state = q_learning.encode(frame, course.target)
        return q_learning.choose_action(table, state, epsilon=0, rng=rng)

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

    results = {
        "grounded table, one lookup per jump": timed(grounded, 30000),
        "per-step table, one lookup per 2-tick step": timed(per_step, 30000),
        "neural net 5-64-64-825, numpy forward": timed(mlp, 30000),
    }
    searched = []
    with simulator() as sim:
        for layout, pose in poses[::30]:
            t = time.perf_counter_ns()
            any(sim.play(layout, pose, r)[0] == "landed" for r in ROUTINES)
            searched.append((time.perf_counter_ns() - t) / 1000)
    searched.sort()
    results["simulator search until a routine lands"] = {
        "median_us": round(statistics.median(searched), 2),
        "p95_us": round(searched[int(0.95 * len(searched))], 2),
    }
    print(
        json.dumps(
            {"cpu": platform.processor() or platform.machine(), **results}, indent=1
        )
    )


if __name__ == "__main__":
    main()
