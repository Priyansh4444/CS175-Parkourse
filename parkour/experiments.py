"""Train every learner and score it on every test suite. Nothing else scores.

    python -m parkour.experiments train                 fill every table
    python -m parkour.experiments offline               simulator runs
    python -m parkour.experiments live JAR WORLDS_DIR   live runs, own servers
    python -m parkour.report                            tables from the runs

Each run writes results/runs/<learner>--<suite>.jsonl with one line per test
case from splits.py: {"learner", "suite", "case", "outcome"}. The outcome is
landed, fell, timeout, or abstained (the learner had no answer for that start).
results/runs/ceiling--<suite>.jsonl records, for every case, whether any
routine can land from it. That one ceiling is shared by every learner.
"""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from random import Random

from . import grounded, trajectory
from .courses import COURSES
from .layouts import course_layout
from .routines import ROUTINES, Chooser, play_live, simulator
from .splits import (
    SUITES,
    TRAIN_SEED,
    Case,
    live_cases,
    training_layouts,
    training_start,
)
from .train import ROOT, load, open_bot, request, train_episode

RUNS = ROOT / "results" / "runs"

LEARNERS = {
    "grounded-maps": "Grounded Q-table, trained on the three maps",
    "grounded-grid": "Grounded Q-table, trained on generated jumps",
    "trajectory": "Trajectory table, trained on a lone block",
    "per-step": "Per-step Q-table (baseline), trained from each map's nominal start",
    "random-buttons": "Random buttons, a new one every 0.1 s (no learning)",
    "fixed-script": "Fixed-key script: run and jump whenever grounded (no learning)",
    "one-routine": "Hand-coded: one fixed routine per map, picked on training starts",
}

# (learner, suite) -> how the test relates to training. This is the only list
# of what gets scored; report.py reads it to label every number.
OFFLINE = {
    ("grounded-maps", "maps"): "same maps, new starts",
    ("per-step", "maps"): "same maps, new starts",
    ("grounded-grid", "maps"): "held out",
    ("trajectory", "maps"): "held out",
    ("grounded-grid", "encyclopedia"): "held out",
    ("trajectory", "encyclopedia"): "held out",
    ("one-routine", "maps"): "same maps, new starts",
    ("random-buttons", "maps"): "no training",
    ("fixed-script", "maps"): "no training",
    ("random-buttons", "encyclopedia"): "no training",
    ("fixed-script", "encyclopedia"): "no training",
}
BUTTONS = ("idle", "walk", "run", "walk_jump", "run_jump", "back", "sneak")
"""The seven button choices from the original plan, each held for 2 ticks."""
CURVE = (1000, 3000, 10000, 30000, 100000, 300000)
"""Training jumps at which the maps Q-table is scored, to show it learns."""
LIVE = {
    ("grounded-maps", "live"): "same maps, new starts",
    ("trajectory", "live"): "held out",
}


def run_path(learner: str, suite: str) -> Path:
    return RUNS / f"{learner}--{suite}.jsonl"


def write(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")


def score_routines(learner: str, cases: list[Case]) -> list[dict[str, object]]:
    """Ask the learner once per case, then play its routine in the simulator."""
    with ExitStack() as stack:
        sim = stack.enter_context(simulator())
        if learner == "trajectory":
            pipes = stack.enter_context(trajectory.decider())

            def make(case: Case) -> Chooser:
                return trajectory.chooser(pipes, case.layout)

        else:
            path = grounded.checkpoint(learner.removeprefix("grounded-"))
            policy = grounded.greedy_policy(grounded.load(path))

            def make(case: Case) -> Chooser:
                return grounded.chooser(policy, case.layout)

        rows: list[dict[str, object]] = []
        for case in cases:
            index = make(case)(case.pose)
            outcome = (
                "abstained"
                if index is None
                else sim.play(case.layout, case.pose, ROUTINES[index])[0]
            )
            rows.append(row(learner, case, outcome))
        return rows


def row(learner: str, case: Case, outcome: str) -> dict[str, object]:
    return {
        "learner": learner,
        "suite": case.suite,
        "case": case.id,
        "outcome": outcome,
    }


def score_baseline(name: str, cases: list[Case]) -> list[dict[str, object]]:
    """The original plan's two comparisons. Both face the target, like the learners."""
    rows: list[dict[str, object]] = []
    with simulator() as sim:
        for i, case in enumerate(cases):
            if name == "fixed-script":
                steps = [("run_jump", 100)]
            else:
                rng = Random(i)
                steps = [(rng.choice(BUTTONS), 2) for _ in range(50)]
            outcome, _ = sim.play_steps(case.layout, case.pose, steps)
            rows.append(row(name, case, outcome))
    return rows


def score_one_routine(cases: list[Case]) -> list[dict[str, object]]:
    """A hand-coded controller: per map, the single routine that lands most often
    from 30 training starts, then played from every test start."""
    rows: list[dict[str, object]] = []
    with simulator() as sim:
        for layout in training_layouts("maps"):
            rng = Random(TRAIN_SEED)
            starts = [training_start("maps", layout, rng) for _ in range(30)]
            wins = [
                sum(sim.play(layout, p, r)[0] == "landed" for p in starts)
                for r in ROUTINES
            ]
            best = ROUTINES[wins.index(max(wins))]
            for case in (c for c in cases if c.layout.name == layout.name):
                rows.append(
                    row("one-routine", case, sim.play(layout, case.pose, best)[0])
                )
    return rows


def curve_point(episodes: int) -> dict[str, object]:
    """Train the maps Q-table for this many jumps, then score it on the map tests."""
    cases = SUITES["maps"]()
    with simulator() as sim:
        table = grounded.train(sim, "maps", episodes, TRAIN_SEED)
        policy = grounded.greedy_policy(table)
        outcomes = Counter(
            "abstained"
            if (index := grounded.chooser(policy, c.layout)(c.pose)) is None
            else sim.play(c.layout, c.pose, ROUTINES[index])[0]
            for c in cases
        )
    return {"episodes": episodes, "rows": len(table), "cases": len(cases), **outcomes}


def score_per_step(cases: list[Case]) -> list[dict[str, object]]:
    """The baseline decides every two ticks, so it drives the offline bot itself."""
    _, table = load(ROOT / "checkpoints" / "shared.json")
    rows: list[dict[str, object]] = []
    for number in COURSES:
        name = course_layout(number).name
        with open_bot(number, False) as (stdin, stdout):
            for case in (c for c in cases if c.layout.name == name):
                course = replace(COURSES[number], start=case.pose)
                outcome, _ = train_episode(
                    stdin, stdout, course, table, 0, Random(0), learn=False
                )
                rows.append(row("per-step", case, outcome.value))
    return rows


def ceiling_chunk(cases: list[Case]) -> list[dict[str, object]]:
    with simulator() as sim:
        return [
            {
                "suite": c.suite,
                "case": c.id,
                "reachable": sim.reachable(c.layout, c.pose),
            }
            for c in cases
        ]


def run_offline(pair: tuple[str, str]) -> str:
    learner, suite = pair
    cases = SUITES[suite]()
    if learner == "per-step":
        rows = score_per_step(cases)
    elif learner == "one-routine":
        rows = score_one_routine(cases)
    elif learner in ("random-buttons", "fixed-script"):
        rows = score_baseline(learner, cases)
    else:
        rows = score_routines(learner, cases)
    write(run_path(learner, suite), rows)
    return f"{learner} on {suite}: {len(rows)} cases"


def run_ceiling(suite: str, workers: int) -> str:
    cases = SUITES[suite]()
    chunks = [cases[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(workers) as pool:
        rows = [r for part in pool.map(ceiling_chunk, chunks) for r in part]
    order = {c.id: i for i, c in enumerate(cases)}
    rows.sort(key=lambda r: order[str(r["case"])])
    write(RUNS / f"ceiling--{suite}.jsonl", rows)
    return f"ceiling on {suite}: {len(rows)} cases"


def train_all() -> None:
    """Every learner's training, in parallel, each in its own process."""
    commands = [
        [sys.executable, "-m", "parkour.grounded", "train", "--set", "maps"],
        [sys.executable, "-m", "parkour.grounded", "train", "--set", "grid"],
        [sys.executable, "-m", "parkour.trajectory", "build"],
        [sys.executable, "-m", "parkour.train"],
    ]
    processes = [subprocess.Popen(c, cwd=ROOT) for c in commands]
    if any(p.wait() for p in processes):
        raise SystemExit("A training run failed")


def run_live(job: tuple[str, str, str]) -> str:
    """One map's live suite for every live learner, on its own disposable server."""
    from .full_course import headless_server

    number, jar, worlds = job
    layout = course_layout(number)
    world = Path(worlds) / COURSES[number].folder
    rows: dict[str, list[dict[str, object]]] = {learner: [] for learner, _ in LIVE}
    with headless_server(Path(jar), world, lower_landing_21=False) as env:
        os.environ.update(env)
        with trajectory.decider() as pipes, open_bot(number, True) as (stdin, stdout):
            # The first teleport after joining can land before the client is in
            # sync, so one uncounted reset comes first.
            request(stdin, stdout, {"op": "reset", "start": layout.pose, "yaw": 0})
            policy = grounded.greedy_policy(grounded.load(grounded.checkpoint("maps")))
            for learner, _ in LIVE:
                choose: Chooser = (
                    grounded.chooser(policy, layout)
                    if learner == "grounded-maps"
                    else trajectory.chooser(pipes, layout)
                )
                for case in live_cases(number):
                    outcome, _ = play_live(stdin, stdout, layout, case.pose, choose)
                    rows[learner].append(row(learner, case, outcome))
    for learner, learner_rows in rows.items():
        path = RUNS / f"{learner}--live-map-{number}.jsonl"
        write(path, learner_rows)
    return f"live map {number}: done"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train")
    commands.add_parser(
        "curve", help="score the maps Q-table at several training sizes"
    )
    offline = commands.add_parser("offline")
    offline.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    live = commands.add_parser("live")
    live.add_argument("jar")
    live.add_argument("worlds", help="folder holding the unzipped maps.zip worlds")
    options = parser.parse_args()

    if options.command == "train":
        train_all()
        return
    if options.command == "curve":
        with ProcessPoolExecutor(len(CURVE)) as pool:
            points = list(pool.map(curve_point, CURVE))
        write(RUNS / "curve--maps.jsonl", points)
        return
    if options.command == "offline":
        with ProcessPoolExecutor(len(OFFLINE)) as pool:
            for line in pool.map(run_offline, OFFLINE):
                print(line, flush=True)
        for suite in SUITES:
            print(run_ceiling(suite, options.workers), flush=True)
        return
    jobs = [(n, options.jar, options.worlds) for n in COURSES]
    with ProcessPoolExecutor(len(jobs)) as pool:
        for line in pool.map(run_live, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
