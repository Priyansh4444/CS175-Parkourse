"""Grounded Q-table: model-free tabular learning, one decision per jump.

State: what the bot sees along the line from its feet to the target's center,
binned. That is the room to the takeoff edge, the room behind it, the gap, the
landing depth, and the height change.

Action: one of the 825 routines in routines.py.

Learning: each jump is one decision with one reward and no next state, so the
Q-learning target is just the return. Q[state][routine] is the average return
seen after choosing that routine in that state (a contextual bandit).
Exploration is epsilon-greedy.

    python -m parkour.grounded train [--set maps|grid]
"""

import argparse
import json
from math import floor, hypot, inf, isfinite
from pathlib import Path
from random import Random
from typing import NamedTuple

from .layouts import Layout, Vec
from .rewards import Platform
from .routines import ROUTINES, Chooser, Simulator, episode_return, simulator
from .splits import TRAIN_SEED, training_layouts, training_start
from .train import ROOT

FORMAT = "parkourse-grounded"
VERSION = 2

EDGE_BIN = 0.0125
"""Room to the takeoff edge decides the jump tick, so it gets the finest bins."""
BACK_BIN = 0.25
GAP_BIN = 0.5
DEPTH_BIN = 0.5
LOWEST_RISE, HIGHEST_RISE = -6, 2
"""Drops deeper than six blocks share one bin."""
EPSILON = 0.1
BINS = [EDGE_BIN, BACK_BIN, GAP_BIN, DEPTH_BIN, LOWEST_RISE, HIGHEST_RISE]


class State(NamedTuple):
    edge: int
    back: int
    gap: int
    depth: int
    rise: int


Table = dict[State, tuple[list[float], list[int]]]
"""Each state's value per routine, and how many returns each value averages."""
Policy = dict[State, tuple[int, ...]]
"""The frozen greedy policy: each visited state's best routines (ties kept)."""


def ray_span(
    pose: Vec, direction: tuple[float, float], box: Platform
) -> tuple[float, float]:
    """Distances along a horizontal ray where it is inside a platform."""
    near, far = -inf, inf
    for origin, step, low, high in (
        (pose[0], direction[0], box.min_x, box.max_x),
        (pose[2], direction[1], box.min_z, box.max_z),
    ):
        if abs(step) < 1e-9:
            if not low <= origin <= high:
                return inf, -inf
            continue
        a, b = (low - origin) / step, (high - origin) / step
        near, far = max(near, min(a, b)), min(far, max(a, b))
    return near, far


def encode(pose: Vec, layout: Layout) -> State:
    """Bin the geometry seen along the line from the bot to the target center."""
    t = layout.target
    dx = (t.min_x + t.max_x) / 2 - pose[0]
    dz = (t.min_z + t.max_z) / 2 - pose[2]
    length = hypot(dx, dz)
    direction = (dx / length, dz / length)
    behind, edge = ray_span(pose, direction, layout.start)
    enter, leave = ray_span(pose, direction, t)
    if not (isfinite(edge) and isfinite(enter)):
        raise ValueError(f"{layout.name}: the bot is not facing its platforms")
    rise = round(t.top_y - layout.start.top_y)
    return State(
        edge=floor(edge / EDGE_BIN),
        back=floor(min(-behind, 1.0) / BACK_BIN),
        gap=floor((enter - edge) / GAP_BIN),
        depth=floor(min(leave - enter, 2.0) / DEPTH_BIN),
        rise=max(LOWEST_RISE, min(HIGHEST_RISE, rise)),
    )


def choose(table: Table, state: State, rng: Random) -> int | None:
    """Greedy routine for a state, ties broken at random. None if never visited."""
    if state not in table:
        return None
    values = table[state][0]
    best = max(values)
    return rng.choice([i for i, v in enumerate(values) if v == best])


def learn(table: Table, state: State, routine: int, value: float) -> None:
    values, counts = table.setdefault(
        state, ([0.0] * len(ROUTINES), [0] * len(ROUTINES))
    )
    counts[routine] += 1
    values[routine] += (value - values[routine]) / counts[routine]


def train(sim: Simulator, training_set: str, episodes: int, seed: int) -> Table:
    """Epsilon-greedy over routines, from random grounded training starts."""
    layouts = training_layouts(training_set)
    table: Table = {}
    rng = Random(seed)
    for episode in range(1, episodes + 1):
        layout = rng.choice(layouts)
        pose = training_start(training_set, layout, rng)
        state = encode(pose, layout)
        routine = choose(table, state, rng)
        if routine is None or rng.random() < EPSILON:
            routine = rng.randrange(len(ROUTINES))
        ending, ticks = sim.play(layout, pose, ROUTINES[routine])
        learn(table, state, routine, episode_return(ending, ticks))
        if episode % 50000 == 0:
            print(json.dumps({"episode": episode, "states": len(table)}), flush=True)
    return table


def greedy_policy(table: Table) -> Policy:
    """Precompute the argmax once, so a decision is one dictionary lookup."""
    policy: Policy = {}
    for state, (values, _) in table.items():
        best = max(values)
        policy[state] = tuple(i for i, v in enumerate(values) if v == best)
    return policy


def act(policy: Policy, state: State, rng: Random) -> int | None:
    """The frozen policy's routine for a state, or None if training never saw it."""
    best = policy.get(state)
    return None if best is None else rng.choice(best)


def chooser(policy: Policy, layout: Layout) -> Chooser:
    return lambda position: act(policy, encode(position, layout), Random(0))


def save(table: Table, path: Path, **metadata: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        "format_version": VERSION,
        **metadata,
        "routines": [list(r) for r in ROUTINES],
        "bins": BINS,
        "states": [
            {"state": list(s), "values": v, "counts": n} for s, (v, n) in table.items()
        ],
    }
    path.write_text(json.dumps(payload) + "\n", encoding="utf8")


def load(path: Path) -> Table:
    saved = json.loads(path.read_text(encoding="utf8"))
    if (
        saved.get("format") != FORMAT
        or saved.get("format_version") != VERSION
        or saved.get("bins") != BINS
        or [tuple(r) for r in saved.get("routines", [])] != list(ROUTINES)
    ):
        raise ValueError(f"{path} was saved with a different state or routine set")
    return {
        State(*row["state"]): (row["values"], row["counts"]) for row in saved["states"]
    }


def checkpoint(training_set: str) -> Path:
    return ROOT / "checkpoints" / f"grounded-{training_set}.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train", help="fill the table in the simulator")
    trainer.add_argument("--set", choices=("maps", "grid"), default="maps")
    trainer.add_argument("--episodes", type=int, default=300000)
    trainer.add_argument("--seed", type=int, default=TRAIN_SEED)
    options = parser.parse_args()
    with simulator() as sim:
        table = train(sim, options.set, options.episodes, options.seed)
    out = checkpoint(options.set)
    save(table, out, set=options.set, episodes=options.episodes, seed=options.seed)
    print(json.dumps({"states": len(table), "saved": str(out)}))


if __name__ == "__main__":
    main()
