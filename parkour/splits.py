"""What each learner trains on, and every start it is tested on.

Every score in results/ is measured on a Case from this file, and nowhere else
defines test starts. test_splits.py checks that training and testing never
share a world or a start, and pins the test starts so they cannot drift.

Training
    Grounded Q-table (maps)   the three maps, random starts (TRAIN_SEED)
    Grounded Q-table (grid)   generated jumps that are not in the encyclopedia
    Trajectory table          one block, no target (src/trajectory.ts)

Testing
    maps          each map's first jump: the nominal start, then 99 shifted starts
    live          the first 50 of those, on a real Minecraft server
    encyclopedia  the 65 encyclopedia block jumps, 30 starts each
"""

import hashlib
import json
from dataclasses import dataclass
from random import Random

from .layouts import Layout, Vec, course_layout, encyclopedia, training_grid

TRAIN_SEED = 17
"""Seeds every start sampled while training."""
TEST_SEED = 90731
"""Seeds the frozen test starts. Never used for training."""

MAP_TRAIN_SPREAD = 0.25
"""Training starts on the maps shift up to this far from the nominal start."""
MAP_TEST_SPREAD = 0.2
MAP_TEST_STARTS = 100
LIVE_TEST_STARTS = 50
ENCYCLOPEDIA_STARTS = 30
EDGE_MARGIN = 0.2
"""Starts keep the bot's center this far inside its block."""

MAPS = ("1", "2", "3")


@dataclass(frozen=True)
class Case:
    """One test start: a layout and where the bot stands on it."""

    suite: str
    id: str
    """Unique within the suite, such as "map 2#7" or "4>2-1#12"."""
    layout: Layout
    pose: Vec
    difficulty: str = ""
    needs_bhop: bool = False


def on_block(layout: Layout, x: float, z: float) -> Vec:
    """Clamp a position so the bot stands inside its start platform."""
    s = layout.start
    return (
        min(max(x, s.min_x + EDGE_MARGIN), s.max_x - EDGE_MARGIN),
        layout.pose[1],
        min(max(z, s.min_z + EDGE_MARGIN), s.max_z - EDGE_MARGIN),
    )


def shifted(layout: Layout, rng: Random, spread: float) -> Vec:
    """A start up to spread blocks from the nominal one, kept on the platform."""
    x, _, z = layout.pose
    return on_block(
        layout, x + rng.uniform(-spread, spread), z + rng.uniform(-spread, spread)
    )


def anywhere(layout: Layout, rng: Random) -> Vec:
    """A start drawn uniformly from the start block, inside the edge margin."""
    s, m = layout.start, EDGE_MARGIN
    x = rng.uniform(s.min_x + m, s.max_x - m)
    return (x, layout.pose[1], rng.uniform(s.min_z + m, s.max_z - m))


def map_cases() -> list[Case]:
    cases: list[Case] = []
    for number in MAPS:
        layout = course_layout(number)
        rng = Random(TEST_SEED + int(number))
        poses = [layout.pose] + [
            shifted(layout, rng, MAP_TEST_SPREAD) for _ in range(MAP_TEST_STARTS - 1)
        ]
        cases += [
            Case("maps", f"{layout.name}#{i}", layout, pose)
            for i, pose in enumerate(poses)
        ]
    return cases


def live_cases(number: str) -> list[Case]:
    """The first starts of that map's offline test, so live and offline line up."""
    name = course_layout(number).name
    mine = [c for c in map_cases() if c.layout.name == name][:LIVE_TEST_STARTS]
    return [Case("live", c.id, c.layout, c.pose) for c in mine]


def encyclopedia_cases() -> list[Case]:
    rng = Random(TEST_SEED)
    return [
        Case(
            "encyclopedia",
            f"{jump.name}#{i}",
            layout,
            anywhere(layout, rng),
            jump.difficulty,
            jump.needs_bhop,
        )
        for jump, layout in encyclopedia()
        for i in range(ENCYCLOPEDIA_STARTS)
    ]


SUITES = {"maps": map_cases, "encyclopedia": encyclopedia_cases}


def training_layouts(name: str) -> list[Layout]:
    if name == "maps":
        return [course_layout(n) for n in MAPS]
    if name == "grid":
        return training_grid()
    raise ValueError(f"Unknown training set {name}")


def training_start(name: str, layout: Layout, rng: Random) -> Vec:
    if name == "maps":
        return shifted(layout, rng, MAP_TRAIN_SPREAD)
    return anywhere(layout, rng)


def fingerprint(cases: list[Case]) -> str:
    """Hash of every test start, rounded so it is stable across platforms."""
    data = [[c.id, [round(v, 9) for v in c.pose]] for c in cases]
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()[:16]
