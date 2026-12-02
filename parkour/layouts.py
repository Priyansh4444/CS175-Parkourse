"""Two-platform jump layouts: course first jumps, encyclopedia jumps, and a training grid.

A layout is a start platform, a target platform, and the solid blocks around
them. Encyclopedia notation such as ``4>2-1`` means a four-block gap, two
blocks to the side, and one block down. It comes from Maxaraxa's Minecraft
Parkour Encyclopedia (see ``parkour/maps/encyclopedia-jumps.csv``).
"""

import csv
from dataclasses import dataclass
from pathlib import Path

from .courses import COURSES
from .rewards import Platform

MAPS = Path(__file__).resolve().parent / "maps"
Vec = tuple[float, float, float]


@dataclass(frozen=True)
class Layout:
    name: str
    start: Platform
    """The platform the bot stands on before the jump."""
    target: Platform
    pose: Vec
    """Nominal start position, on top of the start platform."""
    solid: tuple[tuple[int, int, int], ...]

    @property
    def floor(self) -> float:
        """Below this height the attempt counts as a fall."""
        return min(self.start.top_y, self.target.top_y) - 1


@dataclass(frozen=True)
class Jump:
    name: str
    gap: int
    side: int
    rise: int
    needs_bhop: bool
    difficulty: str


def block(x: int, y: int, z: int) -> Platform:
    """Top face of one full block."""
    return Platform(min_x=x, max_x=x + 1, min_z=z, max_z=z + 1, top_y=y + 1)


def blocks_of(*platforms: Platform) -> tuple[tuple[int, int, int], ...]:
    """Solid block coordinates under each platform's top face."""
    return tuple(
        (x, int(p.top_y) - 1, z)
        for p in platforms
        for x in range(int(p.min_x), int(p.max_x))
        for z in range(int(p.min_z), int(p.max_z))
    )


def two_block_layout(name: str, gap: int, side: int, rise: int) -> Layout:
    """A one-block start at the origin and a one-block target in front of it."""
    start, target = block(0, 0, 0), block(side, rise, gap + 1)
    return Layout(name, start, target, (0.5, 1.0, 0.5), blocks_of(start, target))


def course_layout(map_number: str) -> Layout:
    """A map's first jump, inside the full set of that map's platforms."""
    with (MAPS / f"map{map_number}-platforms.csv").open(newline="") as source:
        rows = [
            Platform(
                min_x=float(r["min_x"]),
                max_x=float(r["max_x"]),
                min_z=float(r["min_z"]),
                max_z=float(r["max_z"]),
                top_y=float(r["top_y"]),
            )
            for r in csv.DictReader(source)
        ]
    course = COURSES[map_number]
    return Layout(
        f"map {map_number}",
        rows[0],
        course.target,
        course.start,
        blocks_of(*rows),
    )


def encyclopedia() -> list[tuple[Jump, Layout]]:
    with (MAPS / "encyclopedia-jumps.csv").open(newline="", encoding="utf8") as f:
        jumps = [
            Jump(
                r["jump"],
                int(r["gap"]),
                int(r["side"]),
                int(r["rise"]),
                r["needs_bhop"] == "yes",
                r["difficulty"],
            )
            for r in csv.DictReader(f)
        ]
    return [(j, two_block_layout(j.name, j.gap, j.side, j.rise)) for j in jumps]


def shape(layout: Layout) -> tuple[float, ...]:
    """A jump's geometry relative to its start block, wherever it is in the world."""
    s, t = layout.start, layout.target
    ox, oz = s.min_x, s.min_z
    return (
        s.max_x - ox,
        s.max_z - oz,
        t.min_x - ox,
        t.max_x - ox,
        t.min_z - oz,
        t.max_z - oz,
        t.top_y - s.top_y,
    )


def training_grid() -> list[Layout]:
    """Generated jumps for training, minus every jump any test uses."""
    tested = {shape(layout) for _, layout in encyclopedia()}
    tested |= {shape(course_layout(n)) for n in ("1", "2", "3")}
    candidates = [
        two_block_layout(f"{gap}>{side}{rise:+d}", gap, side, rise)
        for gap in range(1, 7)
        for side in range(6)
        for rise in range(-6, 2)
        if not (rise > 0 and gap + side > 5)
    ]
    return [layout for layout in candidates if shape(layout) not in tested]
