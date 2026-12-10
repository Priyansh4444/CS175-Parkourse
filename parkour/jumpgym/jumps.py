"""Describe any jump with three numbers, then build practice courses from them.

A jump is "gap blocks of air ahead, side blocks of air sideways, rise blocks
up". Minecraft blocks sit on a square grid, so turning a jump 90 degrees or
mirroring it left-right does not change how hard it is. Eight such copies
cover the full circle, so every jump direction folds into 0 to 45 degrees:
the longer air distance is called the gap and the shorter one the side.

Physics numbers come from the Minecraft Parkour Wiki (https://www.mcpk.wiki).
"""

import csv
from dataclasses import dataclass
from math import atan2, degrees
from pathlib import Path
from random import Random

from ..rewards import Platform

SPRINT_SPEED = 0.281
"""Top sprinting speed on the ground, in blocks per tick (wiki: 0.1274 / 0.454)."""
WALK_SPEED = 0.216
"""Top walking speed on the ground, in blocks per tick (wiki: 0.098 / 0.454)."""
LONGEST_JUMP = {1: 4.002, 0: 4.323, -1: 4.640, -2: 4.955, -3: 5.268, -4: 5.578}
"""Wiki "Longest Jumps": the farthest a player can fly for each height change,
in blocks, with perfect strafing. The player is 0.6 blocks wide, so it clears
0.6 blocks more air than it flies."""
MAX_GAP = {1: 3, 0: 4, -1: 4, -2: 5, -3: 5, -4: 5, -5: 6, -6: 6}
"""The widest gap of air the bot clears for each rise, and so the widest
gap in practice. Measured in the simulator by trying every "back up k steps,
run m steps, run_jump" from standing on a 1x1 block. The bot can't strafe,
so it reaches less than the wiki: no gap of 5 at rise -1, for example.
"""


@dataclass(frozen=True)
class JumpShape:
    gap: int  # blocks of air straight ahead
    side: int  # blocks of air sideways, never more than gap
    rise: int  # landing height minus takeoff height

    @property
    def angle(self) -> float:
        """The jump's direction, always between 0 (straight) and 45 degrees."""
        return degrees(atan2(self.side, self.gap))


def shape_of(takeoff: Platform, landing: Platform) -> JumpShape:
    """Fold any jump between two blocks into the 0 to 45 degree shape."""
    x = max(landing.min_x - takeoff.max_x, takeoff.min_x - landing.max_x, 0)
    z = max(landing.min_z - takeoff.max_z, takeoff.min_z - landing.max_z, 0)
    rise = landing.top_y - takeoff.top_y
    return JumpShape(gap=int(max(x, z)), side=int(min(x, z)), rise=int(rise))


CATALOG = tuple(
    JumpShape(gap=gap, side=side, rise=rise)
    for rise, widest in MAX_GAP.items()
    for gap in range(1, widest + 1)
    for side in (0, 1)
    if side < gap
)
"""Every practice jump. Side 1 adds diagonal jumps the maps never use."""

RISE_SHARE = {1: 0.2, 0: 0.4, -1: 0.2, -2: 0.04, -3: 0.04, -4: 0.04, -5: 0.04, -6: 0.04}
"""How often practice picks each height change ("balanced" mix). Parkour is
mostly jumps on one level or one block up or down, so those get 80%. Then
every gap from 1 to MAX_GAP is equally likely, so 1 jump in 10 is a 4-block
gap at the same height. The older "uniform" mix picked each CATALOG shape
equally: 49 of its 68 shapes are drops of 2-6 blocks, so same-height jumps
were 10% of practice and same-height 4-gaps 3%."""


def practice_shape(rng: Random, mix: str = "balanced") -> JumpShape:
    """One practice jump: a height change by RISE_SHARE, then any gap, straight or not."""
    if mix == "uniform":
        return rng.choice(CATALOG)
    rise = rng.choices(list(RISE_SHARE), weights=list(RISE_SHARE.values()))[0]
    gap = rng.randint(1, MAX_GAP[rise])
    return JumpShape(gap=gap, side=0 if gap == 1 else rng.randint(0, 1), rise=rise)


HEADINGS = ((0, 1), (-1, 0), (0, -1), (1, 0))
"""Unit steps for yaw 0, 90, 180 and -90 (+z, -x, -z, +x)."""


def place(
    takeoff: Platform, shape: JumpShape, heading: int, length: int = 1, width: int = 1
) -> Platform:
    """Put a landing block `shape` away from `takeoff`, toward HEADINGS[heading].

    length and width are the landing block's size along and across the jump.
    A negative side places it to the left instead of the right.
    """
    hx, hz = HEADINGS[heading % 4]
    sx, sz = -hz, hx  # one block to the right of the heading

    def extent(ax: int, az: int) -> tuple[float, float]:
        """Where the takeoff block starts and ends along the direction (ax, az)."""
        ends = (
            ax * takeoff.min_x + az * takeoff.min_z,
            ax * takeoff.max_x + az * takeoff.max_z,
        )
        return min(ends), max(ends)

    ahead = extent(hx, hz)[1] + shape.gap
    left, right = extent(sx, sz)
    if shape.side > 0:
        side = right + shape.side
    elif shape.side < 0:
        side = left + shape.side - width
    else:
        side = left
    # Corners in (ahead, right) coordinates, turned back into world x and z.
    corners = [
        (a * hx + s * sx, a * hz + s * sz)
        for a in (ahead, ahead + length)
        for s in (side, side + width)
    ]
    xs, zs = [c[0] for c in corners], [c[1] for c in corners]
    return Platform(min(xs), max(xs), min(zs), max(zs), takeoff.top_y + shape.rise)


def too_close(a: Platform, b: Platform, margin: float = 1) -> bool:
    """True when the blocks are less than `margin` blocks apart."""
    return not (
        a.max_x + margin <= b.min_x
        or b.max_x + margin <= a.min_x
        or a.max_z + margin <= b.min_z
        or b.max_z + margin <= a.min_z
    )


def practice_course(
    rng: Random, jumps: int, x: float = 0, y: float = 100, mix: str = "balanced"
) -> list[Platform]:
    """A random course: a 1x1 start block, then up to `jumps` catalog jumps
    drawn by `practice_shape`.

    Each jump goes straight or turns 90 degrees, like the maps do. The course
    stops early when every turn would land next to an earlier block.
    """
    course = [Platform(x, x + 1, 0, 1, y)]
    heading = 0
    for _ in range(jumps):
        shape = practice_shape(rng, mix)
        if rng.random() < 0.5:  # mirror the diagonal to the left
            shape = JumpShape(gap=shape.gap, side=-shape.side, rise=shape.rise)
        length, width = rng.choice(((1, 1), (1, 1), (1, 1), (2, 1), (1, 2)))
        for turn in rng.sample((0, 1, -1), 3):
            landing = place(course[-1], shape, heading + turn, length, width)
            if not any(too_close(landing, old) for old in course[:-1]):
                course.append(landing)
                heading += turn
                break
        else:
            break
    return course


def write_platforms(path: Path, platforms: list[Platform]) -> None:
    """Save platforms in the maps' CSV format, which the simulator reads."""
    with path.open("w", newline="", encoding="utf8") as file:
        out = csv.writer(file)
        out.writerow(("platform", "min_x", "max_x", "min_z", "max_z", "top_y"))
        for n, p in enumerate(platforms):
            out.writerow((n, p.min_x, p.max_x, p.min_z, p.max_z, p.top_y))
