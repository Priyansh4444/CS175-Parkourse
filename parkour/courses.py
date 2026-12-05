"""Starting poses and landing platforms in the shared course worlds."""

import csv
from dataclasses import dataclass
from math import atan2, degrees, hypot
from pathlib import Path

from .rewards import Platform

DATA = Path(__file__).parent / "maps"


@dataclass(frozen=True)
class Course:
    folder: str
    start: tuple[float, float, float]
    yaw: float
    target: Platform
    velocity: tuple[float, float, float] | None = None
    """Starting speed for the offline simulator. None starts standing still."""


COURSES: dict[str, Course] = {
    "1": Course("Map 1", (19.5, -7, 10.5), 0, Platform(19, 20, 13, 14, -6)),
    "2": Course("map 2", (4.5, -5, -8.5), 0, Platform(3, 5, -5, -4, -4)),
    "3": Course("MAP 3", (-1.5, 50, 5.5), 0, Platform(-3, -1, 10, 11, 50)),
}


def load_platforms(path: Path) -> list[Platform]:
    platforms: list[Platform] = []
    with path.open(newline="", encoding="utf8") as source:
        for row in csv.DictReader(source):
            if int(row["platform"]) != len(platforms):
                raise ValueError("Platforms must be numbered in landing order")
            platforms.append(
                Platform(
                    *(
                        float(row[key])
                        for key in ("min_x", "max_x", "min_z", "max_z", "top_y")
                    )
                )
            )
    if len(platforms) < 2:
        raise ValueError("A course needs a starting platform and a landing")
    return platforms


def center(platform: Platform) -> tuple[float, float, float]:
    """Return the center of the platform's top face."""
    return (
        (platform.min_x + platform.max_x) / 2,
        platform.top_y,
        (platform.min_z + platform.max_z) / 2,
    )


def facing(start: tuple[float, float, float], target: Platform) -> float:
    """Return the yaw in degrees from the start toward the target's center.

    REFERENCE GUIDE: Yaw 0 faces +z, 90 faces -x, 180 faces -z, and -90 faces +x
    """
    target_x, _, target_z = center(target)
    return degrees(atan2(-(target_x - start[0]), target_z - start[2]))


LANE_MARGIN = 0.2
"""Blocks inside a target edge that still count as already lined up on that axis."""


def direction(
    position: tuple[float, float, float], target: Platform
) -> tuple[float, float]:
    """Return the unit (x, z) direction from the position toward the target.

    The bot aims at the target's center, except on an axis where it already
    lines up with the target: then it keeps its lane, so a jump straight ahead
    stays straight even when the bot stands off-center.
    """
    x, _, z = position
    target_x, _, target_z = center(target)
    dx = (
        0.0
        if target.min_x + LANE_MARGIN <= x <= target.max_x - LANE_MARGIN
        else target_x - x
    )
    dz = (
        0.0
        if target.min_z + LANE_MARGIN <= z <= target.max_z - LANE_MARGIN
        else target_z - z
    )
    length = hypot(dx, dz)
    if length == 0:
        raise ValueError("The target overlaps the player's position horizontally")
    return dx / length, dz / length


def aim(position: tuple[float, float, float], target: Platform) -> float:
    """Return the Minecraft yaw for `direction` (see `facing` for the convention)."""
    fx, fz = direction(position, target)
    return degrees(atan2(-fx, fz))


def jump_count(map_number: str) -> int:
    """Get the number of jumps in a map."""
    return len(load_platforms(DATA / f"map{map_number}-platforms.csv")) - 1


def course_for_jump(map_number: str, jump: int) -> Course:
    """Starts agent in the middle of platform jump-1, facing the platform jump, and lands on jump."""
    platforms = load_platforms(DATA / f"map{map_number}-platforms.csv")
    if not 1 <= jump < len(platforms):
        raise ValueError(f"Map {map_number} has jumps 1 to {len(platforms) - 1}")
    start = center(platforms[jump - 1])
    target = platforms[jump]
    return Course(COURSES[map_number].folder, start, facing(start, target), target)
