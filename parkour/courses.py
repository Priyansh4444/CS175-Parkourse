"""Starting poses and landing platforms in the shared course worlds."""

import csv
from dataclasses import dataclass
from math import atan2, degrees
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
    """The point on top of the platform, utilizing the middle of its x and z positions."""
    return (
        (platform.min_x + platform.max_x) / 2,
        platform.top_y,
        (platform.min_z + platform.max_z) / 2,
    )


def facing(start: tuple[float, float, float], target: Platform) -> float:
    """Yaw in degrees that from start toward the target's center

    REFERENCE GUIDE: Yaw 0 faces +z, 90 faces -x, 180 faces -z, and -90 faces +x
    """
    target_x, _, target_z = center(target)
    return degrees(atan2(-(target_x - start[0]), target_z - start[2]))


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
