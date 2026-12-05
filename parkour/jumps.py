"""Every jump of Maps 1-3, measured from the jump itself.

One Q-table can play every jump only if its state means the same thing on all
of them. World x and z do not: the same gap is "+3 z" on one map and "-3 x" on
another. So the bot is measured along its heading toward the target instead,
and a rotated or mirrored copy of a jump gives the same state.
"""

from dataclasses import dataclass
from random import Random
from typing import NamedTuple

from .courses import COURSES, DATA, aim, center, direction, load_platforms
from .rewards import Frame, Platform

MAPS = tuple(COURSES)


@dataclass(frozen=True)
class Jump:
    map: str
    number: int
    source: Platform
    target: Platform
    others: tuple[Platform, ...] = ()  # landing on one of these is a miss

    @property
    def id(self) -> str:
        return f"{self.map}:{self.number}"


def jumps_of(map_number: str) -> list[Jump]:
    p = load_platforms(DATA / f"map{map_number}-platforms.csv")
    return [
        Jump(map_number, n, p[n - 1], p[n], (*p[: n - 1], *p[n + 1 :]))
        for n in range(1, len(p))
    ]


def all_jumps() -> list[Jump]:
    return [jump for m in MAPS for jump in jumps_of(m)]


Shape = tuple[float, tuple[float, float, float], tuple[float, float, float]]


def shape(jump: Jump) -> Shape:
    """Height change, then (gap, takeoff width, landing width) for each axis.

    The axes are sorted, so rotated and mirrored copies share a shape.
    """
    s, t = jump.source, jump.target
    (sx, _, sz), (tx, _, tz) = center(s), center(t)
    x = (abs(tx - sx), s.max_x - s.min_x, t.max_x - t.min_x)
    z = (abs(tz - sz), s.max_z - s.min_z, t.max_z - t.min_z)
    low, high = sorted((x, z))
    return t.top_y - s.top_y, low, high


def split(jumps: list[Jump]) -> dict[str, list[Jump]]:
    """Hold out a fifth of the shapes, validate on another fifth, train on the rest.

    A shape never appears in two sets, so held-out jumps are geometry the
    table has never trained on. Fixed seed: 55 train, 16 validation, 9 held-out.
    """
    shapes = sorted({shape(jump) for jump in jumps})
    Random(4701).shuffle(shapes)
    n = len(shapes) // 5
    group = {
        s: "heldout" if i < n else "validation" if i < 2 * n else "train"
        for i, s in enumerate(shapes)
    }
    return {
        name: [j for j in jumps if group[shape(j)] == name]
        for name in ("train", "validation", "heldout")
    }


class Features(NamedTuple):
    to_target: float  # blocks ahead to the target's near edge
    height: float  # target top minus the feet
    forward_speed: float  # blocks per tick along the heading
    vertical_speed: float
    to_takeoff_edge: float  # blocks ahead to the takeoff platform's far edge
    side_margin: float  # blocks inside the target's side edges (negative: outside)
    side_speed: float  # sideways speed toward the target's center line


def reach(platform: Platform, fx: float, fz: float) -> float:
    """Half the platform's length along the direction (fx, fz)."""
    return (
        abs(fx) * (platform.max_x - platform.min_x)
        + abs(fz) * (platform.max_z - platform.min_z)
    ) / 2


class JumpFrame:
    """The jump seen along the heading the bot aims from `position`."""

    def __init__(self, position: tuple[float, float, float], jump: Jump) -> None:
        self.jump = jump
        self.yaw = aim(position, jump.target)
        fx, fz = self.fx, self.fz = direction(position, jump.target)
        (sx, _, sz), (tx, _, tz) = center(jump.source), center(jump.target)
        self.source_end = sx * fx + sz * fz + reach(jump.source, fx, fz)
        self.target_start = tx * fx + tz * fz - reach(jump.target, fx, fz)
        self.target_side = tx * fz - tz * fx
        self.target_half_width = reach(jump.target, fz, -fx)

    def features(self, frame: Frame) -> Features:
        (x, y, z), (vx, vy, vz) = frame["position"], frame["velocity"]
        fx, fz = self.fx, self.fz
        ahead = x * fx + z * fz
        offset = self.target_side - (x * fz - z * fx)
        # The buttons cannot strafe, so drifting left or right is the same problem.
        toward = 1 if offset >= 0 else -1
        return Features(
            to_target=self.target_start - ahead,
            height=self.jump.target.top_y - y,
            forward_speed=vx * fx + vz * fz,
            vertical_speed=vy,
            to_takeoff_edge=self.source_end - ahead,
            side_margin=self.target_half_width - abs(offset),
            side_speed=(vx * fz - vz * fx) * toward,
        )


def on_takeoff(frame: Frame, jump: Jump) -> bool:
    return frame["on_ground"] and abs(frame["position"][1] - jump.source.top_y) < 0.1
