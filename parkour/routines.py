"""Jump routines, shared by both learners, and the two ways to play one.

A routine is the whole jump, fixed before takeoff and timed in ticks: back up,
sprint, sprint-jump, keep sprinting in the air, then let go. The bot always
faces the target's center, so every jump is a straight jump. A learner's only
job is to pick one routine while the bot stands on the ground. It is never
asked again in midair.

    Simulator   plays a routine offline (src/routines.ts), the same physics as live
    play_live   plays a routine on a Minecraft server through src/minecraft.ts
"""

import subprocess
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from math import atan2, ceil, degrees
from typing import IO, NamedTuple

from scripts.smoke import array_items, decode_frame, object_fields

from .layouts import Layout, Vec
from .rewards import FALL_REWARD, LAND_REWARD, Platform, is_landing
from .train import ROOT, request


class Routine(NamedTuple):
    back: int
    """Ticks spent backing up first."""
    run: int
    """Ticks of sprinting before the jump."""
    air: int
    """Ticks of sprinting after takeoff, before releasing every key."""

    def steps(self) -> list[tuple[str, int]]:
        phases = [
            ("back", self.back),
            ("run", self.run),
            ("run_jump", 1),
            ("run", self.air),
            ("idle", 80),
        ]
        return [(move, ticks) for move, ticks in phases if ticks]


ROUTINES = tuple(
    Routine(back, run, air)
    for back in (0, 2, 4, 6, 8)
    for run in range(15)
    for air in (2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32)
)
"""825 routines. src/trajectory.ts lists the same ones in the same order."""

Chooser = Callable[[Vec], int | None]
"""A learner's decision: the bot's grounded position to a routine index, or None
when the learner has no answer for that start (counted as "abstained")."""


def aim(pose: Vec, target: Platform) -> float:
    """Yaw in degrees that faces the target's center (0 faces +z)."""
    dx = (target.min_x + target.max_x) / 2 - pose[0]
    dz = (target.min_z + target.max_z) / 2 - pose[2]
    return degrees(atan2(-dx, dz))


def episode_return(ending: str, ticks: int) -> float:
    """Landing or fall reward, minus one per two-tick step."""
    terminal = {"landed": LAND_REWARD, "fell": FALL_REWARD, "timeout": 0.0}[ending]
    return terminal - ceil(ticks / 2)


def box(p: Platform) -> list[float]:
    return [p.min_x, p.max_x, p.min_z, p.max_z, p.top_y]


class Simulator:
    """The offline routine player in src/routines.ts."""

    def __init__(self, stdin: IO[str], stdout: IO[str]) -> None:
        self.stdin, self.stdout = stdin, stdout
        self.world: tuple[tuple[int, int, int], ...] | None = None

    def _ask(self, layout: Layout, pose: Vec, message: dict[str, object]) -> object:
        # Compare the blocks themselves: two layouts may share a name.
        if self.world != layout.solid:
            request(self.stdin, self.stdout, {"op": "world", "solid": layout.solid})
            self.world = layout.solid
        query = {
            "start": pose,
            "yaw": aim(pose, layout.target),
            "target": box(layout.target),
            "floor": layout.floor,
            **message,
        }
        return request(self.stdin, self.stdout, query)

    def play(self, layout: Layout, pose: Vec, routine: Routine) -> tuple[str, int]:
        return self.play_steps(layout, pose, routine.steps())

    def play_steps(
        self, layout: Layout, pose: Vec, steps: list[tuple[str, int]]
    ) -> tuple[str, int]:
        """Play any fixed list of (button, ticks), facing the target."""
        result = object_fields(self._ask(layout, pose, {"op": "play", "steps": steps}))
        ending, ticks = result["ending"], result["ticks"]
        if not isinstance(ending, str) or not isinstance(ticks, int):
            raise ValueError(f"Bad routine result {result!r}")
        return ending, ticks

    def reachable(self, layout: Layout, pose: Vec) -> bool:
        """Whether any routine lands from this start: the ceiling for any learner."""
        return self._ask(layout, pose, {"op": "reachable"}) is True


@contextmanager
def simulator() -> Generator[Simulator]:
    with subprocess.Popen(
        ["node", "src/routines.ts"],
        cwd=ROOT,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as process:
        if process.stdin is None or process.stdout is None:
            raise RuntimeError("Could not open the simulator pipes")
        try:
            yield Simulator(process.stdin, process.stdout)
        finally:
            with suppress(BrokenPipeError):
                process.stdin.close()
            process.wait(timeout=5)


def play_live(
    stdin: IO[str], stdout: IO[str], layout: Layout, pose: Vec, choose: Chooser
) -> tuple[str, Routine | None]:
    """Reset once, choose from the grounded reset frame, then play the routine."""
    yaw = aim(pose, layout.target)
    frame = decode_frame(
        request(stdin, stdout, {"op": "reset", "start": pose, "yaw": yaw})
    )
    if not frame["on_ground"]:
        raise RuntimeError("The reset did not settle on the ground")
    index = choose(frame["position"])
    if index is None:
        return "abstained", None
    routine = ROUTINES[index]
    for move, total in routine.steps():
        while total:
            ticks = min(total, 2)
            total -= ticks
            frames = array_items(
                request(
                    stdin,
                    stdout,
                    {"op": "step", "action": move, "yaw": yaw, "ticks": ticks},
                )
            )
            for item in frames:
                current = decode_frame(item)
                if is_landing(current, layout.target):
                    return "landed", routine
                if current["position"][1] < layout.floor:
                    return "fell", routine
    return "timeout", routine
