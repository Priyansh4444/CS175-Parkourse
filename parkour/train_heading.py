"""Experiment with learning movement and heading on one selected course jump."""

import argparse
import json
import subprocess
from contextlib import suppress
from dataclasses import dataclass
from math import atan2, degrees
from pathlib import Path
from random import Random
from typing import IO

from scripts.smoke import decode_frame

from .full_course import DATA, headless_server, load_platforms
from .q_learning import Action, State, choose_action, encode, update
from .rewards import MAX_STEPS, Outcome, Platform
from .train import ROOT, request, step_frame


@dataclass(frozen=True)
class Move:
    action: Action
    heading_offset: int


MOVES = (
    Move(Action.IDLE, 0),
    *(
        Move(action, offset)
        for action in (Action.WALK, Action.RUN, Action.WALK_JUMP, Action.RUN_JUMP)
        for offset in (0, 90, 180, 270)
    ),
)
HeadingTable = dict[tuple[State, Move], float]


@dataclass(frozen=True)
class Jump:
    start: tuple[float, float, float]
    target: Platform
    heading_degrees: float

    @classmethod
    def from_platforms(cls, start: Platform, target: Platform) -> "Jump":
        x = (start.min_x + start.max_x) / 2
        z = (start.min_z + start.max_z) / 2
        dx = (target.min_x + target.max_x) / 2 - x
        dz = (target.min_z + target.max_z) / 2 - z
        # Minecraft zero faces +Z, and positive yaw rotates toward -X.
        heading = degrees(atan2(-dx, dz)) % 360
        return cls((x, start.top_y, z), target, heading)


def train_episode(
    stdin: IO[str],
    stdout: IO[str],
    jump: Jump,
    table: HeadingTable,
    epsilon: float,
    rng: Random,
) -> tuple[Outcome, int, float]:
    previous = decode_frame(
        request(
            stdin,
            stdout,
            {"op": "reset", "start": jump.start, "yaw": jump.heading_degrees},
        )
    )
    first_heading = jump.heading_degrees
    for steps in range(1, MAX_STEPS + 1):
        move = choose_action(
            table, encode(previous, jump.target), MOVES, epsilon=epsilon, rng=rng
        )
        heading = (jump.heading_degrees + move.heading_offset) % 360
        if steps == 1:
            first_heading = heading
        current = step_frame(
            stdin,
            stdout,
            {"op": "step", "action": move.action, "yaw": heading},
            jump.target,
            steps,
        )
        result = update(
            table,
            previous,
            move,
            current,
            jump.target,
            steps,
            MOVES,
            alpha=0.5,
            gamma=0.95,
        )
        if result is not Outcome.RUNNING:
            return result, steps, first_heading
        previous = current
    raise RuntimeError("The reward rules did not terminate the episode")


class Options(argparse.Namespace):
    map: int
    jump: int
    episodes: int
    seed: int
    jar: Path
    world: Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=int, required=True, choices=(1, 2, 3))
    parser.add_argument(
        "--jump", type=int, default=1, help="Number of the landing to practice"
    )
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("jar", type=Path)
    parser.add_argument("world", type=Path)
    options = parser.parse_args(namespace=Options())

    platforms = load_platforms(DATA / f"map{options.map}-platforms.csv")
    if not 1 <= options.jump < len(platforms):
        parser.error(f"--jump must be between 1 and {len(platforms) - 1}")
    if options.episodes < 1:
        parser.error("--episodes must be positive")

    jump = Jump.from_platforms(platforms[options.jump - 1], platforms[options.jump])
    table: HeadingTable = {}
    rng = Random(options.seed)
    with (
        headless_server(
            options.jar.resolve(),
            options.world.resolve(),
            lower_landing_21=options.map == 3,
        ) as env,
        subprocess.Popen(
            ["node", "src/minecraft.ts"],
            cwd=ROOT,
            text=True,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as bot,
    ):
        stdin, stdout = bot.stdin, bot.stdout
        if stdin is None or stdout is None:
            raise RuntimeError("Could not open the bot pipes")
        try:
            for episode in range(1, options.episodes + 1):
                epsilon = 0.65 - 0.55 * (episode - 1) / max(1, options.episodes - 1)
                result, steps, first_heading = train_episode(
                    stdin, stdout, jump, table, epsilon, rng
                )
                print(
                    json.dumps(
                        {
                            "episode": episode,
                            "outcome": result.value,
                            "steps": steps,
                            "first_heading_degrees": first_heading,
                        }
                    ),
                    flush=True,
                )
        finally:
            with suppress(BrokenPipeError):
                stdin.close()
            try:
                bot.wait(timeout=5)
            except subprocess.TimeoutExpired:
                bot.kill()
                bot.wait()
        if bot.returncode != 0:
            raise RuntimeError(f"The Minecraft bot exited with status {bot.returncode}")
    print(
        json.dumps({"map": options.map, "jump": options.jump, "q_entries": len(table)})
    )


if __name__ == "__main__":
    main()
