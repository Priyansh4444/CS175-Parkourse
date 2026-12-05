"""Train and run one tile-coded Q-table for every jump of Maps 1-3.

    python -m parkour.general train --seed 17
    python -m parkour.general evaluate checkpoints/general-seed17.json
    python -m parkour.general run checkpoints/general-seed17.json --map 1

Training uses only the training jumps (see `jumps.split`). Evaluation scores
validation and held-out jumps from 12 starts each, and runs every course from
12 starts without resets: a run ends at its first miss. The table is never
updated outside training.
"""

import argparse
import json
from collections import Counter
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from random import Random
from typing import IO, Literal, cast

from scripts.smoke import array_items, decode_frame

from .courses import COURSES
from .jumps import MAPS, Jump, JumpFrame, all_jumps, jumps_of, on_takeoff, split
from .q_learning import ACTIONS, Action
from .rewards import (
    FALL_REWARD,
    LAND_REWARD,
    MAX_STEPS,
    STEP_PENALTY,
    Frame,
    is_landing,
)
from .tiles import REPLAYS, Keys, ReadTable, Table, encode, load, save, update, values
from .train import ROOT, open_bot, request

Pipes = tuple[IO[str], IO[str]]
End = Literal["landed", "fell", "other_platform", "timeout"]
Mode = Literal["center", "rest", "moving"]
Transition = tuple[Keys, int, float, Keys | None]

EDGE_MARGIN = 0.21
"""Random starts stay this far inside the takeoff platform's edges."""
WARM_UP = (Action.WALK, Action.RUN, Action.BACK)
"""A moving start holds one of these for 1-2 ticks, so its speed is real physics."""
BASE_EPISODES = 24000
BASE_EPSILON = (0.85, 0.08)
MAX_HOLD = 4
"""An exploratory action repeats for 1 to MAX_HOLD decisions, so runs build speed."""
STARTS = 12
VALIDATION_SEED = 74011
TEST_SEED = 96181
ROUTE_SEED = 53281


def advance(pipes: Pipes, action: Action, yaw: float, ticks: int = 2) -> list[Frame]:
    reply = request(
        *pipes, {"op": "step", "action": action, "yaw": yaw, "ticks": ticks}
    )
    return [decode_frame(item) for item in array_items(reply)]


def reset(pipes: Pipes, position: tuple[float, float, float], yaw: float) -> Frame:
    return decode_frame(request(*pipes, {"op": "reset", "start": position, "yaw": yaw}))


def start_mode(rng: Random) -> Mode:
    roll = rng.random()
    return "center" if roll < 0.15 else "rest" if roll < 0.55 else "moving"


def prepare(pipes: Pipes, jump: Jump, rng: Random, mode: Mode) -> Frame:
    """Put the bot on the takeoff platform: centered, at rest, or already moving."""
    source = jump.source
    for _ in range(12):
        if mode == "center":
            pose = (
                (source.min_x + source.max_x) / 2,
                source.top_y,
                (source.min_z + source.max_z) / 2,
            )
        else:
            x = rng.uniform(source.min_x + EDGE_MARGIN, source.max_x - EDGE_MARGIN)
            z = rng.uniform(source.min_z + EDGE_MARGIN, source.max_z - EDGE_MARGIN)
            pose = (x, source.top_y, z)
        yaw = JumpFrame(pose, jump).yaw
        frame = reset(pipes, pose, yaw)
        if mode == "moving":
            action = rng.choice(WARM_UP)
            frame = advance(pipes, action, yaw, rng.choice((1, 2)))[-1]
        if is_landing(frame, source):
            return frame
    raise RuntimeError(f"Could not prepare a grounded start for jump {jump.id}")


def result(frames: list[Frame], jump: Jump, step: int) -> End | None:
    for frame in frames:
        if is_landing(frame, jump.target):
            return "landed"
        if frame["position"][1] < min(jump.source.top_y, jump.target.top_y) - 1:
            return "fell"
        # Minecraft can report ground contact just past a platform's edge. Call it
        # a wrong landing only if the bot stands on another platform.
        if frame["on_ground"] and any(is_landing(frame, p) for p in jump.others):
            return "other_platform"
    return "timeout" if step == MAX_STEPS else None


def attempt(
    pipes: Pipes,
    jump: Jump,
    frame: Frame,
    table: ReadTable,
    rng: Random,
    *,
    epsilon: float = 0.0,
    train: bool = False,
    reaim: bool = True,
    landing_tick: bool = True,
) -> tuple[End, Frame, int]:
    """Play one jump from `frame`, choosing a button every two ticks.

    With `reaim`, the heading and the jump frame are recomputed after every
    decision that leaves the bot on the takeoff platform. With `landing_tick`,
    a decision stops after a tick that ends the jump, so the next jump starts
    from the landing frame instead of a second, airborne tick. With `train`,
    `table` must be writable: every decision updates it and a landing episode
    is replayed backward.
    """
    view = JumpFrame(frame["position"], jump)
    keys = encode(frame, view)
    trace: list[Transition] = []
    held = action = 0
    for step in range(1, MAX_STEPS + 1):
        if held:
            held -= 1
        elif train and rng.random() < epsilon:
            action = rng.randrange(len(ACTIONS))
            held = rng.randrange(MAX_HOLD)
        else:
            scores = values(table, keys)
            best = max(scores)
            action = rng.choice([i for i, score in enumerate(scores) if score == best])
        button = ACTIONS[action]
        if landing_tick:
            frames = advance(pipes, button, view.yaw, ticks=1)
            if result(frames, jump, 0) is None:
                frames += advance(pipes, button, view.yaw, ticks=1)
        else:
            frames = advance(pipes, button, view.yaw)
        end = result(frames, jump, step)
        frame = frames[-1]
        if reaim and end is None and on_takeoff(frame, jump):
            view = JumpFrame(frame["position"], jump)
        after = None if end else encode(frame, view)
        if train:
            reward = STEP_PENALTY
            if end == "landed":
                reward += LAND_REWARD
            elif end in ("fell", "other_platform"):
                reward += FALL_REWARD
            update(cast(Table, table), keys, action, reward, after)
            trace.append((keys, action, reward, after))
        if end:
            if train and end == "landed":
                for _ in range(REPLAYS):
                    for transition in reversed(trace):
                        update(cast(Table, table), *transition)
            return end, frame, step
        assert after is not None
        keys = after
    raise AssertionError("The jump did not end")


@contextmanager
def bots(
    live: bool = False, maps: tuple[str, ...] = MAPS
) -> Generator[dict[str, Pipes]]:
    with ExitStack() as stack:
        yield {m: stack.enter_context(open_bot(m, live)) for m in maps}


def train_base(pipes: dict[str, Pipes], seed: int, episodes: int) -> Table:
    """Learn from isolated starts on random training jumps, from an empty table.

    The heading stays fixed at each jump's first frame and decisions always
    hold two ticks, as the stored base tables were trained. Later stages and
    every evaluation re-aim and hand over on the landing tick.
    """
    training = split(all_jumps())["train"]
    rng = Random(seed)
    table: Table = {}
    ends: Counter[str] = Counter()
    low, high = BASE_EPSILON[1], BASE_EPSILON[0]
    for episode in range(1, episodes + 1):
        jump = rng.choice(training)
        start = prepare(pipes[jump.map], jump, rng, start_mode(rng))
        epsilon = high - (high - low) * (episode - 1) / max(1, episodes - 1)
        end, *_ = attempt(
            pipes[jump.map],
            jump,
            start,
            table,
            rng,
            epsilon=epsilon,
            train=True,
            reaim=False,
            landing_tick=False,
        )
        ends[end] += 1
        if episode % 3000 == 0 or episode == episodes:
            print(
                json.dumps({"episode": episode, "ends": ends, "rows": len(table)}),
                flush=True,
            )
            ends.clear()
    return table


def score(
    pipes: dict[str, Pipes], jumps: list[Jump], table: ReadTable, seed: int
) -> int:
    """Landings from 12 starts per jump: centered, 5 at rest, 6 moving."""
    landed = 0
    for jump in jumps:
        for i in range(STARTS):
            mode: Mode = "center" if i == 0 else "rest" if i < 6 else "moving"
            frame = prepare(
                pipes[jump.map], jump, Random(f"{seed}/{jump.id}/{i}"), mode
            )
            end, *_ = attempt(
                pipes[jump.map],
                jump,
                frame,
                table,
                Random(f"{seed}/{jump.id}/{i}/action"),
            )
            landed += end == "landed"
    return landed


def run_course(
    pipes: Pipes, map_number: str, table: ReadTable, trial: int
) -> list[End]:
    """Play a course without resets until the first miss.

    Trial 0 starts at the map's spawn; odd trials start at rest and even
    trials moving, at random spots on the spawn platform.
    """
    route = jumps_of(map_number)
    first = route[0]
    key = f"{ROUTE_SEED}/{map_number}/{trial}"
    if trial == 0:
        spawn = COURSES[map_number].start
        frame = reset(pipes, spawn, JumpFrame(spawn, first).yaw)
    else:
        frame = prepare(pipes, first, Random(key), "rest" if trial % 2 else "moving")
    ends: list[End] = []
    for jump in route:
        rng = Random(500 + jump.number if trial == 0 else f"{key}/{jump.number}")
        end, frame, _ = attempt(pipes, jump, frame, table, rng)
        ends.append(end)
        if end != "landed":
            break
    return ends


def landed_prefix(ends: list[End]) -> int:
    return sum(end == "landed" for end in ends)


class Options(argparse.Namespace):
    command: str
    seed: int
    episodes: int
    out: Path | None
    table: Path
    map: list[str]
    starts: int
    live: bool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train", help="learn a table from an empty start")
    trainer.add_argument("--seed", type=int, default=17)
    trainer.add_argument("--episodes", type=int, default=BASE_EPISODES)
    trainer.add_argument("--out", type=Path)
    evaluator = commands.add_parser("evaluate", help="validation, held-out, and routes")
    evaluator.add_argument("table", type=Path)
    runner = commands.add_parser("run", help="run courses without resets")
    runner.add_argument("table", type=Path)
    runner.add_argument("--map", nargs="+", choices=MAPS, default=list(MAPS))
    runner.add_argument("--starts", type=int, default=STARTS)
    runner.add_argument(
        "--live", action="store_true", help="use the running Minecraft server"
    )
    options = parser.parse_args(namespace=Options())

    if options.command == "train":
        out = options.out or ROOT / "checkpoints" / f"general-seed{options.seed}.json"
        with bots() as pipes:
            table = train_base(pipes, options.seed, options.episodes)
        save(
            out,
            table,
            {"stage": "base", "seed": options.seed, "episodes": options.episodes},
        )
        print(json.dumps({"saved": str(out), "rows": len(table)}))
        return

    table, _ = load(options.table)
    if options.command == "evaluate":
        sets = split(all_jumps())
        with bots() as pipes:
            routes = {
                m: [
                    landed_prefix(run_course(pipes[m], m, table, t))
                    for t in range(STARTS)
                ]
                for m in MAPS
            }
            report = {
                "validation": f"{score(pipes, sets['validation'], table, VALIDATION_SEED)}"
                f"/{STARTS * len(sets['validation'])}",
                "heldout": f"{score(pipes, sets['heldout'], table, TEST_SEED)}"
                f"/{STARTS * len(sets['heldout'])}",
                "routes": sum(sum(prefixes) for prefixes in routes.values()),
                **{f"map{m}": prefixes for m, prefixes in routes.items()},
            }
        print(json.dumps(report))
        return

    if options.live and len(options.map) != 1:
        parser.error("--live runs one map: load that map's world on the server")
    for m in options.map:
        with open_bot(m, options.live) as pipes:
            prefixes = [
                landed_prefix(run_course(pipes, m, table, t))
                for t in range(options.starts)
            ]
        print(
            json.dumps(
                {
                    "map": m,
                    "jumps": len(jumps_of(m)),
                    "landed_in_a_row": prefixes,
                    "best": max(prefixes),
                    "total": sum(prefixes),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
