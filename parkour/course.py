"""Per-step tabular Q-learning on a whole course: the plan from our first presentation.

Every 0.1 s (two game ticks) the bot reads five numbers about the next platform,
looks up that row of the Q-table, and presses one of seven buttons. The course
file gives the platform order, and the bot is turned to face the next platform
(direction is not learned). Momentum carries from one jump into the next.

    State     5 numbers, binned: distance ahead to the next platform's center,
              height difference, forward speed, up-or-down speed, on the ground
    Actions   wait, walk, run, walk + jump, run + jump, back (S), sneak
    Reward    +1 for landing on the next platform, -1 for falling, -0.01 per step
    Update    new = old + 0.1 x (reward + 0.99 x best next score - old)
    Explore   epsilon-greedy, epsilon from 1.0 down to 0.05

A fall resets the bot to the last platform it landed on, both in training and
in the full-course runs, and is counted.

    python -m parkour.course train --map 1
    python -m parkour.course run --map 1 [--live]
"""

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import IO

from scripts.smoke import array_items, decode_frame

from .courses import COURSES
from .layouts import MAPS, Vec
from .rewards import Frame, Platform
from .train import ROOT, open_bot, request

ACTIONS = ("idle", "walk", "run", "walk_jump", "run_jump", "back", "sneak")
ALPHA = 0.1
GAMMA = 0.99
EPSILON_START, EPSILON_END = 1.0, 0.05
STEP_REWARD, LAND_REWARD, FALL_REWARD = -0.01, 1.0, -1.0
MAX_HOLD = 4

# Each measurement is clipped to [low, high] and cut into bins of this width.
BINS = {
    "distance_ahead": (0.25, -2.0, 8.0),  # blocks to the next platform's center
    "height": (0.5, -4.0, 4.0),  # next platform top minus the bot's feet
    "forward_speed": (0.05, -0.4, 0.4),  # blocks per tick, toward the platform
    "vertical_speed": (0.1, -1.2, 0.6),  # blocks per tick
}
State = tuple[int, int, int, int, int]
QTable = dict[State, list[float]]


@dataclass(frozen=True)
class Course:
    """A map's platforms in landing order. Platform 0 is where the bot starts."""

    number: str
    platforms: tuple[Platform, ...]
    start: Vec

    @property
    def jumps(self) -> int:
        return len(self.platforms) - 1


def load_course(number: str) -> Course:
    with (MAPS / f"map{number}-platforms.csv").open(newline="") as source:
        platforms = tuple(
            Platform(
                min_x=float(r["min_x"]),
                max_x=float(r["max_x"]),
                min_z=float(r["min_z"]),
                max_z=float(r["max_z"]),
                top_y=float(r["top_y"]),
            )
            for r in csv.DictReader(source)
        )
    return Course(number, platforms, COURSES[number].start)


def center(p: Platform) -> tuple[float, float]:
    return (p.min_x + p.max_x) / 2, (p.min_z + p.max_z) / 2


def facing(position: Vec, target: Platform) -> float:
    """Yaw in degrees that faces the target's center (0 faces +z)."""
    cx, cz = center(target)
    return math.degrees(math.atan2(-(cx - position[0]), cz - position[2]))


def encode(frame: Frame, target: Platform) -> State:
    """The five numbers, measured toward the next platform, then binned."""
    (x, y, z), (vx, vy, vz) = frame["position"], frame["velocity"]
    cx, cz = center(target)
    dx, dz = cx - x, cz - z
    length = math.hypot(dx, dz) or 1.0
    fx, fz = dx / length, dz / length
    numbers = (length, target.top_y - y, vx * fx + vz * fz, vy)
    bins = tuple(
        math.floor(min(high, max(low, value)) / width)
        for value, (width, low, high) in zip(numbers, BINS.values(), strict=True)
    )
    return (bins[0], bins[1], bins[2], bins[3], int(frame["on_ground"]))


def scores(table: QTable, state: State) -> list[float]:
    return table.get(state, [0.0] * len(ACTIONS))


def choose(table: QTable, state: State, epsilon: float, rng: Random) -> int:
    """Epsilon-greedy: a random button with probability epsilon, else a best one."""
    if rng.random() < epsilon:
        return rng.randrange(len(ACTIONS))
    row = scores(table, state)
    best = max(row)
    return rng.choice([a for a, value in enumerate(row) if value == best])


def update(
    table: QTable, state: State, action: int, reward: float, after: State, final: bool
) -> None:
    """One-step Q-learning. A fall or the last landing has no future score."""
    future = 0.0 if final else max(scores(table, after))
    row = table.setdefault(state, [0.0] * len(ACTIONS))
    row[action] += ALPHA * (reward + GAMMA * future - row[action])


def landed(frame: Frame, target: Platform) -> bool:
    x, y, z = frame["position"]
    inside = target.min_x <= x <= target.max_x and target.min_z <= z <= target.max_z
    return frame["on_ground"] and inside and abs(y - target.top_y) <= 0.1


class Run:
    """The bot on a course: where it is, which platform it stands on, and resets."""

    def __init__(self, course: Course, pipes: tuple[IO[str], IO[str]]) -> None:
        self.course, self.pipes = course, pipes
        self.platform = 0
        self.resets = 0
        self.falls = [0] * course.jumps
        self.frame = self.reset_to(0, course.start)

    @property
    def target(self) -> Platform:
        return self.course.platforms[self.platform + 1]

    @property
    def done(self) -> bool:
        return self.platform == self.course.jumps

    def reset_to(self, platform: int, pose: Vec | None = None) -> Frame:
        p = self.course.platforms[platform]
        cx, cz = center(p)
        start = pose or (cx, p.top_y, cz)
        self.platform = platform
        nxt = self.course.platforms[min(platform + 1, self.course.jumps)]
        message = {"op": "reset", "start": list(start), "yaw": facing(start, nxt)}
        self.frame = decode_frame(request(*self.pipes, message))
        return self.frame

    def step(self, action: int) -> tuple[float, bool, bool]:
        """Hold one button for two ticks. Returns (reward, landed, fell)."""
        target = self.target
        message = {
            "op": "step",
            "action": ACTIONS[action],
            "yaw": facing(self.frame["position"], target),
            "ticks": 2,
        }
        floor = min(self.course.platforms[self.platform].top_y, target.top_y) - 1.5
        for item in array_items(request(*self.pipes, message)):
            self.frame = decode_frame(item)
            if landed(self.frame, target):
                self.platform += 1
                return STEP_REWARD + LAND_REWARD, True, False
            if self.frame["position"][1] < floor:
                return STEP_REWARD + FALL_REWARD, False, True
        return STEP_REWARD, False, False


def play(
    run: Run,
    table: QTable,
    rng: Random,
    *,
    epsilon: float,
    learn: bool,
    max_steps: int,
    on_event: "callable[[dict[str, object]], None] | None" = None,  # type: ignore[valid-type]
) -> dict[str, object]:
    """Play until the course is done or the step budget runs out."""
    steps = landings = 0
    held, hold = 0, 0
    while not run.done and steps < max_steps:
        state = encode(run.frame, run.target)
        if hold:
            action, hold = held, hold - 1
        elif learn and rng.random() < epsilon:
            # Exploring holds one random button for 1-4 steps, so tries include run-ups.
            action = held = rng.randrange(len(ACTIONS))
            hold = rng.randint(1, MAX_HOLD) - 1
        else:
            action = choose(table, state, 0.0, rng)
        reward, landed_now, fell = run.step(action)
        steps += 1
        final = fell or run.done
        if learn:
            after = state if final else encode(run.frame, run.target)
            update(table, state, action, reward, after, final)
        if landed_now:
            landings += 1
            if on_event:
                on_event({"landed": run.platform, "of": run.course.jumps, "steps": steps})
        if fell:
            run.resets += 1
            run.falls[run.platform] += 1
            if on_event:
                on_event({"fell_from": run.platform, "resets": run.resets})
            run.reset_to(run.platform)
    return {"landed": landings, "jumps": run.course.jumps, "resets": run.resets,
            "steps": steps, "finished": run.done}


def save(table: QTable, path: Path, **meta: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = {",".join(map(str, s)): v for s, v in table.items()}
    path.write_text(json.dumps({"bins": BINS, "actions": ACTIONS, **meta, "q": rows}))


def load(path: Path) -> QTable:
    data = json.loads(path.read_text())
    if data["bins"] != {k: list(v) for k, v in BINS.items()} or tuple(data["actions"]) != ACTIONS:
        raise ValueError(f"{path} was saved with different bins or buttons")
    return {tuple(map(int, k.split(","))): v for k, v in data["q"].items()}  # type: ignore[misc]


def checkpoint(number: str) -> Path:
    return ROOT / "checkpoints" / f"course-map-{number}.json"


def train(number: str, episodes: int, seed: int, check_every: int) -> QTable:
    """Episodes start at the map start or a random platform, so every jump gets practice."""
    course = load_course(number)
    table: QTable = {}
    rng = Random(seed)
    with open_bot(number, False) as pipes:
        run = Run(course, pipes)
        for episode in range(1, episodes + 1):
            epsilon = EPSILON_START - (EPSILON_START - EPSILON_END) * episode / episodes
            # Practice where it fails: start on a platform in proportion to its falls.
            weights = [1 + f for f in run.falls]
            platform = 0 if rng.random() < 0.25 else rng.choices(range(course.jumps), weights)[0]
            run.resets = 0
            run.reset_to(platform, course.start if platform == 0 else None)
            play(run, table, rng, epsilon=epsilon, learn=True, max_steps=200)
            if episode % check_every == 0 or episode == episodes:
                run.resets = 0
                run.reset_to(0, course.start)
                result = play(run, table, Random(0), epsilon=0, learn=False, max_steps=3000)
                print(json.dumps({"episode": episode, "epsilon": round(epsilon, 3),
                                  "rows": len(table), **result}), flush=True)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
    trainer.add_argument("--map", choices=("1", "2", "3"), required=True)
    trainer.add_argument("--episodes", type=int, default=20000)
    trainer.add_argument("--seed", type=int, default=11)
    trainer.add_argument("--check-every", type=int, default=1000)
    runner = commands.add_parser("run")
    runner.add_argument("--map", choices=("1", "2", "3"), required=True)
    runner.add_argument("--live", action="store_true")
    options = parser.parse_args()
    if options.command == "train":
        table = train(options.map, options.episodes, options.seed, options.check_every)
        save(table, checkpoint(options.map), seed=options.seed, episodes=options.episodes)
        return
    table = load(checkpoint(options.map))
    course = load_course(options.map)
    with open_bot(options.map, options.live) as pipes:
        run = Run(course, pipes)
        result = play(run, table, Random(0), epsilon=0, learn=False, max_steps=3000,
                      on_event=lambda e: print(json.dumps(e), flush=True))
    print(json.dumps({"map": options.map, "live": options.live, **result}))


if __name__ == "__main__":
    main()
