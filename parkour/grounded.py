"""Tabular Q-learning that makes one decision per jump, while the bot is grounded.

The bot always faces the target, so every jump is treated as a straight jump.
The state bins what the bot sees along the line from its feet to the target's
center: room to the takeoff edge, room behind it, the gap, the landing depth, and
the height change. The action is one routine, timed in ticks: back up, sprint,
sprint-jump, keep sprinting in the air, then release. Once the routine starts,
the policy is never asked again, so there are no midair decisions.

Each jump is one decision, so an episode has one reward and no next state. The
Q-learning target is just the return, and Q[s][a] is the sample average of the
returns seen after choosing routine a in state s.
"""

import argparse
import json
import subprocess
from collections import Counter
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager, suppress
from math import atan2, ceil, degrees, floor, hypot, inf, isfinite
from pathlib import Path
from random import Random
from typing import IO, NamedTuple

from scripts.smoke import array_items, decode_frame, object_fields

from .layouts import Layout, Vec, course_layout, encyclopedia, training_grid
from .rewards import FALL_REWARD, LAND_REWARD, Platform, is_landing
from .train import ROOT, request

FORMAT = "parkourse-grounded"
VERSION = 1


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
            ("idle", 60),
        ]
        return [(move, ticks) for move, ticks in phases if ticks]


ROUTINES = tuple(
    Routine(back, run, air)
    for back in (0, 2, 4, 6, 8)
    for run in range(15)
    for air in (2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32)
)

EDGE_BIN = 0.0125
"""Room to the takeoff edge decides the jump tick, so it gets fine bins."""
BACK_BIN = 0.25
GAP_BIN = 0.5
DEPTH_BIN = 0.5
LOWEST_RISE, HIGHEST_RISE = -6, 2
"""Drops deeper than six blocks share one bin."""
EPSILON = 0.1


class State(NamedTuple):
    edge: int
    back: int
    gap: int
    depth: int
    rise: int


Values = list[float]
Table = dict[State, tuple[Values, list[int]]]
"""Each state's routine values and how many returns each value averages."""


def aim(pose: Vec, target: Platform) -> float:
    """Yaw in degrees that faces the target's center (0 faces +z)."""
    dx = (target.min_x + target.max_x) / 2 - pose[0]
    dz = (target.min_z + target.max_z) / 2 - pose[2]
    return degrees(atan2(-dx, dz))


def ray_span(
    pose: Vec, direction: tuple[float, float], box: Platform
) -> tuple[float, float]:
    """Distances along a horizontal ray where it is inside a platform."""
    near, far = -inf, inf
    for origin, step, low, high in (
        (pose[0], direction[0], box.min_x, box.max_x),
        (pose[2], direction[1], box.min_z, box.max_z),
    ):
        if abs(step) < 1e-9:
            if not low <= origin <= high:
                return inf, -inf
            continue
        a, b = (low - origin) / step, (high - origin) / step
        near, far = max(near, min(a, b)), min(far, max(a, b))
    return near, far


def encode(pose: Vec, layout: Layout) -> State:
    """Bin the geometry seen along the line from the bot to the target center."""
    t = layout.target
    dx = (t.min_x + t.max_x) / 2 - pose[0]
    dz = (t.min_z + t.max_z) / 2 - pose[2]
    length = hypot(dx, dz)
    direction = (dx / length, dz / length)
    behind, edge = ray_span(pose, direction, layout.start)
    enter, leave = ray_span(pose, direction, t)
    if not (isfinite(edge) and isfinite(enter)):
        raise ValueError(f"{layout.name}: the bot is not facing its platforms")
    rise = round(t.top_y - layout.start.top_y)
    return State(
        edge=floor(edge / EDGE_BIN),
        back=floor(min(-behind, 1.0) / BACK_BIN),
        gap=floor((enter - edge) / GAP_BIN),
        depth=floor(min(leave - enter, 2.0) / DEPTH_BIN),
        rise=max(LOWEST_RISE, min(HIGHEST_RISE, rise)),
    )


def episode_return(ending: str, ticks: int) -> float:
    """Landing or fall reward, minus one per two-tick step, like the per-step table."""
    terminal = {"landed": LAND_REWARD, "fell": FALL_REWARD, "timeout": 0.0}[ending]
    return terminal - ceil(ticks / 2)


def choose(table: Table, state: State, rng: Random) -> int | None:
    """Greedy routine for a state, ties broken at random. None if never visited."""
    if state not in table:
        return None
    values = table[state][0]
    best = max(values)
    return rng.choice([i for i, v in enumerate(values) if v == best])


Policy = dict[State, tuple[int, ...]]
"""A frozen greedy policy: each visited state's best routines (ties kept)."""


def greedy_policy(table: Table) -> Policy:
    """Precompute the argmax once, so a decision is one dictionary lookup."""
    policy: Policy = {}
    for state, (values, _) in table.items():
        best = max(values)
        policy[state] = tuple(i for i, v in enumerate(values) if v == best)
    return policy


def act(policy: Policy, state: State, rng: Random) -> int | None:
    """The frozen policy's routine for a state, or None if training never saw it."""
    best = policy.get(state)
    return None if best is None else rng.choice(best)


def learn(table: Table, state: State, routine: int, value: float) -> None:
    values, counts = table.setdefault(
        state, ([0.0] * len(ROUTINES), [0] * len(ROUTINES))
    )
    counts[routine] += 1
    values[routine] += (value - values[routine]) / counts[routine]


class Simulator:
    """The offline routine player in src/routines.ts."""

    def __init__(self, stdin: IO[str], stdout: IO[str]) -> None:
        self.stdin, self.stdout = stdin, stdout
        self.world: tuple[tuple[int, int, int], ...] | None = None

    def play(self, layout: Layout, pose: Vec, routine: Routine) -> tuple[str, int]:
        # Compare the blocks themselves; two layouts may share a name.
        if self.world != layout.solid:
            request(self.stdin, self.stdout, {"op": "world", "solid": layout.solid})
            self.world = layout.solid
        t = layout.target
        result = object_fields(
            request(
                self.stdin,
                self.stdout,
                {
                    "op": "play",
                    "start": pose,
                    "yaw": aim(pose, t),
                    "target": [t.min_x, t.max_x, t.min_z, t.max_z, t.top_y],
                    "floor": layout.floor,
                    "steps": routine.steps(),
                },
            )
        )
        ending, ticks = result["ending"], result["ticks"]
        if not isinstance(ending, str) or not isinstance(ticks, int):
            raise ValueError(f"Bad routine result {result!r}")
        return ending, ticks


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


def shifted(layout: Layout, rng: Random, spread: float) -> Vec:
    """A start position up to spread blocks from the nominal pose, kept on the platform."""
    x, y, z = layout.pose
    s = layout.start
    return (
        min(max(x + rng.uniform(-spread, spread), s.min_x + 0.2), s.max_x - 0.2),
        y,
        min(max(z + rng.uniform(-spread, spread), s.min_z + 0.2), s.max_z - 0.2),
    )


def train(
    sim: Simulator,
    layouts: Sequence[Layout],
    episodes: int,
    seed: int,
    spread: float,
) -> Table:
    """Epsilon-greedy over routines from random grounded starts."""
    table: Table = {}
    rng = Random(seed)
    for episode in range(1, episodes + 1):
        layout = rng.choice(layouts)
        pose = shifted(layout, rng, spread)
        state = encode(pose, layout)
        routine = choose(table, state, rng)
        if routine is None or rng.random() < EPSILON:
            routine = rng.randrange(len(ROUTINES))
        ending, ticks = sim.play(layout, pose, ROUTINES[routine])
        learn(table, state, routine, episode_return(ending, ticks))
        if episode % 10000 == 0:
            print(
                json.dumps({"episode": episode, "states": len(table)}),
                flush=True,
            )
    return table


def save(table: Table, path: Path, **metadata: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        "format_version": VERSION,
        **metadata,
        "routines": [list(r) for r in ROUTINES],
        "bins": [EDGE_BIN, BACK_BIN, GAP_BIN, DEPTH_BIN, LOWEST_RISE, HIGHEST_RISE],
        "states": [
            {"state": list(s), "values": v, "counts": n} for s, (v, n) in table.items()
        ],
    }
    path.write_text(json.dumps(payload) + "\n", encoding="utf8")


def load(path: Path) -> Table:
    saved = json.loads(path.read_text(encoding="utf8"))
    expected = [EDGE_BIN, BACK_BIN, GAP_BIN, DEPTH_BIN, LOWEST_RISE, HIGHEST_RISE]
    if (
        saved.get("format") != FORMAT
        or saved.get("format_version") != VERSION
        or saved.get("bins") != expected
        or [tuple(r) for r in saved.get("routines", [])] != list(ROUTINES)
    ):
        raise ValueError(f"{path} was saved with a different state or routine set")
    return {
        State(*row["state"]): (row["values"], row["counts"]) for row in saved["states"]
    }


Chooser = Callable[[Vec], int | None]
"""Maps the grounded reset position to a routine index, or None to abstain."""


def run_live(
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
        return "unseen", None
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


LAYOUT_SETS = {
    "maps": lambda: [course_layout(n) for n in ("1", "2", "3")],
    "grid": training_grid,
}


def evaluate_offline(
    sim: Simulator, policy: Policy, layout: Layout, starts: list[Vec]
) -> Counter[str]:
    results: Counter[str] = Counter()
    for i, pose in enumerate(starts):
        index = act(policy, encode(pose, layout), Random(i))
        if index is None:
            results["unseen"] += 1
            continue
        results[sim.play(layout, pose, ROUTINES[index])[0]] += 1
    return results


def reachable(sim: Simulator, layout: Layout, pose: Vec) -> bool:
    """Whether any routine lands from this start: the ceiling for any policy here."""
    return any(sim.play(layout, pose, r)[0] == "landed" for r in ROUTINES)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train", help="fill the table offline")
    trainer.add_argument("--set", choices=LAYOUT_SETS, default="maps")
    trainer.add_argument("--episodes", type=int, default=300000)
    trainer.add_argument("--seed", type=int, default=17)
    trainer.add_argument("--out", type=Path)
    evaluator = commands.add_parser("evaluate", help="greedy, with learning off")
    evaluator.add_argument("checkpoint", type=Path)
    evaluator.add_argument("--set", choices=("maps", "encyclopedia"), default="maps")
    evaluator.add_argument("--starts", type=int, default=100)
    evaluator.add_argument("--map", choices=("1", "2", "3"))
    evaluator.add_argument("--live", action="store_true")
    options = parser.parse_args()

    if options.command == "train":
        # Map starts shift up to 0.25 blocks. Encyclopedia-style layouts use the whole block.
        spread = 0.25 if options.set == "maps" else 0.3
        out = options.out or ROOT / "checkpoints" / f"grounded-{options.set}.json"
        with simulator() as sim:
            table = train(
                sim, LAYOUT_SETS[options.set](), options.episodes, options.seed, spread
            )
        save(table, out, set=options.set, episodes=options.episodes, seed=options.seed)
        print(json.dumps({"states": len(table), "saved": str(out)}))
        return

    policy = greedy_policy(load(options.checkpoint))
    if options.live:
        evaluate_live(lambda layout: tabular_chooser(policy, layout), options)
        return
    rng = Random(90731)
    with simulator() as sim:
        if options.set == "maps":
            for number in ("1", "2", "3"):
                layout = course_layout(number)
                starts = [shifted(layout, rng, 0.2) for _ in range(options.starts)]
                starts[0] = layout.pose
                result = evaluate_offline(sim, policy, layout, starts)
                print(json.dumps({"layout": layout.name, **result}), flush=True)
            return
        totals: Counter[str] = Counter()
        for jump, layout in encyclopedia():
            result: Counter[str] = Counter()
            for i in range(options.starts):
                pose = shifted(layout, rng, 0.3)
                index = act(policy, encode(pose, layout), Random(i))
                ending = (
                    "unseen"
                    if index is None
                    else sim.play(layout, pose, ROUTINES[index])[0]
                )
                result[ending] += 1
                # A start counts toward the ceiling if any routine can land from it.
                if ending == "landed" or reachable(sim, layout, pose):
                    result["reachable"] += 1
            totals.update(
                {"landed": result["landed"], "reachable": result["reachable"]}
            )
            row = {
                "jump": jump.name,
                "difficulty": jump.difficulty,
                "needs_bhop": jump.needs_bhop,
            }
            print(json.dumps({**row, **result}), flush=True)
        print(json.dumps({"encyclopedia": dict(totals)}))


def tabular_chooser(policy: Policy, layout: Layout) -> Chooser:
    return lambda position: act(policy, encode(position, layout), Random(0))


def evaluate_live(
    chooser: Callable[[Layout], Chooser], options: argparse.Namespace
) -> None:
    """Run starts on the map server that is already running, one reset each."""
    from .train import open_bot

    if options.map is None:
        raise SystemExit("--live needs --map with that map's server running")
    layout = course_layout(options.map)
    rng = Random(90731 + int(options.map))
    starts = [layout.pose] + [
        shifted(layout, rng, 0.2) for _ in range(options.starts - 1)
    ]
    results: Counter[str] = Counter()
    choose = chooser(layout)
    with open_bot(options.map, True) as (stdin, stdout):
        # The first teleport after joining can land before the client is in sync,
        # so one uncounted reset comes first.
        request(stdin, stdout, {"op": "reset", "start": layout.pose, "yaw": 0})
        for i, pose in enumerate(starts, 1):
            ending, routine = run_live(stdin, stdout, layout, pose, choose)
            results[ending] += 1
            print(
                json.dumps(
                    {"attempt": i, "start": pose, "outcome": ending, "routine": routine}
                ),
                flush=True,
            )
    print(json.dumps({"layout": layout.name, "live": True, **results}))


if __name__ == "__main__":
    main()
