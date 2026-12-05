"""Train tabular Q-learning policies for Minecraft parkour.

By default, one table covers the three course maps' first jumps. Pass --jump
to train separate tables for a map's jumps. Training starts without
demonstrations. Pass --live to use a running Minecraft server instead of the
offline simulator.
"""

import argparse
import json
import subprocess
from collections.abc import Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from typing import IO

from scripts.smoke import array_items, decode_frame, reply_value

from . import q_learning
from .courses import COURSES, Course, aim, course_for_jump, jump_count
from .q_learning import (
    ACTIONS,
    Action,
    QTable,
    State,
    Transition,
    choose_action,
    encode,
    replay,
    update,
)
from .rewards import MAX_STEPS, Frame, Outcome, outcome

ROOT = Path(__file__).resolve().parent.parent

ALPHA = 0.5
GAMMA = 0.95
EPSILON_START = 0.65
EPSILON_END = 0.10
MAX_HOLD = 4
"""An exploratory action repeats for 1 to MAX_HOLD steps, so runs build speed."""
REPLAYS = 2
"""Backward replays of each landing episode."""
CHECKS = 3
"""Greedy attempts that must all land before the table is saved."""


def reset_course(stdin: IO[str], stdout: IO[str], course: Course) -> Frame:
    """Reset onto the course start, with its starting speed when it has one."""
    message: dict[str, object] = {
        "op": "reset",
        "start": course.start,
        "yaw": course.yaw,
    }
    if course.velocity is not None:
        message["velocity"] = course.velocity
    return decode_frame(request(stdin, stdout, message))


class Options(argparse.Namespace):
    map: str
    episodes: int
    seed: int
    live: bool
    out: Path | None
    jump: str | None


def request(stdin: IO[str], stdout: IO[str], message: dict[str, object]) -> object:
    """Send one JSON request to the bot and read its matching JSON reply.

    The bot reserves stdout for replies. Diagnostic messages go to stderr.
    """
    stdin.write(json.dumps(message) + "\n")
    stdin.flush()
    line = stdout.readline()
    if not line:
        raise RuntimeError(
            "The Minecraft bot disconnected. Check the server and bot logs."
        )
    return reply_value(line)


TAKEOFF_TOLERANCE = 0.1
"""Blocks between the feet and the takeoff top that still count as standing on it."""


def heading(frame: Frame, course: Course, yaw: float) -> float:
    """Re-aim at the target while still standing on the takeoff platform.

    Speed carried from a landing or a run-up can slide the bot sideways, and the
    buttons cannot strafe, so a heading fixed at the first frame ends up
    pointing past the target. Once airborne the last heading is kept.
    """
    on_takeoff = (
        frame["on_ground"]
        and abs(frame["position"][1] - course.start[1]) < TAKEOFF_TOLERANCE
    )
    return aim(frame["position"], course.target) if on_takeoff else yaw


def _step_tick(
    stdin: IO[str],
    stdout: IO[str],
    action: Action,
    yaw: float | None = None,
) -> Frame:
    command: dict[str, object] = {"op": "step", "action": action, "ticks": 1}
    if yaw is not None:
        command["yaw"] = yaw
    ticks = array_items(request(stdin, stdout, command))
    if len(ticks) != 1:
        raise RuntimeError(f"Expected one physics frame, got {len(ticks)}")
    return decode_frame(ticks[0])


def run_jump(
    stdin: IO[str],
    stdout: IO[str],
    course: Course,
    table: QTable,
    frame: Frame,
    rng: Random,
) -> tuple[Outcome, Frame, int]:
    """Choose an action every two ticks and stop on the actual landing tick."""
    yaw = course.yaw
    for steps in range(1, MAX_STEPS + 1):
        action = choose_action(table, encode(frame, course.target), epsilon=0, rng=rng)
        yaw = heading(frame, course, yaw)
        frame = _step_tick(stdin, stdout, action, yaw)
        # A held jump can take off again on tick two. Hand control to the next
        # table as soon as the bot lands, while it is still in the observed state.
        if outcome(frame, course.target, steps - 1) is Outcome.RUNNING:
            frame = _step_tick(stdin, stdout, action)
        result = outcome(frame, course.target, steps)
        if result is not Outcome.RUNNING:
            return result, frame, steps
    raise RuntimeError("The reward rules did not terminate the jump")


def train_episode(
    stdin: IO[str],
    stdout: IO[str],
    course: Course,
    table: QTable,
    epsilon: float,
    rng: Random,
    *,
    learn: bool = True,
) -> tuple[Outcome, list[Transition]]:
    """Run one episode and return its outcome and transitions.

    Each normal step holds its buttons for two physics ticks and returns both
    sampled frames. If the first frame ends the attempt, the second is ignored.
    With learn=False the table is only read, which is how checks evaluate it.
    """
    previous = reset_course(stdin, stdout, course)
    trace: list[Transition] = []
    held, remaining = Action.IDLE, 0
    yaw = course.yaw
    for steps in range(1, MAX_STEPS + 1):
        if remaining:
            action, remaining = held, remaining - 1
        elif rng.random() < epsilon:
            held = action = rng.choice(ACTIONS)
            remaining = rng.randint(1, MAX_HOLD) - 1
        else:
            state = encode(previous, course.target)
            action = choose_action(table, state, epsilon=0, rng=rng)
        yaw = heading(previous, course, yaw)
        ticks = array_items(
            request(stdin, stdout, {"op": "step", "action": action, "yaw": yaw})
        )
        if len(ticks) != 2:
            raise RuntimeError(f"Expected two physics frames, got {len(ticks)}")

        first, second = map(decode_frame, ticks)
        # Timeout counts actions, so give the second tick a chance to record a landing.
        current = (
            second
            if outcome(first, course.target, steps - 1) is Outcome.RUNNING
            else first
        )
        trace.append((previous, action, current, steps))
        if learn:
            result = update(
                table,
                previous,
                action,
                current,
                course.target,
                steps,
                alpha=ALPHA,
                gamma=GAMMA,
            )
        else:
            result = outcome(current, course.target, steps)
        if result is not Outcome.RUNNING:
            return result, trace
        previous = current

    raise RuntimeError("The reward rules did not terminate the episode")


@contextmanager
def open_bot(map_number: str, live: bool) -> Generator[tuple[IO[str], IO[str]]]:
    """Start the live or offline bot and yield its request and reply pipes."""
    command = (
        ["node", "src/minecraft.ts"] if live else ["node", "src/offline.ts", map_number]
    )
    with subprocess.Popen(
        command, cwd=ROOT, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as bot:
        stdin, stdout = bot.stdin, bot.stdout
        if stdin is None or stdout is None:
            raise RuntimeError("Could not open the bot pipes")
        try:
            yield stdin, stdout
        finally:
            with suppress(BrokenPipeError):
                stdin.close()
            try:
                bot.wait(timeout=5)
            except subprocess.TimeoutExpired:
                bot.kill()
                bot.wait()
    if bot.returncode != 0:
        raise RuntimeError(f"The bot exited with status {bot.returncode}")


def greedy_landings(
    stdin: IO[str],
    stdout: IO[str],
    course: Course,
    table: QTable,
    attempts: int,
) -> int:
    """Count landings with exploration and learning off.

    The seed only breaks ties between equally valued actions.
    """
    return sum(
        train_episode(
            stdin,
            stdout,
            course,
            table,
            0,
            Random(500 + i),
            learn=False,
        )[0]
        is Outcome.LANDED
        for i in range(attempts)
    )


def jump_path(map_number: str, jump: int, tables: str = "standalone") -> Path:
    suffix = "" if tables == "standalone" else f"-{tables}"
    return ROOT / "checkpoints" / f"map-{map_number}-jump-{jump}{suffix}.json"


def clear_mixed_tables(map_number: str) -> None:
    """Discard tables trained against an earlier set of predecessor policies."""
    for jump in range(1, jump_count(map_number) + 1):
        jump_path(map_number, jump, "mixed").unlink(missing_ok=True)


def save(
    table: QTable,
    path: Path,
    map_number: str,
    episodes: int,
    seed: int,
    jump: int = 1,
) -> None:
    """Save a jump table and the total training episodes across its maps."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 3 if map_number == "all" else 2,
        "map": map_number,
        "jump": jump,
        "seed": seed,
        "episodes": episodes,
        "position_bins_per_block": q_learning.POSITION_BINS_PER_BLOCK,
        "velocity_bins_per_block_per_tick": q_learning.VELOCITY_BINS_PER_BLOCK_PER_TICK,
        "entries": [
            [state._asdict(), str(action), value]
            for (state, action), value in table.items()
        ],
    }
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf8", dir=path.parent, delete=False
        ) as output:
            temporary = Path(output.name)
            json.dump(payload, output)
            output.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load(path: Path, jump: int = 1) -> tuple[str, QTable]:
    """Read a saved table for one jump and return its map number and entries."""
    saved = json.loads(path.read_text(encoding="utf8"))
    bins = (
        saved.get("position_bins_per_block"),
        saved.get("velocity_bins_per_block_per_tick"),
    )
    expected = (
        q_learning.POSITION_BINS_PER_BLOCK,
        q_learning.VELOCITY_BINS_PER_BLOCK_PER_TICK,
    )
    map_number = saved.get("map")
    version = saved.get("format_version")
    supported_scope = (version == 3 and map_number == "all") or (
        version == 2 and isinstance(map_number, str) and map_number in COURSES
    )
    if bins != expected or not supported_scope:
        raise ValueError(f"{path} was saved with a different state encoding")
    if saved.get("jump", 1) != jump:
        raise ValueError(f"{path} holds jump {saved.get('jump')}, not jump {jump}")
    table: QTable = {
        (State(**state), Action(action)): value
        for state, action, value in saved["entries"]
    }
    return map_number, table


def train_map(
    map_number: str,
    episodes: int,
    seed: int,
    live: bool,
    table: QTable,
    course: Course | None = None,
    moving_starts: tuple[Course, ...] = (),
) -> int | None:
    """Update the caller's table until this map passes its greedy check.

    The course defaults to the map's first jump.
    """
    course = course or COURSES[map_number]
    starts = (course, *moving_starts)
    landed_starts: set[Course] = set()
    rng = Random(seed)
    landings = 0
    with open_bot(map_number, live) as (stdin, stdout):
        for episode in range(1, episodes + 1):
            progress = (episode - 1) / max(1, episodes - 1)
            epsilon = EPSILON_START - (EPSILON_START - EPSILON_END) * progress
            start = starts[(episode - 1) % len(starts)]
            result, trace = train_episode(stdin, stdout, start, table, epsilon, rng)
            landings += result is Outcome.LANDED
            if episode % 250 == 0 or result is Outcome.LANDED:
                print(
                    json.dumps(
                        {
                            "map": map_number,
                            "episode": episode,
                            "outcome": result.value,
                            "landings": landings,
                            "epsilon": round(epsilon, 3),
                            "q_entries": len(table),
                        }
                    ),
                    flush=True,
                )
            if result is not Outcome.LANDED:
                continue

            for _ in range(REPLAYS):
                replay(table, trace, course.target, alpha=ALPHA, gamma=GAMMA)
            landed_starts.add(start)
            if len(landed_starts) < len(starts):
                continue
            if moving_starts:
                passed = all(
                    run_jump(
                        stdin,
                        stdout,
                        start,
                        table,
                        reset_course(stdin, stdout, start),
                        Random(500 + attempt),
                    )[0]
                    is Outcome.LANDED
                    for start in starts
                    for attempt in range(CHECKS)
                )
                print(
                    json.dumps({"map": map_number, "mixed_greedy_check": passed}),
                    flush=True,
                )
                if passed:
                    return episode
                continue

            checked = greedy_landings(stdin, stdout, course, table, CHECKS)
            print(
                json.dumps({"map": map_number, "greedy_check": f"{checked}/{CHECKS}"}),
                flush=True,
            )
            if checked == CHECKS:
                return episode
    return None


def train(map_number: str, episodes: int, seed: int, live: bool, out: Path) -> bool:
    maps = tuple(COURSES) if map_number == "all" else (map_number,)
    table: QTable = {}
    total = 0
    for number in maps:
        used = train_map(number, episodes, seed, live, table)
        if used is None:
            print(json.dumps({"map": number, "episodes": episodes, "saved": None}))
            return False
        total += used

    # Later maps can overwrite entries earlier maps rely on. Check the final table.
    if len(maps) > 1:
        for number in maps:
            with open_bot(number, live) as (stdin, stdout):
                checked = greedy_landings(stdin, stdout, COURSES[number], table, CHECKS)
            print(
                json.dumps({"map": number, "final_greedy_check": f"{checked}/{CHECKS}"})
            )
            if checked != CHECKS:
                return False

    save(table, out, map_number, total, seed)
    print(json.dumps({"maps": maps, "episodes": total, "saved": str(out)}))
    return True


def train_jumps(
    map_number: str, jumps: list[int], episodes: int, seed: int, live: bool
) -> dict[int, int | None]:
    """Train a fresh table for each jump, save the ones that pass, and summarize."""
    clear_mixed_tables(map_number)
    for jump in jumps:
        jump_path(map_number, jump).unlink(missing_ok=True)
    results: dict[int, int | None] = {}
    for jump in jumps:
        table: QTable = {}
        course = course_for_jump(map_number, jump)
        print(json.dumps({"map": map_number, "jump": jump, "training": True}))
        used = train_map(map_number, episodes, seed, live, table, course)
        results[jump] = used
        if used is not None:
            save(table, jump_path(map_number, jump), map_number, used, seed, jump)
        print(json.dumps({"map": map_number, "jump": jump, "episodes": used}))
    learned = sorted(j for j, used in results.items() if used is not None)
    print(
        json.dumps(
            {
                "map": map_number,
                "learned": f"{len(learned)}/{len(jumps)}",
                "failed": [j for j in jumps if results[j] is None],
                "episodes": {j: results[j] for j in learned},
            }
        )
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", choices=("all", *COURSES), default="all")
    parser.add_argument(
        "--episodes", type=int, default=10000, help="maximum training episodes per map"
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--live", action="store_true", help="train on the running Minecraft server"
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="checkpoint path (default checkpoints/shared.json for all maps)",
    )
    parser.add_argument(
        "--jump",
        help="train jump N (or 'all') of one map from its platform list",
    )
    options = parser.parse_args(namespace=Options())
    if options.episodes < 1:
        parser.error("--episodes must be positive")
    if options.live and options.map == "all":
        parser.error("--live requires --map 1, 2, or 3 for the running server")
    if options.jump is not None:
        if options.map == "all":
            parser.error("--jump requires --map 1, 2, or 3")
        if options.out is not None:
            parser.error("--jump uses the per-jump checkpoint paths in checkpoints/")
        total = jump_count(options.map)
        if options.jump == "all":
            jumps = list(range(1, total + 1))
        elif options.jump.isdigit() and 1 <= int(options.jump) <= total:
            jumps = [int(options.jump)]
        else:
            parser.error(f"--jump must be 'all' or 1 to {total} for map {options.map}")
        try:
            results = train_jumps(
                options.map, jumps, options.episodes, options.seed, options.live
            )
        except (OSError, RuntimeError, ValueError) as error:
            raise SystemExit(f"Training stopped: {error}") from error
        if None in results.values():
            raise SystemExit("Some jumps failed a greedy check. See the summary above.")
        return

    name = "shared" if options.map == "all" else f"map-{options.map}"
    out = options.out or ROOT / "checkpoints" / f"{name}.json"

    try:
        saved = train(options.map, options.episodes, options.seed, options.live, out)
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Training stopped: {error}") from error
    if not saved:
        raise SystemExit("The policy failed a greedy check. See the map results above.")


if __name__ == "__main__":
    main()
