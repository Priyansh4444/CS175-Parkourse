"""The best any choice of plans can do on fresh practice courses, found by search.

The simulator is deterministic, so instead of learning we can try every plan:

- solo: for every jump from standing, how many of the 150 plans land it.
- chain: for every course, the longest run of landings from its first jump
  that any sequence of plans achieves. A depth-first search tries all 150
  plans at each arrival and remembers arrivals it has seen (rounded position
  and velocity). A course that takes longer than CAP seconds keeps its best
  run so far and is marked as a lower bound.
- score: what a saved plan table lands on the same courses, for comparison.

The courses are the 150 held-out practice courses (seed 999) that no learner
trains on. Split the work into parts to use several cores:

uv run python -m parkour.jumpgym.results.ceiling chain --part 0 --parts 6 --out chain-0.json
uv run python -m parkour.jumpgym.results.ceiling solo --out solo.json
uv run python -m parkour.jumpgym.results.ceiling score --table plans-seed17.json
"""

import argparse
import json
import tempfile
import time
from pathlib import Path
from random import Random
from typing import Any

from scripts.smoke import decode_frame

from ...courses import facing
from ...rewards import Frame
from ..env import Seen, practice_env
from ..jumps import shape_of
from ..plan_learn import Table, choose, load, row
from ..plans import PLANS, PlanEnv

COURSES, SEED = 150, 999
CAP = 180.0  # seconds of search per course in "chain"

Key = tuple[int, tuple[float, ...], tuple[float, ...]]


class OutOfTime(Exception):
    pass


def held_out(folder: str, courses: int = COURSES) -> PlanEnv:
    return PlanEnv(practice_env(courses, SEED, Path(folder)))


def solo(env: PlanEnv, part: int, parts: int) -> list[dict[str, Any]]:
    """For every jump from standing: how many plans land it."""
    out: list[dict[str, Any]] = []
    for c in range(part, len(env.parkour.courses), parts):
        course = env.parkour.courses[c]
        for j in range(1, len(course)):
            working = 0
            for p in range(len(PLANS)):
                env.reset(options={"course": c, "jump": j})
                working += bool(env.step(p)[4]["landed"])
            s = shape_of(course[j - 1], course[j])
            out.append(
                {"course": c, "jump": j, "gap": s.gap, "side": s.side, "rise": s.rise}
                | {"working": working}
            )
    return out


def restore(env: PlanEnv, course: int, jump: int, frame: Frame) -> None:
    """Put the bot back where `frame` says, moving as it was, before `jump`."""
    bot = env.parkour
    bot.course, bot.jump, bot.ticks = bot.courses[course], jump, 0
    message: dict[str, object] = {
        "op": "reset",
        "start": frame["position"],
        "yaw": facing(frame["position"], bot.course[jump]),
    }
    if any(abs(v) > 1e-9 for v in frame["velocity"]):
        message["velocity"] = frame["velocity"]
    bot.frame = decode_frame(bot.send(message))
    env.last = bot.observe()


def longest_chain(env: PlanEnv, course: int, cap: float = CAP) -> dict[str, Any]:
    """The most landings in a row from the course's first jump, over all plans."""
    jumps = len(env.parkour.courses[course]) - 1
    seen: dict[Key, int] = {}
    deadline, found = time.time() + cap, 0

    def key(jump: int, frame: Frame) -> Key:
        return (
            jump,
            tuple(round(v, 2) for v in frame["position"]),
            tuple(round(v, 3) for v in frame["velocity"]),
        )

    def best(jump: int, frame: Frame) -> int:
        nonlocal found
        if jump > jumps:
            return 0
        if time.time() > deadline:
            raise OutOfTime
        k = key(jump, frame)
        if k in seen:
            return seen[k]
        seen[k] = 0
        arrivals: dict[Key, Frame] = {}
        for p in range(len(PLANS)):
            restore(env, course, jump, frame)
            if env.step(p)[4]["landed"]:
                after = env.parkour.frame
                arrivals.setdefault(key(jump + 1, after), dict(after))  # type: ignore[arg-type]
        most = 0
        for after in arrivals.values():
            most = max(most, 1 + best(jump + 1, after))
            found = max(found, most + jump - 1)
            if most == jumps - jump + 1:
                break
        seen[k] = most
        return most

    env.reset(options={"course": course, "jump": 1})
    start: Frame = dict(env.parkour.frame)  # type: ignore[assignment]
    try:
        return {"ceiling": best(1, start), "jumps": jumps}
    except OutOfTime:
        return {"ceiling": found, "jumps": jumps, "lower_bound": True}


def chain(env: PlanEnv, part: int, parts: int, out: Path) -> dict[str, Any]:
    """longest_chain for every course in this part; resumes from `out`."""
    done: dict[str, Any] = json.loads(out.read_text()) if out.exists() else {}
    for c in range(part, len(env.parkour.courses), parts):
        if str(c) not in done:
            done[str(c)] = longest_chain(env, c)
            out.write_text(json.dumps(done))
    return done


def score(env: PlanEnv, table: Table) -> dict[str, int]:
    """A saved table's greedy landings: chain from each course's start, and solo.
    Ties are broken by a fresh Random(0) at every decision."""
    chain_landed, solo_landed, tries = 0, 0, 0
    for c, course in enumerate(env.parkour.courses):
        for start in range(1, len(course)):
            obs, _ = env.reset(options={"course": c, "jump": start})
            landed = 0
            while True:
                plan = choose(
                    table, row(Seen(*map(float, obs))), Random(0), explore=False
                )
                obs, _, terminated, truncated, info = env.step(plan)
                landed += bool(info["landed"])
                if terminated or truncated or not info["landed"] or start > 1:
                    break
            if start == 1:
                chain_landed += landed
            solo_landed += min(landed, 1)
            tries += 1
    return {"chain": chain_landed, "solo": solo_landed, "tries": tries}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=("solo", "chain", "score"))
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--table", type=Path, help="saved plan table, for score")
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        env = held_out(folder)
        try:
            if options.what == "solo":
                result: object = solo(env, options.part, options.parts)
            elif options.what == "chain":
                result = chain(env, options.part, options.parts, options.out)
            else:
                result = score(env, load(options.table))
        finally:
            env.close()
    text = json.dumps(result)
    if options.out:
        options.out.write_text(text)
    print(text if options.what == "score" else f"wrote {options.out}")


if __name__ == "__main__":
    main()
