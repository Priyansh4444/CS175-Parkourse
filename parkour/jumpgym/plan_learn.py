"""Learn which jump plan to use, with one Q-table row per takeoff situation.

A row describes the moment a jump starts:
(on_ground, gap / 0.5, rise, landing length, takeoff length,
 to_edge / 0.5, speed box, sideways?)
Each row holds one score per plan in plans.PLANS. One plan plays one whole
jump, so the +100 or -100 lands directly on the choice that caused it.

Every result also updates a shorter "shape row" (the first five numbers:
just the jump, not how the bot arrived). A plan a full row has never tried
borrows the shape row's score, so a new arrival starts from what the same
jump taught before instead of from nothing.

Training only plays practice courses. Map 1 picks the saved copy.

    uv run --locked python -m parkour.jumpgym.plan_learn --seed 17 --out plans.json
"""

import argparse
import json
from math import floor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import cast

from ..rewards import Frame
from .env import Seen, map_env, practice_env
from .evaluate import VALIDATION
from .plans import PLANS, PlanEnv

ALPHA = 0.1  # how far a score moves toward each new result
GAMMA = 0.9  # how much the next jump's best score counts now
EPSILON = 0.1  # chance of a random plan once every plan in a row was tried
CHECK_EVERY = 2000  # practice runs between validation checks
REPLAY_SHARE = 0.5  # share of practice runs that resume from a remembered landing
ARRIVALS = 20000  # how many practice landings to remember

Row = tuple[int, ...]
Arrival = tuple[int, int, Frame]
"""Practice course, the jump about to start, and the frame the bot landed in."""
Table = dict[Row, list[float | None]]
"""None marks a plan this row has never tried."""


def row(seen: Seen) -> Row:
    depth = 2 * (seen.ahead - seen.to_edge - seen.gap)  # landing block length
    length = seen.to_edge + seen.behind  # takeoff block length along the line
    return (
        int(seen.on_ground),
        floor(seen.gap * 2),
        round(seen.rise),
        min(max(round(depth), 1), 3),
        min(max(round(length), 1), 3),
        min(max(floor(seen.to_edge * 2), -1), 6),
        min(max(floor(seen.speed / 0.1), 0), 4),
        int(seen.side_speed > 0.1),
    )


def shape(r: Row) -> Row:
    """The jump part of a row, without how the bot arrived."""
    return r[:5]


def scores_of(table: Table, r: Row) -> list[float | None]:
    """A row's scores, borrowing the shape row's for plans it never tried."""
    empty: list[float | None] = [None] * len(PLANS)
    own, borrowed = table.get(r, empty), table.get(shape(r), empty)
    return [b if o is None else o for o, b in zip(own, borrowed, strict=True)]


def choose(table: Table, r: Row, rng: Random, explore: bool) -> int:
    """Training: try every untried plan first, then epsilon-greedy.
    Testing: the best plan this row has tried (any plan if none)."""
    scores = scores_of(table, r)
    untried = [p for p, s in enumerate(scores) if s is None]
    if explore and untried:
        return rng.choice(untried)
    tried = [(s, p) for p, s in enumerate(scores) if s is not None]
    if not tried or (explore and rng.random() < EPSILON):
        return rng.randrange(len(PLANS))
    best = max(s for s, _ in tried)
    return rng.choice([p for s, p in tried if s == best])


def learn(table: Table, r: Row, plan: int, reward: float, next_row: Row | None) -> None:
    future = 0.0
    if next_row is not None:
        future = GAMMA * max(
            (s for s in scores_of(table, next_row) if s is not None), default=0.0
        )
    target = reward + future
    for key in dict.fromkeys((r, shape(r))):  # once, if they are the same
        scores = table.setdefault(key, [None] * len(PLANS))
        old = scores[plan]
        scores[plan] = target if old is None else old + ALPHA * (target - old)


def practice_run(
    env: PlanEnv, table: Table, rng: Random, arrivals: list[Arrival]
) -> int:
    """Play one practice course until a miss; never its last jump.

    Half the runs start standing on a random jump. The other half resume
    from a remembered practice landing (position and speed), so moving
    arrivals, where chains break, get as much practice as standing starts.
    """
    courses = env.parkour.courses
    if arrivals and rng.random() < REPLAY_SHARE:
        course, jump, frame = rng.choice(arrivals)
        options: dict[str, object] = {"course": course, "jump": jump, "arrival": frame}
    else:
        course = rng.randrange(len(courses))
        jump = rng.randint(1, max(len(courses[course]) - 2, 1))
        options = {"course": course, "jump": jump}
    last = len(courses[course]) - 1
    obs, _ = env.reset(options=options)
    landed = 0
    while True:
        r = row(Seen(*obs))
        plan = choose(table, r, rng, explore=True)
        obs, reward, terminated, truncated, info = env.step(plan)
        learn(table, r, plan, reward, None if info["fell"] else row(Seen(*obs)))
        landed += info["landed"]
        if info["landed"] and info["jump"] < last - 1:
            remember(arrivals, (course, info["jump"] + 1, env.parkour.frame), rng)
        if terminated or truncated or (info["landed"] and info["jump"] == last - 1):
            return landed


def remember(arrivals: list[Arrival], arrival: Arrival, rng: Random) -> None:
    """Keep up to ARRIVALS landings, replacing random old ones when full."""
    if len(arrivals) < ARRIVALS:
        arrivals.append(arrival)
    else:
        arrivals[rng.randrange(ARRIVALS)] = arrival


def play(
    env: PlanEnv, table: Table, jump: int = 1, solo: bool = False
) -> dict[str, int]:
    """Greedy play from standing on `jump` until a miss (or one landing when solo)."""
    rng, landed, unseen, jumps = Random(0), 0, 0, 0
    obs, _ = env.reset(seed=0, options={"jump": jump})
    while True:
        r = row(Seen(*obs))
        unseen += shape(r) not in table
        jumps += 1
        obs, _, terminated, truncated, info = env.step(
            choose(table, r, rng, explore=False)
        )
        landed += info["landed"]
        if terminated or truncated or (solo and info["landed"]) or not info["landed"]:
            return {"landed": landed, "jumps": jumps, "unseen": unseen}


def score_map(map_number: str, table: Table) -> dict[str, object]:
    env = PlanEnv(map_env(map_number))
    try:
        n = len(env.parkour.courses[0]) - 1
        streaks = [play(env, table, jump) for jump in range(1, n + 1)]
        solos = [play(env, table, jump, solo=True) for jump in range(1, n + 1)]
    finally:
        env.close()
    return {
        "map": map_number,
        "jumps": n,
        "route": streaks[0]["landed"],
        "solo": sum(s["landed"] for s in solos),
        "streaks": sum(s["landed"] for s in streaks),
        "streak_max": n * (n + 1) // 2,
        "solo_landed": [s["landed"] for s in solos],
        "unseen_share": sum(p["unseen"] for p in streaks + solos)
        / sum(p["jumps"] for p in streaks + solos),
    }


def save(path: Path, table: Table, notes: dict[str, object]) -> None:
    rows = {",".join(map(str, r)): s for r, s in table.items()}
    path.write_text(
        json.dumps({"notes": notes, "plans": [vars(p) for p in PLANS], "rows": rows})
    )


def load(path: Path) -> Table:
    saved = json.loads(path.read_text())
    if saved["plans"] != [vars(p) for p in PLANS]:
        raise ValueError(f"{path} was saved with different plans")
    return {tuple(int(n) for n in k.split(",")): v for k, v in saved["rows"].items()}


def train(runs: int, seed: int, out: Path, courses: int = 2000) -> dict[str, object]:
    rng, table, best = Random(seed), Table(), -1
    notes: dict[str, object] = {"seed": seed, "runs": runs, "courses": courses}
    history: list[dict[str, int]] = []
    with TemporaryDirectory() as folder:
        env = PlanEnv(practice_env(courses, seed, Path(folder)))
        try:
            landed, arrivals = 0, list[Arrival]()
            for n in range(1, runs + 1):
                landed += practice_run(env, table, rng, arrivals)
                if n % CHECK_EVERY == 0 or n == runs:
                    v = score_map(VALIDATION[0], table)
                    score = cast(int, v["streaks"])
                    history.append(
                        {
                            "runs": n,
                            "practice_landed": landed,
                            "validation": score,
                            "rows": len(table),
                        }
                    )
                    print(json.dumps(history[-1]), flush=True)
                    landed = 0
                    if score > best:  # save now, in case training is stopped
                        best, notes["best_validation"], notes["best_at"] = (
                            score,
                            score,
                            n,
                        )
                        save(out, table, notes)
        finally:
            env.close()
    notes["history"] = history
    save(out, load(out), notes)
    return notes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path, default=Path("plans.json"))
    parser.add_argument(
        "--test", type=Path, help="score a saved table on Maps 1-3 and exit"
    )
    options = parser.parse_args()
    if options.test:
        table = load(options.test)
        for m in "123":
            s = score_map(m, table)
            print(json.dumps({k: v for k, v in s.items() if k != "solo_landed"}))
        return
    notes = train(options.runs, options.seed, options.out)
    print(
        f"Saved the best table (validation {notes['best_validation']}) to {options.out}"
    )


if __name__ == "__main__":
    main()
