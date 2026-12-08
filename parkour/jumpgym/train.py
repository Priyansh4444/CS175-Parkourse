"""Train one Q-table on generated practice courses, never on the maps.

Each run starts standing on a random jump of a random practice course and
carries on until a miss. The bot explores with epsilon-greedy: with chance
epsilon it starts pressing a random button (held for 1 to MAX_HOLD steps so
it can build speed), otherwise it presses the best known one.
After every jump, landed or not, it replays that jump's steps backwards so
the +100 or -100 reaches the run-up in one go.

Every CHECK_EVERY runs, the table plays the validation map (Map 1) and the
best-scoring copy is saved (see validate). The test maps are never opened here.
"""

import argparse
import json
import time
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from .env import BUTTONS, ParkourEnv, Seen, map_env, practice_env
from .evaluate import VALIDATION, play
from .qtable import QTable, Row, row

ALPHA = 0.2  # how far each score moves toward its new target
GAMMA = 0.95  # how much a reward one step later is worth now
EPSILON_START, EPSILON_END = 0.5, 0.05  # chance to start a random hold, start to end
MAX_HOLD = 4
REPLAYS = 2
CHECK_EVERY = 1000

Step = tuple[Row, int, float, Row | None]
"""Row, button, reward, and the next row.

The next row is None only after a fall, the one real dead end. A time-out
still looks at the next row, because the bot could have carried on.
"""


def practice_run(env: ParkourEnv, table: QTable, epsilon: float, rng: Random) -> int:
    """Play one practice course while learning. Returns the jumps landed.

    A course's last jump is never played. Landing on the block before it ends
    the run like a time-out, so the table still looks one jump ahead instead
    of learning that a landing is the end of the world. On the maps, routes
    keep going after a landing too.
    """
    # Start from standing on a random jump, so later jumps get practice too.
    course = rng.randrange(len(env.courses))
    last = len(env.courses[course]) - 1  # the last jump's number
    obs, _ = env.reset(
        options={"course": course, "jump": rng.randint(1, max(last - 1, 1))}
    )
    diary: list[Step] = []
    held, hold_left, landed = 0, 0, 0
    while True:
        r = row(Seen(*obs))
        if hold_left:
            button, hold_left = held, hold_left - 1
        elif rng.random() < epsilon:
            button = held = rng.randrange(len(BUTTONS))
            hold_left = rng.randint(1, MAX_HOLD) - 1
        else:
            button = table.best_button(r, rng)
        obs, reward, terminated, truncated, info = env.step(button)
        step = (r, button, reward, None if info["fell"] else row(Seen(*obs)))
        table.learn(*step, ALPHA, GAMMA)
        diary.append(step)
        landed += info["landed"]
        if info["landed"] or terminated or truncated:
            for _ in range(REPLAYS):  # this jump's steps, last to first
                for old in reversed(diary):
                    table.learn(*old, ALPHA, GAMMA)
            diary, hold_left = [], 0
        if terminated or truncated or (info["landed"] and info["jump"] == last - 1):
            return landed


def validate(table: QTable) -> int:
    """Validation score: jumps landed in a row from the start of Map 1, plus
    jumps landed when each Map 1 jump is tried on its own from standing."""
    score = 0
    for number in VALIDATION:
        env = map_env(number)
        try:
            score += play(env, table, seed=0)["landed"]
            # The route already tried jump 1 from standing, so solos start at 2.
            for jump in range(2, len(env.courses[0])):
                score += play(env, table, 0, jump, solo=True)["landed"]
        finally:
            env.close()
    return score


def train(runs: int, seed: int, out: Path, courses: int = 2000) -> dict[str, object]:
    rng, table = Random(seed), QTable()
    best, best_score = table.copy(), -1
    history: list[dict[str, int]] = []
    notes: dict[str, object] = {"seed": seed, "runs": runs, "courses": courses}
    started = time.time()
    with TemporaryDirectory() as folder:
        env = practice_env(courses, seed, Path(folder))
        try:
            landed = 0
            for n in range(1, runs + 1):
                epsilon = EPSILON_START + (EPSILON_END - EPSILON_START) * n / runs
                landed += practice_run(env, table, epsilon, rng)
                if n % CHECK_EVERY == 0 or n == runs:
                    score = validate(table)
                    history.append(
                        {
                            "runs": n,
                            "practice_landed": landed,
                            "validation": score,
                            "rows": len(table.scores),
                            "seconds": round(time.time() - started),
                        }
                    )
                    print(json.dumps(history[-1]), flush=True)
                    landed = 0
                    if score > best_score:  # save now, in case training is stopped
                        best, best_score = table.copy(), score
                        notes["best_validation"], notes["best_at"] = score, n
                        best.save(out, notes)
        finally:
            env.close()
    notes["history"] = history
    best.save(out, notes)
    return notes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=int, default=600000, help="practice courses to play"
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--courses", type=int, default=2000, help="size of the practice course pool"
    )
    parser.add_argument("--out", type=Path, default=Path("jumpgym-table.json"))
    options = parser.parse_args()
    notes = train(options.runs, options.seed, options.out, options.courses)
    print(
        f"Saved the best table (validation {notes['best_validation']}) to {options.out}"
    )


if __name__ == "__main__":
    main()
