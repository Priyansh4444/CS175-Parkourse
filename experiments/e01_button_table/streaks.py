"""Streak from every start: begin standing on each map jump and count jumps
landed in a row (no resets). Scores saved tables and a hand rule.

    uv run --locked python -m experiments.e01_button_table.streaks OUT.json TABLE.json...
"""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from random import Random

from parkour.jumpgym.env import BUTTONS, Seen, map_env
from parkour.jumpgym.qtable import QTable, row

Policy = Callable[[Seen], int]


def hand_rule(edge: float) -> Policy:
    """Sprint, and sprint-jump once closer than `edge` blocks to the edge."""

    def choose(seen: Seen) -> int:
        close = seen.on_ground and seen.to_edge < edge
        return BUTTONS.index("run_jump" if close else "run")

    return choose


def greedy(table: QTable) -> Policy:
    rng = Random(0)
    return lambda seen: table.best_button(row(seen), rng)


def streaks(choose: Policy, map_number: str) -> list[int]:
    env = map_env(map_number)
    try:
        found: list[int] = []
        for jump in range(1, len(env.courses[0])):
            obs, _ = env.reset(seed=0, options={"jump": jump})
            landed, done = 0, False
            while not done:
                obs, _, terminated, truncated, info = env.step(choose(Seen(*obs)))
                landed += info["landed"]
                done = terminated or truncated
            found.append(landed)
        return found
    finally:
        env.close()


def main() -> None:
    out, *tables = map(Path, sys.argv[1:])
    policies = {t.stem: greedy(QTable.load(t)) for t in tables}
    policies |= {f"hand rule {e}": hand_rule(e) for e in (0.2, 0.35, 0.5)}
    scores = {name: {m: streaks(p, m) for m in "123"} for name, p in policies.items()}
    out.write_text(json.dumps(scores))
    for name, maps in scores.items():
        print(name, {m: sum(v) for m, v in maps.items()})


if __name__ == "__main__":
    main()
