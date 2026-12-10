"""Score a Q-table on the real maps, with exploring and learning switched off.

Map 1 is the validation map: training watches it to pick the best table.
Maps 2 and 3 are the test maps: nothing looks at them until the end.

Two scores per map:
- route: start at the beginning and count jumps landed in a row until the
  first miss. No resets. Repeated ROUTE_RUNS times. The simulator has no
  randomness, so runs differ only where two buttons tie; a trained table
  often plays all 12 the same way.
- solo: each jump on its own, from standing still in the middle of its
  takeoff block.
"""

import argparse
import json
from pathlib import Path
from random import Random

from ..courses import COURSES
from .env import ParkourEnv, Seen, map_env
from .qtable import QTable, row

ROUTE_RUNS = 12
VALIDATION, TEST = ("1",), ("2", "3")


def play(
    env: ParkourEnv, table: QTable, seed: int, jump: int = 1, solo: bool = False
) -> dict[str, int]:
    """Play greedily from `jump` until a miss (or one landing when solo)."""
    rng = Random(seed)
    obs, _ = env.reset(seed=seed, options={"jump": jump})
    landed = steps = unseen = 0
    while True:
        r = row(Seen(*obs))
        unseen += r not in table.scores
        obs, _, terminated, truncated, info = env.step(table.best_button(r, rng))
        steps += 1
        landed += info["landed"]
        if terminated or truncated or (solo and info["landed"]):
            return {"landed": landed, "steps": steps, "unseen": unseen}


def score_map(map_number: str, table: QTable, live: bool = False) -> dict[str, object]:
    env = map_env(map_number, live)
    try:
        jumps = len(env.courses[0]) - 1
        routes = [play(env, table, seed) for seed in range(ROUTE_RUNS)]
        solos = [play(env, table, 0, jump, solo=True) for jump in range(1, jumps + 1)]
    finally:
        env.close()
    return {
        "map": map_number,
        "jumps": jumps,
        "route": sum(r["landed"] for r in routes),
        "route_max": ROUTE_RUNS * jumps,
        "route_runs": [r["landed"] for r in routes],
        "solo": sum(s["landed"] for s in solos),
        "solo_landed": [s["landed"] for s in solos],
        # Routes can end early, so count the solo steps too.
        "unseen_share": sum(p["unseen"] for p in routes + solos)
        / sum(p["steps"] for p in routes + solos),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument(
        "--maps", nargs="+", choices=tuple(COURSES), default=[*VALIDATION, *TEST]
    )
    parser.add_argument(
        "--live", action="store_true", help="use the running Minecraft server (one map)"
    )
    parser.add_argument("--out", type=Path, help="also save the scores as JSON")
    options = parser.parse_args()
    if options.live and len(options.maps) != 1:
        parser.error("--live needs exactly one map in --maps")
    table = QTable.load(options.table)
    scores = [score_map(m, table, options.live) for m in options.maps]
    for s in scores:
        role = "validation" if s["map"] in VALIDATION else "test"
        print(
            f"Map {s['map']} ({role}): route {s['route']}/{s['route_max']}, "
            f"solo {s['solo']}/{s['jumps']}, unseen rows {s['unseen_share']:.0%}"
        )
    if options.out:
        options.out.write_text(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main()
