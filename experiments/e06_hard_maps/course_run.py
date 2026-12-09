"""Play a whole map with a saved plan table, the way a viewer would watch it.

Start standing on jump 1 and play greedily. After a miss, start again
standing on the next jump, so every jump of the map is tried once. Prints
one line per jump. Use --live on a running Minecraft server (load the map's
world first, see the main README); without it, the offline simulator.

uv run python -m experiments.e06_hard_maps.course_run --map 1 \
    --table runs/par-count/plans.json --variant count [--live]
"""

import argparse
import json
import time
from pathlib import Path
from random import Random

from parkour.jumpgym.env import Seen, map_env
from parkour.jumpgym.hill import Learner, Variant
from parkour.jumpgym.plan_learn import load
from parkour.jumpgym.plans import PLANS, PlanEnv


def run(
    map_number: str, table: Path, variant: str, live: bool, delay: float = 0.0
) -> dict[str, object]:
    learner = Learner(Variant.parse(variant), Random(0))
    learner.table = load(table)
    env = PlanEnv(map_env(map_number, live))
    rng, events = Random(0), list[dict[str, object]]()
    try:
        last = len(env.parkour.courses[0]) - 1
        jump = 1
        obs, _ = env.reset(options={"jump": jump})
        print(json.dumps({"ready": True, "starting_in": delay}), flush=True)
        time.sleep(delay)  # time to point a camera at the bot
        while jump <= last:
            plan = learner.choose(
                learner.variant.row(Seen(*map(float, obs))), False, rng
            )
            obs, _, terminated, _, info = env.step(plan)
            p = PLANS[plan]
            events.append(
                {"jump": jump, "landed": bool(info["landed"]), "plan": vars(p)}
            )
            print(json.dumps(events[-1]), flush=True)
            jump += 1
            if jump > last:
                break
            if not info["landed"] or terminated:
                obs, _ = env.reset(options={"jump": jump})
    finally:
        env.close()
    landed = [bool(e["landed"]) for e in events]
    streak = best = 0
    for hit in landed:
        streak = streak + 1 if hit else 0
        best = max(best, streak)
    first = next((i for i, hit in enumerate(landed) if not hit), len(landed))
    return {
        "map": map_number,
        "live": live,
        "landed": sum(landed),
        "jumps": len(landed),
        "from_start": first,
        "longest_run": best,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default="1")
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--variant", default="base")
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--delay", type=float, default=0.0, help="seconds before jump 1"
    )
    o = parser.parse_args()
    print(json.dumps(run(o.map, o.table, o.variant, o.live, o.delay)))


if __name__ == "__main__":
    main()
