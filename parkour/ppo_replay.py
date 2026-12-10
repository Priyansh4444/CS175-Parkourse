"""Validate recorded trajectories against the unmodified offline physics."""

import argparse
import csv
import json
import math
from pathlib import Path

from scripts.smoke import array_items, decode_frame

from .courses import DATA, center, load_platforms
from .full_course import fit_policy
from .rewards import is_landing
from .train import open_bot, request


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", choices=["1", "2", "3"], default="1")
    p.add_argument("--out", type=Path, default=Path("logs/ppo/v6-replay.csv"))
    a = p.parse_args()
    platforms = load_platforms(DATA / f"map{a.map}-platforms.csv")
    policy = fit_policy(DATA / f"map{a.map}-demonstration.csv", len(platforms) - 1)
    ticks = 1 if a.map == "3" else 2
    rows: list[dict[str, str | int | float | bool]] = []
    target = 1
    reason = "recording exhausted"
    with open_bot(a.map, False) as (stdin, stdout):
        frame = decode_frame(
            request(
                stdin, stdout, {"op": "reset", "start": center(platforms[0]), "yaw": 0}
            )
        )
        for (platform, step), decision in policy.items():
            if platform != target - 1:
                reason = "landing timing differs from demonstration"
                break
            pe = math.dist(frame["position"], decision.frame["position"])
            ve = math.dist(frame["velocity"], decision.frame["velocity"])
            rows.append(
                {
                    "jump": target,
                    "step": step,
                    "position_error": pe,
                    "velocity_error": ve,
                    "ground_match": frame["on_ground"] == decision.frame["on_ground"],
                    "action": str(decision.action),
                    "x": frame["position"][0],
                    "y": frame["position"][1],
                    "z": frame["position"][2],
                }
            )
            if pe >= 0.08 or ve >= 0.03 or not rows[-1]["ground_match"]:
                reason = "state mismatch before action"
                break
            frames = [
                decode_frame(x)
                for x in array_items(
                    request(
                        stdin,
                        stdout,
                        {
                            "op": "step",
                            "action": str(decision.action),
                            "yaw": decision.heading_degrees,
                            "ticks": ticks,
                        },
                    )
                )
            ]
            frame = frames[-1]
            if any(is_landing(f, platforms[target]) for f in frames):
                target += 1
                if target == len(platforms):
                    reason = "complete"
                    break
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(
        json.dumps(
            {
                "map": a.map,
                "completed_jumps": target - 1,
                "total_jumps": len(platforms) - 1,
                "reason": reason,
                "last_checked": rows[-1],
                "csv": str(a.out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
