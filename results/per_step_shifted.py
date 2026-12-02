"""Run the per-step baseline on the grounded evaluator's shifted starts (simulator).

Same starts as `python -m parkour.grounded evaluate`: the nominal start, then
99 starts shifted up to 0.2 blocks, drawn from Random(90731) map by map.
"""

import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from parkour.courses import COURSES
from parkour.grounded import shifted
from parkour.layouts import course_layout
from parkour.train import load, open_bot, train_episode


def main() -> None:
    _, table = load(Path("checkpoints/shared.json"))
    rng = Random(90731)
    for number in ("1", "2", "3"):
        layout = course_layout(number)
        starts = [shifted(layout, rng, 0.2) for _ in range(100)]
        starts[0] = layout.pose
        results: Counter[str] = Counter()
        with open_bot(number, False) as (stdin, stdout):
            for i, pose in enumerate(starts):
                course = replace(COURSES[number], start=pose)
                outcome, _ = train_episode(
                    stdin, stdout, course, table, 0, Random(i), learn=False
                )
                results[outcome.value] += 1
        print(json.dumps({"layout": layout.name, **results}), flush=True)


if __name__ == "__main__":
    main()
