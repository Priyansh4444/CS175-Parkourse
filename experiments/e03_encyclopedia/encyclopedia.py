"""Read the plan Q-table like a jump encyclopedia.

For every straight jump from a 1x1 block to a 1x1 block (gap 1-6, rise +1
to -6), standing in the middle of the takeoff block:

- truth: how many of the 150 plans really land it in the simulator.
  Fewer working plans = a harder jump.
- wiki: the gap as a share of the widest gap a perfect player clears
  (the wiki's longest jump for that rise, plus 0.6 for the body width).
- table: for each saved table, how many plans it scores above 0
  (it believes they land), its favourite plan, and whether that plan
  really lands.

uv run --locked python -m experiments.e03_encyclopedia.encyclopedia TABLE.json ...
(with no tables, it redraws the figure from encyclopedia.json)
"""

import json
import sys
import tempfile
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Any

from experiments.e01_button_table.draw import INK, MUTED, svg, text
from parkour.courses import DATA, load_platforms
from parkour.jumpgym.env import ParkourEnv, Seen
from parkour.jumpgym.jumps import (
    LONGEST_JUMP,
    JumpShape,
    place,
    shape_of,
    write_platforms,
)
from parkour.jumpgym.plan_learn import load, row, scores_of
from parkour.jumpgym.plans import PLANS, PlanEnv
from parkour.rewards import Platform

HERE = OUT = Path(__file__).parent
ENTRIES = HERE / "encyclopedia.json"
GAPS = range(1, 7)
RISES = range(1, -7, -1)
BODY_WIDTH = 0.6


def straight_jumps() -> list[tuple[int, int, list[Platform]]]:
    """One tiny course per (gap, rise), each far from the others."""
    jumps: list[tuple[int, int, list[Platform]]] = []
    for n, (rise, gap) in enumerate((r, g) for r in RISES for g in GAPS):
        start = Platform(1000 * n, 1000 * n + 1, 0, 1, 100)
        jumps.append((gap, rise, [start, place(start, JumpShape(gap, 0, rise), 0)]))
    return jumps


def survey(tables: dict[str, Path]) -> list[dict[str, Any]]:
    jumps = straight_jumps()
    loaded = {name: load(path) for name, path in tables.items()}
    entries: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "straight.csv"
        write_platforms(path, [b for _, _, course in jumps for b in course])
        env = PlanEnv(ParkourEnv([c for _, _, c in jumps], str(path.resolve())))
        try:
            for n, (gap, rise, _) in enumerate(jumps):
                obs, _ = env.reset(options={"course": n, "jump": 1})
                standing = row(Seen(*map(float, obs)))  # what the table sees
                lands: list[bool] = []
                for plan in range(len(PLANS)):
                    env.reset(options={"course": n, "jump": 1})
                    lands.append(bool(env.step(plan)[4]["landed"]))
                widest = LONGEST_JUMP.get(rise)
                entry: dict[str, Any] = {
                    "gap": gap,
                    "rise": rise,
                    "row": standing,
                    "working_plans": sum(lands),
                    "wiki_share": None
                    if widest is None
                    else gap / (widest + BODY_WIDTH),
                    "tables": {},
                }
                for name, table in loaded.items():
                    scores = scores_of(table, standing)
                    tried = [(s, p) for p, s in enumerate(scores) if s is not None]
                    best_score, best = max(tried) if tried else (None, None)
                    entry["tables"][name] = {
                        "believed_working": sum(s > 0 for s, _ in tried),
                        "tried": len(tried),
                        "best_score": best_score,
                        "best_plan": None if best is None else vars(PLANS[best]),
                        "best_lands": None if best is None else lands[best],
                    }
                entries.append(entry)
        finally:
            env.close()
    return entries


RAMP = (
    (91, "#0b3d91"),
    (61, "#2f6fdb"),
    (36, "#6f9ce8"),
    (16, "#a9c4f2"),
    (1, "#d9e5fa"),
)
"""Blue by how many plans land: darker = more ways to land = easier."""


def map_counts() -> Counter[tuple[int, int]]:
    """How many straight map jumps (all maps) have each (gap, rise)."""
    counts: Counter[tuple[int, int]] = Counter()
    for m in "123":
        blocks = load_platforms(DATA / f"map{m}-platforms.csv")
        for a, b in pairwise(blocks):
            shape = shape_of(a, b)
            counts[shape.gap, shape.rise] += shape.side == 0
    return counts


def draw(entries: list[dict[str, Any]]) -> str:
    on_maps = map_counts()
    cw, ch, left, top = 120, 64, 90, 140
    notes = (
        "Straight jumps, standing on a 1x1 block. Big number: plans (of 150) that"
        " really land; fewer = harder.",
        "Small: the table's score for its favourite plan (higher = surer), and how"
        " many of 3 seeds' favourites land.",
        "Red dashed: wider than the wiki's longest jump. Orange tag: how many map"
        " jumps (Maps 1-3) have this shape.",
    )
    b = [text(20, 30, "The jump encyclopedia, as the Q-table sees it", 18, bold=True)]
    b += [text(20, 52 + 18 * k, line, 12, MUTED) for k, line in enumerate(notes)]
    b.append(text(left + 3 * cw, top - 36, "gap (blocks of air)", 12, MUTED, "middle"))
    b.append(text(16, top + 4 * ch, "rise", 12, MUTED))
    for g in GAPS:
        b.append(text(left + (g - 0.5) * cw, top - 12, str(g), 13, INK, "middle", True))
    for e in entries:
        x, y = left + (e["gap"] - 1) * cw, top + (1 - e["rise"]) * ch
        n = e["working_plans"]
        fill = next((c for least, c in RAMP if n >= least), "#eef1f4")
        dark = n >= 61
        b.append(
            f'<rect x="{x + 2}" y="{y + 2}" width="{cw - 4}" height="{ch - 4}" rx="6" fill="{fill}"/>'
        )
        widest = LONGEST_JUMP.get(e["rise"])
        if widest is not None and e["gap"] > widest + BODY_WIDTH:
            b.append(
                f'<rect x="{x + 4}" y="{y + 4}" width="{cw - 8}" height="{ch - 8}" rx="5" fill="none" stroke="#c9302c" stroke-width="2" stroke-dasharray="5 3"/>'
            )
        ink = "#ffffff" if dark else INK
        b.append(
            text(
                x + 14,
                y + 30,
                "no plan" if n == 0 else str(n),
                18 if n else 13,
                ink,
                bold=True,
            )
        )
        if n:
            tables = list(e["tables"].values())
            value = sum(t["best_score"] for t in tables) / len(tables)
            lands = sum(bool(t["best_lands"]) for t in tables)
            b.append(
                text(
                    x + 14,
                    y + 48,
                    f"score {value:.0f} \u00b7 {lands}/{len(tables)}",
                    11,
                    ink,
                )
            )
        if on_maps[e["gap"], e["rise"]]:
            b.append(
                f'<rect x="{x + cw - 38}" y="{y + 8}" width="30" height="18" rx="9" fill="#d9661f"/>'
            )
            b.append(
                text(
                    x + cw - 23,
                    y + 21,
                    str(on_maps[e["gap"], e["rise"]]),
                    11,
                    "#ffffff",
                    "middle",
                    True,
                )
            )
    for r in RISES:
        b.append(
            text(left - 12, top + (1.5 - r) * ch + 4, f"{r:+d}", 13, INK, "end", True)
        )
    return svg(left + 6 * cw + 20, top + 8 * ch + 20, b)


def main() -> None:
    tables = {Path(p).stem: Path(p) for p in sys.argv[1:]}
    entries = survey(tables) if tables else json.loads(ENTRIES.read_text())
    ENTRIES.write_text(json.dumps(entries, indent=1))
    (OUT / "encyclopedia.svg").write_text(draw(entries))
    for e in sorted(entries, key=lambda e: e["working_plans"]):
        picks = [t["best_lands"] for t in e["tables"].values()]
        print(
            f"gap {e['gap']} rise {e['rise']:+d}: {e['working_plans']:3d} plans land; "
            f"table picks land: {sum(bool(p) for p in picks)}/{len(picks)}"
        )


if __name__ == "__main__":
    main()
