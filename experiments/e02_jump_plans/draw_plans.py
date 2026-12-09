"""Draw the jump-plan figures as SVG from the JSON files next to this script.

uv run --locked python -m experiments.e02_jump_plans.draw_plans
"""

import json
from pathlib import Path

from experiments.e01_button_table.draw import BG, GRID, INK, MUTED, SEEDS, svg, text
from experiments.e01_button_table.draw import HERE as BUTTONS

HERE = OUT = Path(__file__).parent

PER_TICK, PLANS = "#9aa4ae", "#2f6fdb"
MAPS = {"1": "Map 1 (validation)", "2": "Map 2 (test)", "3": "Map 3 (test)"}


def bot(x: float, y: float, colour: str = INK) -> str:
    """A 0.6-wide, 1.8-tall player, 40 px per block, feet at y."""
    return f'<rect x="{x - 12:.1f}" y="{y - 72:.1f}" width="24" height="72" rx="5" fill="{colour}" opacity="0.85"/>'


def arrow(x1: float, x2: float, y: float, colour: str = MUTED) -> str:
    tip = 6 if x2 > x1 else -6
    return (
        f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2:.1f}" y2="{y:.1f}" stroke="{colour}" stroke-width="2"/>'
        f'<path d="M{x2:.1f},{y:.1f} l{-tip},-5 v10 z" fill="{colour}"/>'
    )


def plan_steps() -> str:
    """The five phases one plan plays, left to right, over one jump."""
    b = [text(20, 30, "One plan plays one whole jump", 18, bold=True)]
    b.append(
        text(
            20,
            52,
            "The Q-table picks a plan once per jump; the plan then presses buttons every tick.",
            13,
            MUTED,
        )
    )
    steps = [
        ("1. stop", "sneak until still", "any landing becomes", "a standing start"),
        (
            "2. back up",
            "to the run-up distance",
            "(may hang off the back",
            "edge, like players do)",
        ),
        ("3. stop again", "sneak until still", "", ""),
        ("4. sprint or walk", "jump this far", "from the edge", ""),
        (
            "5. in the air",
            "keep going, let go,",
            "or press back",
            "over the landing block",
        ),
    ]
    for k, (title, a, c, d) in enumerate(steps):
        x0 = 20 + k * 196
        b.append(
            f'<rect x="{x0}" y="74" width="184" height="210" rx="10" fill="{BG}" stroke="{GRID}" stroke-width="1.5"/>'
        )
        b.append(text(x0 + 12, 98, title, 14, bold=True))
        for n, line in enumerate((a, c, d)):
            b.append(text(x0 + 12, 118 + n * 17, line, 12, MUTED))
        ground = 262
        if k < 4:  # the takeoff block, 2 blocks long at 40 px per block
            b.append(
                f'<rect x="{x0 + 40}" y="{ground}" width="80" height="14" fill="{INK}" opacity="0.25"/>'
            )
        if k == 0:
            b += [bot(x0 + 104, ground), arrow(x0 + 120, x0 + 150, ground - 36)]
        elif k == 1:
            b += [bot(x0 + 44, ground), arrow(x0 + 100, x0 + 62, ground - 36)]
        elif k == 2:
            b.append(bot(x0 + 44, ground))
        elif k == 3:
            b += [bot(x0 + 104, ground), arrow(x0 + 120, x0 + 160, ground - 36, PLANS)]
            b.append(
                f'<line x1="{x0 + 120}" y1="{ground - 90}" x2="{x0 + 120}" y2="{ground + 14}" stroke="{PLANS}" stroke-dasharray="4 3"/>'
            )
        else:
            b.append(
                f'<rect x="{x0 + 110}" y="{ground}" width="60" height="14" fill="{INK}" opacity="0.25"/>'
            )
            b.append(
                f'<path d="M{x0 + 10},{ground} Q{x0 + 70},{ground - 100} {x0 + 140},{ground}" fill="none" stroke="{PLANS}" stroke-width="2" stroke-dasharray="5 4"/>'
            )
            b.append(bot(x0 + 132, ground - 10, PLANS))
        if k < 4:
            b.append(arrow(x0 + 186, x0 + 194, 180))
    b.append(
        text(
            20,
            312,
            "Choices: run-up (keep the landing speed, or 0, 0.8, 1.6 blocks, or as far as possible)"
            " x pace (sprint, walk) x takeoff (at once, 0.5, 0, -0.25, -0.5 blocks)",
            12,
            INK,
        )
    )
    b.append(
        text(
            20,
            330,
            'x air (keep going, let go, press back) = 150 plans. "Keep the landing speed" skips steps 1-3.',
            12,
            INK,
        )
    )
    return svg(1000, 346, b)


def shares() -> dict[str, dict[str, list[float]]]:
    """Streak share per map and seed, for both tables."""
    plans = {
        s: json.loads((HERE / f"plans-eval-seed{s}.json").read_text()) for s in SEEDS
    }
    per_tick = json.loads((BUTTONS / "streaks.json").read_text())
    most = {e["map"]: e["streak_max"] for e in plans["17"]}
    out: dict[str, dict[str, list[float]]] = {"per_tick": {}, "plans": {}}
    for m in MAPS:
        out["per_tick"][m] = [
            sum(per_tick[f"table-seed{s}"][m]) / most[m] for s in SEEDS
        ]
        out["plans"][m] = [
            next(e for e in plans[s] if e["map"] == m)["streaks"] / most[m]
            for s in SEEDS
        ]
    return out


def comparison() -> str:
    """Streak share per map: the per-tick table (PR 3) against jump plans."""
    data = shares()
    left, top, h, w = 70, 80, 240, 880
    b = [
        text(
            20,
            30,
            "Jumps landed in a row, from every start (share of the most possible)",
            17,
            bold=True,
        ),
        text(
            20,
            52,
            "Bars: average of 3 seeds. Dots: each seed. Simulator only.",
            13,
            MUTED,
        ),
    ]
    for t in range(0, 101, 25):
        y = top + h - t / 100 * h
        b.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + w}" y2="{y:.1f}" stroke="{GRID}"/>'
        )
        b.append(text(left - 8, y + 4, f"{t}%", 11, MUTED, "end"))
    for i, (m, label) in enumerate(MAPS.items()):
        gx = left + 40 + i * (w / 3)
        b.append(text(gx + 110, top + h + 22, label, 13, INK, "middle", bold=m != "1"))
        for k, (name, key, colour) in enumerate(
            (
                ("one button every 2 ticks", "per_tick", PER_TICK),
                ("one plan per jump", "plans", PLANS),
            )
        ):
            x = gx + k * 120
            values = data[key][m]
            mean = sum(values) / len(values)
            y = top + h - mean * h
            b.append(
                f'<rect x="{x}" y="{y:.1f}" width="100" height="{top + h - y:.1f}" rx="4" fill="{colour}"/>'
            )
            label_y = top + h - max([mean, *values]) * h - 12  # above the dots
            b.append(text(x + 50, label_y, f"{mean:.0%}", 13, INK, "middle", bold=True))
            for n, v in enumerate(values):
                b.append(
                    f'<circle cx="{x + 30 + n * 20}" cy="{top + h - v * h:.1f}" r="4.5" fill="{BG}" stroke="{INK}" stroke-width="1.5"/>'
                )
            if i == 0:
                b.append(
                    f'<rect x="{left + 40 + k * 260}" y="{top + h + 40}" width="14" height="14" rx="3" fill="{colour}"/>'
                )
                b.append(text(left + 60 + k * 260, top + h + 52, name, 12))
    return svg(980, top + h + 70, b)


def curve() -> str:
    """Map 1 validation streaks at every check, for each seed."""
    data = json.loads((HERE / "plans-curves.json").read_text())
    left, top, h, w = 60, 70, 220, 860
    runs = max(r for rows in data.values() for r, _ in rows)
    b = [
        text(
            20, 28, "Map 1 validation while training (streaks, max 406)", 17, bold=True
        ),
        text(
            20,
            48,
            "Checked every 2,000 practice runs. The highest check per seed is the table kept.",
            12,
            MUTED,
        ),
    ]
    for t in range(0, 401, 100):
        y = top + h - t / 406 * h
        b.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + w}" y2="{y:.1f}" stroke="{GRID}"/>'
        )
        b.append(text(left - 8, y + 4, str(t), 11, MUTED, "end"))
    for k in range(0, runs + 1, 10000):
        b.append(
            text(
                left + k / runs * w, top + h + 16, f"{k // 1000}k", 11, MUTED, "middle"
            )
        )
    for n, (seed, colour) in enumerate(SEEDS.items()):
        pts = " ".join(
            f"{left + r / runs * w:.1f},{top + h - v / 406 * h:.1f}"
            for r, v in data[seed]
        )
        b.append(
            f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round"/>'
        )
        b.append(
            f'<line x1="{left + 520 + n * 110}" y1="24" x2="{left + 542 + n * 110}" y2="24" stroke="{colour}" stroke-width="3"/>'
        )
        b.append(text(left + 548 + n * 110, 28, f"seed {seed}", 12))
    b.append(
        text(left + w / 2, top + h + 34, "practice runs played", 12, MUTED, "middle")
    )
    return svg(960, top + h + 46, b)


def main() -> None:
    (OUT / "plans.svg").write_text(plan_steps())
    (OUT / "results-plans.svg").write_text(comparison())
    (OUT / "results-plans-curve.svg").write_text(curve())


if __name__ == "__main__":
    main()
