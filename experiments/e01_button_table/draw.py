"""Draw the results figures as SVG from the JSON files next to this script.

uv run --locked python -m experiments.e01_button_table.draw
"""

import json
from itertools import pairwise
from pathlib import Path

from parkour.courses import DATA, load_platforms
from parkour.jumpgym.jumps import MAX_GAP, shape_of

HERE = Path(__file__).parent
OUT = HERE  # figures sit next to the JSON they draw
INK, MUTED, GRID, BG = "#1f2328", "#6e7781", "#d8dee4", "#ffffff"
SEEDS = {"17": "#2f6fdb", "43": "#d9661f", "71": "#3d4450"}
LANDED, MISSED, WALL = "#2f6fdb", "#eef1f4", "#c9302c"
FONT = 'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif"'


def svg(width: int, height: int, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" {FONT}><rect width="{width}" '
        f'height="{height}" fill="{BG}"/>{"".join(body)}</svg>'
    )


def text(
    x: float,
    y: float,
    s: str,
    size: int = 13,
    fill: str = INK,
    anchor: str = "start",
    bold: bool = False,
) -> str:
    weight = ' font-weight="bold"' if bold else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{weight}>{s}</text>'


def panel(
    x0: float,
    title: str,
    ymax: float,
    ticks: list[float],
    series: dict[str, list[tuple[float, float]]],
) -> list[str]:
    """One line chart, 400x220, runs 0-600k on x."""
    w, h, top = 400, 220, 70
    b = [text(x0, top - 22, title, 15, bold=True)]
    for t in ticks:
        y = top + h - t / ymax * h
        b += [
            f'<line x1="{x0}" y1="{y:.1f}" x2="{x0 + w}" y2="{y:.1f}" stroke="{GRID}"/>',
            text(x0 - 6, y + 4, f"{t:g}", 11, MUTED, "end"),
        ]
    for k in range(7):
        b.append(text(x0 + k * w / 6, top + h + 16, f"{k * 100}k", 11, MUTED, "middle"))
    for seed, pts in series.items():
        path = " ".join(
            f"{x0 + r / 600000 * w:.1f},{top + h - v / ymax * h:.1f}" for r, v in pts
        )
        b.append(
            f'<polyline points="{path}" fill="none" stroke="{SEEDS[seed]}" stroke-width="2" stroke-linejoin="round"/>'
        )
    b.append(
        text(x0 + w / 2, top + h + 34, "practice runs played", 12, MUTED, "middle")
    )
    return b


def curves() -> str:
    data = json.loads((HERE / "curves.json").read_text())
    practice: dict[str, list[tuple[float, float]]] = {}
    validation: dict[str, list[tuple[float, float]]] = {}
    for seed in SEEDS:
        rows = data[seed]
        # Average 20 checks (20,000 runs) so the trend is readable.
        window = range(19, len(rows), 10)
        practice[seed] = [
            (rows[i][0], sum(r[1] for r in rows[i - 19 : i + 1]) / 20000)
            for i in window
        ]
        validation[seed] = [
            (rows[i][0], sum(r[2] for r in rows[i - 19 : i + 1]) / 20) for i in window
        ]
    b: list[str] = []
    for k, (seed, colour) in enumerate(SEEDS.items()):
        x = 60 + k * 110
        b.append(
            f'<line x1="{x}" y1="18" x2="{x + 22}" y2="18" stroke="{colour}" stroke-width="3"/>'
        )
        b.append(text(x + 28, 22, f"seed {seed}", 12))
    b += panel(60, "Practice: jumps landed per run", 3, [0, 1, 2, 3], practice)
    b += panel(
        560,
        "Validation: Map 1 score per check (max 55)",
        55,
        [0, 10, 20, 30, 40, 50],
        validation,
    )
    b.append(
        text(
            60,
            368,
            "Both averaged over 20 checks (20,000 runs). Practice includes exploring, which falls to its lowest at 600k. Validation = route + jumps 2-28 alone.",
            12,
            MUTED,
        )
    )
    return svg(1040, 380, b)


def jumps() -> str:
    evals = {s: json.loads((HERE / f"eval-seed{s}.json").read_text()) for s in SEEDS}
    cell, gap_y = 26, 150
    b = [
        text(
            20,
            28,
            "Every map jump, tried alone from standing (filled = landed)",
            17,
            bold=True,
        )
    ]
    for i, m in enumerate("123"):
        blocks = load_platforms(DATA / f"map{m}-platforms.csv")
        shapes = [shape_of(a, c) for a, c in pairwise(blocks)]
        y0 = 60 + i * gap_y
        role = "validation" if m == "1" else "test"
        b.append(text(20, y0 + 12, f"Map {m}", 14, bold=True))
        b.append(text(20, y0 + 30, role, 12, MUTED))
        for r, seed in enumerate(SEEDS):
            solo = next(e for e in evals[seed] if e["map"] == m)["solo_landed"]
            b.append(text(132, y0 + r * cell + 17, f"seed {seed}", 11, MUTED, "end"))
            for j, landed in enumerate(solo):
                x = 140 + j * cell
                fill = LANDED if landed else MISSED
                b.append(
                    f'<rect x="{x}" y="{y0 + r * cell}" width="{cell - 3}" height="{cell - 3}" rx="3" fill="{fill}"/>'
                )
        for j, s in enumerate(shapes):
            x = 140 + j * cell + (cell - 3) / 2
            wall = s.gap > MAX_GAP.get(s.rise, 0)
            colour = WALL if wall else MUTED
            b.append(
                text(x, y0 + 3 * cell + 12, str(s.gap), 10, colour, "middle", wall)
            )
            b.append(
                text(
                    x,
                    y0 + 3 * cell + 24,
                    f"{s.rise:+d}" if s.rise else "0",
                    10,
                    colour,
                    "middle",
                    wall,
                )
            )
        b.append(text(132, y0 + 3 * cell + 12, "gap", 10, MUTED, "end"))
        b.append(text(132, y0 + 3 * cell + 24, "rise", 10, MUTED, "end"))
    b.append(
        text(
            20,
            520,
            "Red gap/rise: no back-up-run-jump plan clears it with these 7 buttons (gap 5 at rise -1).",
            12,
            WALL,
        )
    )
    return svg(890, 535, b)


def main() -> None:
    (OUT / "results-curves.svg").write_text(curves())
    (OUT / "results-jumps.svg").write_text(jumps())


if __name__ == "__main__":
    main()
