"""Held-out chain landings by learner against the search ceiling (data: optimality.md)."""

from pathlib import Path

ROWS = [  # name, seeds' chain landings (results/optimality.json)
    ("Batch table (same rows, solved exactly)", [445, 425]),
    ("Plan Q-table, picked on Map 1", [550, 568, 621]),
    ("Plan Q-table, all 60k runs", [606, 576]),
    ("DQN over plans", [678]),
    ("Trees seeing only the table's row", [704, 686]),
    ("PPO over plans", [714, 748]),
    ("Trees on raw measurements", [732, 734]),
]
CEILING, MAX = 911, 1199
W, LEFT, TOP, ROW = 760, 290, 46, 34
H = TOP + ROW * len(ROWS) + 40


def x(v: float) -> float:
    return LEFT + (W - LEFT - 30) * v / 1200


out = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui, sans-serif" font-size="13">',
    '<rect width="100%" height="100%" fill="#ffffff"/>',
    f'<text x="16" y="24" font-size="15" font-weight="600" fill="#1f2328">Jumps landed in a row on 150 fresh practice courses (of {MAX})</text>',
]
for v in range(0, 1201, 200):
    out.append(
        f'<line x1="{x(v):.1f}" y1="{TOP - 6}" x2="{x(v):.1f}" y2="{H - 34}" stroke="#d0d7de" stroke-width="1"/>'
    )
    out.append(
        f'<text x="{x(v):.1f}" y="{H - 18}" text-anchor="middle" fill="#59636e">{v}</text>'
    )
for i, (name, vals) in enumerate(ROWS):
    y = TOP + i * ROW
    mean = sum(vals) / len(vals)
    out.append(
        f'<text x="{LEFT - 10}" y="{y + 15}" text-anchor="end" fill="#1f2328">{name}</text>'
    )
    out.append(
        f'<rect x="{LEFT}" y="{y + 3}" width="{x(mean) - LEFT:.1f}" height="16" rx="4" fill="#3b6fd4"/>'
    )
    for v in vals:
        out.append(
            f'<circle cx="{x(v):.1f}" cy="{y + 11}" r="4" fill="#ffffff" stroke="#1f2328" stroke-width="1.5"><title>{v}</title></circle>'
        )
    out.append(
        f'<text x="{x(max(vals)) + 10:.1f}" y="{y + 15}" fill="#1f2328">{" / ".join(map(str, vals))}</text>'
    )
out.append(
    f'<line x1="{x(CEILING):.1f}" y1="{TOP - 10}" x2="{x(CEILING):.1f}" y2="{H - 34}" stroke="#c4314b" stroke-width="2" stroke-dasharray="5 4"/>'
)
out.append(
    f'<text x="{x(CEILING) + 6:.1f}" y="{TOP - 12}" fill="#c4314b">search ceiling ≥ {CEILING}</text>'
)
out.append("</svg>")
Path(__file__).with_name("chain-vs-ceiling.svg").write_text("\n".join(out))
