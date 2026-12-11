"""Draw the report's figures as vector PDFs from the same data files as the slides.

    uv run --with matplotlib python docs/report/figures.py

Writes docs/report/figures/{plans-vs-buttons,curves,transfer,hard}.pdf.
"""

import json
import statistics
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "slides" / "data"
OUT = HERE / "figures"

TABLE, DQN, PPO = "#0e7490", "#6d28d9", "#be185d"
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
RANDOM = "#dc2626"

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def plans_vs_buttons() -> None:
    d = json.loads((DATA / "plans-vs-buttons.json").read_text())
    maps = ["Map 1\n(validation)", "Map 2\n(test)", "Map 3\n(test)"]
    fig, ax = plt.subplots(figsize=(3.3, 2.1))
    w = 0.36
    for i, (key, label, color) in enumerate(
        [
            ("buttons_pct", "button every 2 ticks", "#9ca3af"),
            ("plans_pct", "one plan per jump", TABLE),
        ]
    ):
        xs = [m + (i - 0.5) * w for m in range(3)]
        bars = ax.bar(xs, d[key], w * 0.94, color=color, label=label)
        ax.bar_label(bars, fmt="%d%%", padding=1.5, fontsize=7.5, color=INK)
    ax.set_xticks(range(3), maps)
    ax.set_ylabel("jumps landed (%)")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)
    save(fig, "plans-vs-buttons")


def curves() -> None:
    c = json.loads((DATA / "parallel-curves.json").read_text())

    def mean(names: list[str]) -> tuple[list[float], list[float]]:
        rows = [c[n] for n in names]
        n = min(len(r) for r in rows)
        xs = [statistics.mean(r[i][0] for r in rows) for i in range(n)]
        ys = [statistics.mean(r[i][1] for r in rows) for i in range(n)]
        return xs, ys

    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for names, label, color in [
        (["table-17", "table-43"], "Q-table", TABLE),
        (["dqn-17", "dqn-43"], "DQN", DQN),
        (["ppo-17", "ppo-43"], "PPO", PPO),
    ]:
        xs, ys = mean(names)
        ax.plot(xs, ys, color=color, lw=1.6, marker="o", ms=2.8, label=label)
    ax.axhline(640, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.text(2.2e4, 643, "640", color=MUTED, fontsize=7)
    ax.set_xscale("log")
    ax.set_xlim(2e4, 5e6)
    ax.set_ylim(560, 760)
    ax.set_xlabel("practice jumps (log scale)")
    ax.set_ylabel("streak on 150 validation courses")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    save(fig, "curves")


def transfer() -> None:
    d = json.loads((DATA / "transfer.json").read_text())["seeds"]["999"]
    groups = [
        ("flat4", "flat 4-gaps", 10),
        ("gap3", "3-block gaps", 13),
        ("gap4", "4-block gaps", 10),
        ("drop3", "3-block drops", 4),
        ("up1", "1-block climbs", 20),
    ]
    learners = [
        ("table-count", "Q-table", TABLE),
        ("dqn", "DQN", DQN),
        ("ppo", "PPO", PPO),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 2.2))
    w = 0.26
    for li, (key, label, color) in enumerate(learners):
        vals = [
            statistics.mean(
                d[g][key][run]["held_out_shapes"]["landed_of_landable"] * 100
                for run in ("control", "held_out_trained")
            )
            for g, _, _ in groups
        ]
        xs = [gi + (li - 1) * w for gi in range(len(groups))]
        bars = ax.bar(xs, vals, w * 0.92, color=color, label=label)
        ax.bar_label(bars, fmt="%.0f", padding=1.5, fontsize=7, color=INK)
    for gi, (g, _, _) in enumerate(groups):
        r = d[g]["dqn"]["random_plan_expectation"] * 100
        ax.hlines(
            r, gi - 1.5 * w, gi + 1.5 * w, color=RANDOM, lw=1.4, linestyles=(0, (3, 2))
        )
    ax.plot([], [], color=RANDOM, lw=1.4, ls=(0, (3, 2)), label="random plan")
    ax.set_xticks(
        range(len(groups)),
        [f"{name}\n{share}% of practice" for _, name, share in groups],
    )
    ax.set_ylabel("% of landable jumps landed")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(
        frameon=False,
        fontsize=7.5,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
    )
    save(fig, "transfer")


def hard() -> None:
    rows = [
        ("Q-table", 76.4, 36.6, TABLE),
        ("DQN", 84.3, 41.2, DQN),
        ("PPO", 87.1, 43.1, PPO),
    ]
    fig, ax = plt.subplots(figsize=(3.3, 1.55))
    for i, (_name, easy, tough, color) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot(
            [tough, easy], [y, y], color=GRID, lw=3, solid_capstyle="round", zorder=1
        )
        ax.scatter(
            [easy], [y], s=26, facecolor="white", edgecolor=color, lw=1.4, zorder=2
        )
        ax.scatter([tough], [y], s=26, color=color, zorder=2)
        ax.text(easy + 2, y, f"{easy:.0f}%", va="center", fontsize=7.2, color=INK)
        ax.text(
            tough - 2,
            y,
            f"{tough:.0f}%",
            va="center",
            ha="right",
            fontsize=7.2,
            color=INK,
        )
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.set_xlim(20, 100)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("streak, % of jumps landed in a row")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.scatter(
        [],
        [],
        s=22,
        facecolor="white",
        edgecolor=MUTED,
        label="random landable courses",
    )
    ax.scatter([], [], s=22, color=MUTED, label="hard courses")
    ax.legend(
        frameon=False,
        fontsize=7,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.45, 1.3),
    )
    save(fig, "hard")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plans_vs_buttons()
    curves()
    transfer()
    hard()
