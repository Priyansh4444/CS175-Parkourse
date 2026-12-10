"""Draw the report's charts (light theme, for print) from the experiment JSON.

Run from the repository root with any Python that has matplotlib:
    python3 docs/report/make_figures.py
Writes docs/report/figures/{shapes,chain,curve}.svg.
"""

import json
from collections import Counter
from pathlib import Path
from random import Random

import matplotlib

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/report/figures"
EXP = ROOT / "experiments"
for f in (ROOT / "docs/slides/fonts").glob("Inter-*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update(
    {
        "font.family": ["Inter", "DejaVu Sans"],
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#888",
        "axes.labelcolor": "#333",
        "xtick.color": "#444",
        "ytick.color": "#444",
        "svg.fonttype": "path",
    }
)
BLUE, ORANGE, GRAY, RED, GREEN = "#2f6fd6", "#e07020", "#9aa3ad", "#c62828", "#2e7d32"


def shapes() -> None:
    """Jump shapes on the three maps vs the 150 held-out courses (seed 999)."""
    import sys

    sys.path.insert(0, str(ROOT))
    from parkour.courses import load_platforms
    from parkour.jumpgym.jumps import practice_course, shape_of

    def count(courses: list) -> Counter:
        c: Counter = Counter()
        for co in courses:
            for a, b in itertools.pairwise(co):
                s = shape_of(a, b)
                c[(s.gap, s.rise)] += 1
        return c

    maps = count(
        [load_platforms(ROOT / f"parkour/maps/map{m}-platforms.csv") for m in (1, 2, 3)]
    )
    rng = Random(999)
    held = count([practice_course(rng, 8, x=500 * n) for n in range(150)])
    gaps, rises = list(range(1, 7)), list(range(1, -7, -1))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"wspace": 0.25})
    for ax, data, title in (
        (axes[0], maps, "Maps 1-3: 80 jumps (all straight)"),
        (axes[1], held, "Held-out practice courses, seed 999: 1,199 jumps"),
    ):
        total = sum(data.values())
        grid = np.array([[data[(g, r)] for g in gaps] for r in rises], dtype=float)
        ax.imshow(grid / total, cmap="Blues", vmin=0, vmax=0.22, aspect="auto")
        for i, _r in enumerate(rises):
            for j, _g in enumerate(gaps):
                v = int(grid[i, j])
                if v:
                    dark = grid[i, j] / total > 0.11
                    ax.text(
                        j,
                        i,
                        str(v),
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="white" if dark else "#222",
                    )
        ax.set_xticks(range(len(gaps)), [str(g) for g in gaps])
        ax.set_yticks(range(len(rises)), [f"{r:+d}" if r else "0" for r in rises])
        ax.set_xlabel("gap (blocks of air)")
        ax.set_title(title, fontsize=9, loc="left")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("rise (blocks)")
    axes[0].add_patch(plt.Rectangle((2.5, 0.5), 1, 1, fill=False, ec=ORANGE, lw=1.6))
    fig.savefig(OUT / "shapes.svg", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def chain() -> None:
    """Held-out chain (seed 999) for every agent, with the fresh seed 4242."""
    opt = json.loads((EXP / "e04_deep_rl_and_ceiling/optimality.json").read_text())
    fresh = json.loads((EXP / "e04_deep_rl_and_ceiling/fresh-4242.json").read_text())[
        "scores"
    ]
    dec = json.loads((EXP / "e08_decisions/decisions.json").read_text())
    deep, hill, par = opt["deep"], opt["hill"], opt["parallel"]["runs"]
    st = dec["dagger"]["students"]
    rows = [
        # label, seed-999 values, seed-4242 values, kind
        (
            "Plan Q-table, 60k runs",
            [hill["base-17"]["heldout_chain"], hill["base-43"]["heldout_chain"]],
            [fresh["table-60k-17"]["chain"], fresh["table-60k-43"]["chain"]],
            "table",
        ),
        (
            "Plan Q-table, 1.2M runs, step 1/visits",
            [
                par["count-own-1.2m"]["plateau_chain"],
                par["count-own-1.2m-43"]["plateau_chain"],
            ],
            [],
            "table",
        ),
        (
            "DAgger: table copying lookahead-2",
            [r["chain"] for r in st["table student"]],
            [],
            "table",
        ),
        (
            "DQN over plans",
            [deep["dqn-plans-17"]["held_out"]["chain"]],
            [fresh["dqn-17"]["chain"]],
            "deep",
        ),
        (
            "Trees (FQI), table's row only",
            [
                deep["trees-row-17"]["held_out"]["chain"],
                deep["trees-row-43"]["held_out"]["chain"],
            ],
            [fresh["trees-row-17"]["chain"], fresh["trees-row-43"]["chain"]],
            "deep",
        ),
        (
            "PPO over plans",
            [
                deep["ppo-plans-17"]["held_out"]["chain"],
                deep["ppo-plans-43"]["held_out"]["chain"],
            ],
            [fresh["ppo-17"]["chain"], fresh["ppo-43"]["chain"]],
            "deep",
        ),
        (
            "Trees (FQI), raw measurements",
            [deep["fqi-17"]["held_out"]["chain"], deep["fqi-43"]["held_out"]["chain"]],
            [fresh["trees-17"]["chain"], fresh["trees-43"]["chain"]],
            "deep",
        ),
        (
            "Lookahead-1 (planner)",
            [dec["chain_and_decision_time"]["Lookahead-1"]["chain"]],
            [],
            "plan",
        ),
        (
            "Lookahead-2 (planner)",
            [dec["chain_and_decision_time"]["Lookahead-2"]["chain"]],
            [],
            "plan",
        ),
    ]
    color = {"table": BLUE, "deep": "#5b8fe0", "plan": GRAY}
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ys = np.arange(len(rows))[::-1]
    for y, (_label, v, f, kind) in zip(ys, rows, strict=True):
        ax.barh(y, np.mean(v), height=0.62, color=color[kind])
        ax.scatter(
            v, [y] * len(v), s=16, color="white", edgecolor="#222", lw=0.8, zorder=3
        )
        if f:
            ax.scatter(
                f,
                [y] * len(f),
                s=26,
                marker="D",
                color=ORANGE,
                edgecolor="#222",
                lw=0.6,
                zorder=4,
            )
        txt = " / ".join(str(x) for x in v)
        if len(v) == 3:
            txt = f"{min(v)}-{max(v)}"
        ax.text(12, y, txt, va="center", fontsize=8, color="white", fontweight="bold")
    ax.axvline(911, color=RED, ls="--", lw=1.2)
    ax.text(
        918, ys[0] + 0.55, "search ceiling >= 911", color=RED, fontsize=8, va="center"
    )
    ax.axvline(1199, color="#bbb", lw=0.8)
    ax.text(1195, ys[-1] - 0.7, "max 1,199", color="#777", fontsize=7.5, ha="right")
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(0, 1210)
    ax.set_ylim(ys[-1] - 1.1, ys[0] + 0.9)
    ax.set_xlabel(
        "chain: jumps landed in a row from each course start, summed over 150 courses"
    )
    ax.tick_params(axis="y", length=0)
    ax.scatter(
        [],
        [],
        s=16,
        color="white",
        edgecolor="#222",
        label="seed 999 (validation yardstick), one dot per training seed / round",
    )
    ax.scatter(
        [],
        [],
        s=26,
        marker="D",
        color=ORANGE,
        edgecolor="#222",
        label="seed 4242 (fresh courses, scored once)",
    )
    ax.legend(
        loc="lower right",
        fontsize=7.5,
        frameon=False,
        bbox_to_anchor=(1.0, -0.42),
        ncol=1,
    )
    fig.savefig(OUT / "chain.svg", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def curve() -> None:
    """Held-out chain against jumps of practice: parallel table vs DQN."""
    c = json.loads((ROOT / "docs/slides/data/parallel-curves.json").read_text())
    fig, ax = plt.subplots(figsize=(7.0, 2.1))
    for key, col, lab, ls in (
        ("count-own-1.2m", BLUE, "Q-table, step 1/visits, seed 17", "-"),
        ("count-own-1.2m-43", BLUE, "Q-table, step 1/visits, seed 43", "--"),
        ("base-own-1.2m", GRAY, "Q-table, step 0.1", "-"),
        ("dqn-curve-17", ORANGE, "DQN, seed 17", "-"),
        ("dqn-curve-43", ORANGE, "DQN, seed 43", "--"),
    ):
        xs, ys = zip(*c[key], strict=True)
        ax.plot(xs, ys, ls, color=col, lw=1.5, marker="o", ms=3, label=lab)
    xs, ys = zip(*c["base-same-60k"], strict=True)
    ax.plot(
        xs,
        ys,
        ":",
        color=GRAY,
        lw=1.3,
        marker="o",
        ms=3,
        label="Q-table, step 0.1, first 60k runs",
    )
    ax.axhline(911, color=RED, ls="--", lw=1)
    ax.text(2.2e4, 880, "search ceiling >= 911", color=RED, fontsize=8)
    ax.set_xscale("log")
    ax.set_ylim(450, 950)
    ax.set_xlabel("jumps of practice (log scale)")
    ax.set_ylabel("held-out chain (seed 999)")
    ax.grid(axis="y", color="#eee")
    ax.legend(
        fontsize=7.5,
        frameon=False,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
    )
    fig.savefig(OUT / "curve.svg", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    shapes()
    chain()
    curve()
