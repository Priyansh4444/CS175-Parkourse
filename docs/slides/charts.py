"""Slide charts for the Parkourse deck: OLED black theme, Google Sans, transparent PNGs, results only.

Run from anywhere:  python docs/slides/charts.py
Reads results from experiments/ and docs/slides/data/, writes docs/slides/img/.
Font: Google Sans from ~/.local/share/fonts/google (not redistributed here); falls back to Inter in docs/slides/fonts/.
Each chart is drawn at the size it takes on a 10 x 5.625 in slide, so font sizes match the slide.
"""

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXP = ROOT / "experiments"
DATA = HERE / "data"
OUT = HERE / "img"
OUT.mkdir(exist_ok=True)
for f in [
    *(HERE / "fonts").glob("*.ttf"),
    *(Path.home() / ".local/share/fonts/google").glob("GoogleSans-*.ttf"),
]:
    font_manager.fontManager.addfont(str(f))

# Deck tokens. Text inks for all words; series hues only on marks.
BG, CARD, LINE = "#000000", "#0D0D0F", "#1C1C21"
TEXT, MUTED, AXIS = "#F5F5F7", "#9A9AA3", "#3A3A42"
# Categorical series, validated on the dark surface (validate_palette.js --mode dark --pairs all):
CYAN, VIOLET, PINK = "#08AFCB", "#8B5CF6", "#F06292"
# One colour per agent across every chart: Q-table cyan, DQN violet, 2-jump lookahead pink.
# Every mark also carries a text label.
TABLE, DQN, LA = CYAN, VIOLET, PINK
BASE = "#4A5568"  # neutral baseline ("before", out of reach)
GOOD, BAD, LOOK = (
    "#34D399",
    "#F87171",
    "#FBBF24",
)  # status inks; amber marks the one thing to look at

plt.rcParams.update(
    {
        "font.family": ["Google Sans", "Inter", "DejaVu Sans"],
        "font.size": 11,
        "text.color": TEXT,
        "axes.labelcolor": MUTED,
        "axes.labelsize": 10.5,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "xtick.labelcolor": MUTED,
        "ytick.labelcolor": MUTED,
        "axes.edgecolor": AXIS,
        "axes.facecolor": "none",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": LINE,
        "grid.linewidth": 0.8,
        "savefig.transparent": True,
        "figure.dpi": 200,
    }
)


def fig(w, h):
    return plt.subplots(figsize=(w, h), layout="constrained")


def caption(ax, text, x=0.0, y=1.03):
    """Small muted line above the plot saying what the axis measures."""
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        color=MUTED,
        fontsize=10,
        ha="left",
        va="bottom",
    )


def look(ax, text, xy, xytext, ha="left", curve=0.0, va="center", coords="data"):
    """Amber arrow plus a 3-6 word label: the one thing to look at."""
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        textcoords=coords,
        color=LOOK,
        fontsize=11,
        ha=ha,
        va=va,
        fontweight="semibold",
        linespacing=1.2,
        arrowprops={
            "arrowstyle": "-|>",
            "color": LOOK,
            "lw": 1.4,
            "shrinkA": 4,
            "shrinkB": 4,
            "connectionstyle": f"arc3,rad={curve}",
            "mutation_scale": 13,
        },
    )


def key(ax, items, x=0.0, y=1.03):
    """One-row legend: coloured square + text-ink label, left to right."""
    f_ = ax.figure
    f_.canvas.draw()
    r = f_.canvas.get_renderer()
    pos = x
    for name, col in items:
        sq = ax.text(
            pos,
            y,
            "■",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=12,
            color=col,
        )
        sb = sq.get_window_extent(r).transformed(ax.transAxes.inverted())
        lab = ax.text(
            sb.x1 + 0.008,
            y,
            name,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10.5,
            color=TEXT,
        )
        bb = lab.get_window_extent(r).transformed(ax.transAxes.inverted())
        pos = bb.x1 + 0.035


def bare(ax, x=True, y=True):
    if not x:
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    if not y:
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)


def save(f, name, pad=0.1):
    f.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=pad)
    plt.close(f)


def curves():
    return json.loads((DATA / "parallel-curves.json").read_text())


def decisions():
    return json.loads((EXP / "e08_decisions/decisions.json").read_text())


# ---------------------------------------------------------------------------


def plans_result():
    """Slide: one plan per jump vs buttons every 2 ticks, streaks per map (README section 7)."""
    f, ax = fig(6.0, 3.55)
    maps = ["Map 1\n(validation)", "Map 2\n(test, unseen)", "Map 3\n(test, unseen)"]
    before, after = [39, 17, 10], [82, 40, 19]
    xs = np.arange(3)
    w = 0.34
    alpha = [0.45, 1, 1]  # Map 1 picked the kept copy, so it is dimmed
    for x, b, a, al in zip(xs, before, after, alpha, strict=False):
        ax.bar(x - w / 2 - 0.02, b, w, color=BASE, alpha=al)
        ax.bar(x + w / 2 + 0.02, a, w, color=CYAN, alpha=al)
    for x, b, a in zip(xs, before, after, strict=False):
        ax.text(x - w / 2 - 0.02, b + 2, f"{b}%", ha="center", color=MUTED, fontsize=11)
        ax.text(
            x + w / 2 + 0.02,
            a + 2,
            f"{a}%",
            ha="center",
            color=TEXT,
            fontsize=13,
            fontweight="bold",
        )
    ax.set_xticks(xs, maps, color=TEXT)
    ax.tick_params(axis="x", length=0, pad=6, labelcolor=TEXT)
    bare(ax, y=False)
    ax.set_ylim(0, 100)
    key(ax, [("buttons every 2 ticks", BASE), ("one plan per jump", CYAN)], y=1.0)
    caption(ax, "streak: % of the most possible   ↑ higher is better", y=1.09)
    look(ax, "unseen maps: about 2×", (1 + w / 2 + 0.02, 44), (1.25, 72), curve=0.25)
    ax.annotate(
        "",
        xy=(2 + w / 2 + 0.02, 23),
        xytext=(1.6, 68),
        arrowprops={
            "arrowstyle": "-|>",
            "color": LOOK,
            "lw": 1.4,
            "shrinkA": 4,
            "shrinkB": 4,
            "connectionstyle": "arc3,rad=-0.2",
            "mutation_scale": 13,
        },
    )
    save(f, "plans-result")


def learning_curve():
    """Slide: held-out chain score vs practice, mean of 2 seeds each."""
    f, ax = fig(9.0, 3.45)
    c = curves()

    def line(names, color, _label):
        rows = [c[n] for n in names]
        n = min(len(r) for r in rows)
        xs = [statistics.mean(r[i][0] for r in rows) for i in range(n)]
        ys = [statistics.mean(r[i][1] for r in rows) for i in range(n)]
        ax.plot(
            xs,
            ys,
            color=color,
            lw=2.4,
            marker="o",
            ms=5,
            markeredgecolor=CARD,
            markeredgewidth=1,
        )
        return xs, ys

    dx, dy = line(["dqn-curve-17", "dqn-curve-43"], VIOLET, "DQN")
    _tx, _ty = line(["count-own-1.2m", "count-own-1.2m-43"], CYAN, "Q-table")
    ax.set_xscale("log")
    ax.set_xlim(2e4, 8e6)
    ax.text(
        dx[-1] * 1.18,
        dy[-1],
        "DQN",
        color=TEXT,
        fontsize=12.5,
        fontweight="semibold",
        va="center",
    )
    ax.text(
        2.2e6,
        637,
        "Q-table",
        color=TEXT,
        fontsize=12.5,
        fontweight="semibold",
        va="center",
    )
    ax.set_ylim(560, 760)
    ax.set_xticks([25e3, 1e5, 1e6, 3.5e6], ["25k", "100k", "1M", "3.5M"])
    ax.minorticks_off()
    ax.set_yticks([600, 650, 700, 750])
    ax.grid(axis="y")
    ax.set_xlabel("jumps of practice (log scale)")
    caption(ax, "streak on 150 held-out courses (max 1,199)   ↑ higher is better")
    # plateaus: mean of the last 3 checks, 2 seeds each (710/712 and 681/678)
    ax.hlines(711, 1.5e5, 7e5, color=VIOLET, lw=1, ls=(0, (3, 3)))
    ax.hlines(680, 1.0e6, 3.6e6, color=CYAN, lw=1, ls=(0, (3, 3)))
    ax.annotate(
        "",
        xy=(3.9e6, 680),
        xytext=(3.9e6, 711),
        arrowprops={"arrowstyle": "<->", "color": LOOK, "lw": 1.3},
    )
    ax.hlines(711, 7e5, 3.9e6, color=VIOLET, lw=0.8, ls=(0, (1, 3)))
    ax.text(
        4.3e6,
        695.5,
        "~30\nlower",
        color=LOOK,
        fontsize=11,
        fontweight="semibold",
        va="center",
    )
    ax.annotate(
        "",
        xy=(1.0e6, 640),
        xytext=(5.2e4, 640),
        arrowprops={"arrowstyle": "<->", "color": LOOK, "lw": 1.3},
    )
    ax.text(
        2.3e5,
        616,
        "~20× less practice to reach 640",
        color=LOOK,
        fontsize=11,
        fontweight="semibold",
        ha="center",
        va="top",
    )
    save(f, "learning-curve")


def ceiling():
    """Slide: the three agents vs the search ceiling, held-out seed 999."""
    f, ax = fig(9.0, 2.75)
    rows = [  # (label, score, colour)
        (
            "Q-table",
            680,
            TABLE,
        ),  # parallel 1.2M, step 1/visits, last 3 checks, seeds 17/43: 681/678
        ("DQN", 711, DQN),  # 710/712
        ("2-jump lookahead", 907, LA),  # e08 decisions.json
    ]
    ys = np.arange(len(rows))[::-1]
    ax.barh(ys, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
    for y, (_name, v, _col) in zip(ys, rows, strict=False):
        ax.text(
            v - 14,
            y,
            f"{v}",
            va="center",
            ha="right",
            color=BG,
            fontsize=13,
            fontweight="bold",
        )
        ax.text(
            v + 14,
            y,
            {680: "75% of search", 711: "78% of search", 907: "within 4 of search"}[v],
            va="center",
            ha="left",
            color=MUTED,
            fontsize=10.5,
        )
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=12)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.axvline(911, color=TEXT, ls=(0, (4, 3)), lw=1.2)
    ax.text(
        1150,
        2.0,
        "best possible\n≥ 911 (search)",
        ha="right",
        va="center",
        fontsize=10.5,
        color=TEXT,
    )
    ax.set_xlim(0, 1199)
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xticks([0, 300, 600, 900, 1199], ["0", "300", "600", "900", "1,199"])
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("streak on 150 held-out courses (max 1,199)   → higher is better")
    ax.annotate(
        "",
        xy=(907, 0.5),
        xytext=(680, 0.5),
        arrowprops={
            "arrowstyle": "-|>",
            "color": LOOK,
            "lw": 1.5,
            "mutation_scale": 13,
        },
    )
    ax.text(
        668,
        0.5,
        "+227 over the best Q-table",
        color=LOOK,
        fontsize=11,
        fontweight="semibold",
        ha="right",
        va="center",
    )
    save(f, "ceiling")


def choices():
    """Slide sl_11: share of right choices on decisions where some plan lands (landable-choices.json).
    Impossible jumps and bad set-ups are skipped. The lookahead checks every plan, so it is right by construction."""
    d = json.loads((DATA / "landable-choices.json").read_text())

    def pct(k):
        return d[k]["counts"]["right"] / d[k]["counts"]["landable decisions"] * 100

    rows = [
        (
            "Q-table",
            pct("Q-table (step 1/visits)"),
            d["Q-table (step 1/visits)"]["counts"]["wrong"],
            TABLE,
        ),
        ("DQN", pct("DQN"), d["DQN"]["counts"]["wrong"], DQN),
        ("2-jump lookahead", 100.0, 0, LA),
    ]
    f, ax = fig(6.1, 2.9)
    ys = np.arange(len(rows))[::-1]
    ax.axvline(98.9, color=TEXT, ls=(0, (4, 3)), lw=1.2)
    ax.text(
        98.75,
        2.55,
        "a table with the best\nplan in every row: 98.9%",
        ha="right",
        va="center",
        fontsize=10,
        color=TEXT,
    )
    for y, (_name, v, wrong, col) in zip(ys, rows, strict=False):
        ax.scatter([v], [y], s=110, color=col, zorder=3, edgecolor=CARD, lw=1.2)
        ax.text(
            v - 0.25,
            y + 0.3,
            (f"{v:.1f}%" if v < 100 else "100%"),
            ha="center" if v > 99 else "right",
            va="bottom",
            fontsize=12,
            color=TEXT,
            fontweight="bold",
        )
        ax.text(
            90.15,
            y + 0.3,
            f"{wrong} wrong" if wrong else "0 wrong: it checks every plan",
            fontsize=10,
            color=MUTED,
            va="bottom",
        )
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=11.5)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(90, 100.6)
    ax.set_ylim(-0.45, 2.85)
    ax.set_xticks(
        [90, 92, 94, 96, 98, 100], ["90%", "92%", "94%", "96%", "98%", "100%"]
    )
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel(
        "right plan picked, on ~1,110 jumps some plan can land   → higher is better"
    )
    save(f, "choices")


def table_cells():
    """Slide sl_12: 611k (row, plan) cells, 80,198 ever tried (decisions.json aliasing), as a 10 x 10 waffle."""
    f, ax = fig(4.6, 3.6)
    n = 13  # 80,198 / 611k = 13.1%
    for i in range(100):
        r, c_ = divmod(i, 10)
        ax.add_patch(
            plt.Rectangle(
                (c_ * 1.12, (9 - r) * 1.12),
                1,
                1,
                color=CYAN if i < n else "#1F1F25",
                lw=0,
            )
        )
    ax.set_xlim(-0.1, 11.3)
    ax.set_ylim(-0.1, 11.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0, 11.45, "■", color=CYAN, fontsize=12, va="bottom")
    ax.text(
        0.75, 11.45, "tried at least once (80k)", color=TEXT, fontsize=10.5, va="bottom"
    )
    ax.text(0, 12.25, "■", color="#3A3A44", fontsize=12, va="bottom")
    ax.text(0.75, 12.25, "never tried (531k)", color=TEXT, fontsize=10.5, va="bottom")
    ax.set_ylim(-0.1, 13.2)
    save(f, "table-cells")


def lookahead_how():
    """Explainer: how the 2-jump lookahead picks a plan. Three candidate plans from block A, checked in the simulator."""
    from matplotlib.patches import FancyBboxPatch

    f, ax = fig(9.1, 2.55)
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.15, 2.9)
    ax.axis("off")

    def block(x, y, w, lab):
        ax.add_patch(
            FancyBboxPatch(
                (x, y - 0.28), w, 0.28, boxstyle="square,pad=0", fc="#2A2A31", ec="none"
            )
        )
        ax.text(
            x + w / 2, y - 0.5, lab, color=MUTED, fontsize=10, ha="center", va="center"
        )

    def arc(x0, x1, y0, y1, h, col, ls="-"):
        t = np.linspace(0, 1, 50)
        ax.plot(
            x0 + (x1 - x0) * t,
            y0 + (y1 - y0) * t + h * np.sin(np.pi * t),
            color=col,
            lw=2,
            ls=ls,
        )

    block(0.0, 0.9, 1.5, "now")
    block(3.0, 0.9, 0.7, "next block")
    block(5.6, 1.5, 0.5, "the one after")
    # plan 1: falls short
    arc(1.4, 2.6, 0.95, 0.15, 0.6, BAD, (0, (3, 2)))
    ax.text(
        2.62,
        0.05,
        "✗ A",
        color=BAD,
        fontsize=15,
        fontweight="bold",
        ha="center",
        va="center",
    )
    # plan 2: lands at the far edge, but nothing reaches the next block
    arc(1.45, 3.62, 0.95, 0.95, 0.95, LOOK)
    arc(3.62, 5.1, 0.95, 0.3, 0.5, LOOK, (0, (1.5, 2)))
    ax.text(
        5.15,
        0.15,
        "✗ B",
        color=LOOK,
        fontsize=15,
        fontweight="bold",
        ha="center",
        va="center",
    )
    # plan 3: lands near and the next jump is still possible
    arc(1.5, 3.2, 0.95, 0.95, 0.75, GOOD)
    arc(3.2, 5.85, 0.95, 1.55, 0.7, GOOD, (0, (1.5, 2)))
    ax.text(
        5.85,
        2.05,
        "✓ C",
        color=GOOD,
        fontsize=15,
        fontweight="bold",
        ha="center",
        va="center",
    )
    # the rule, right side
    steps = [
        ("1", "Rank the 150 plans by the Q-table's score", TEXT),
        ("2", "Simulate the top plan: does it land?", TEXT),
        ("3", "From there, can any plan land the next jump?", TEXT),
        ("4", "Take the first plan that passes both", GOOD),
    ]
    for i, (n_, t, col) in enumerate(steps):
        y = 2.55 - i * 0.62
        ax.text(
            6.75,
            y,
            n_,
            color=LA,
            fontsize=13,
            fontweight="bold",
            va="center",
            ha="center",
        )
        ax.text(7.05, y, t, color=col, fontsize=10.5, va="center", wrap=True)
    ax.text(
        0.0,
        2.75,
        "plan A falls short · plan B lands, but leaves no way on · plan C lands and keeps a way on",
        color=MUTED,
        fontsize=9.5,
        va="center",
    )
    save(f, "lookahead-how")


def speed():
    """Slide: time per decision, median dot and slowest-5% line, one CPU thread (seed 999)."""
    d = decisions()["chain_and_decision_time"]
    rows = [  # (label, median s, p95 s, colour)
        (
            "Q-table",
            d["Q-table"]["decision_us_median"] / 1e6,
            d["Q-table"]["decision_us_p95"] / 1e6,
            TABLE,
        ),
        (
            "DQN",
            d["DQN"]["decision_us_median"] / 1e6,
            d["DQN"]["decision_us_p95"] / 1e6,
            DQN,
        ),
        (
            "2-jump lookahead",
            d["Lookahead-2"]["decision_us_median"] / 1e6,
            d["Lookahead-2"]["decision_us_p95"] / 1e6,
            LA,
        ),
    ]
    f, ax = fig(6.1, 2.9)
    ys = np.arange(len(rows))[::-1]
    ax.axvspan(0.05, 3, color=BAD, alpha=0.15, lw=0)
    ax.text(
        0.4,
        2.25,
        "slower than\none tick",
        color=BAD,
        fontsize=10.5,
        fontweight="semibold",
        ha="center",
        va="center",
    )
    for y, (_name, m, p, col) in zip(ys, rows, strict=False):
        ax.plot([m, p], [y, y], color=col, lw=2.4, solid_capstyle="round", alpha=0.75)
        ax.plot([p], [y], marker="|", ms=10, mew=2, color=col)
        ax.scatter([m], [y], s=70, color=col, zorder=3, edgecolor=CARD, lw=1.2)

        def lab(t):
            return (
                f"{t * 1e6:.0f} µs"
                if t < 1e-3
                else (f"{t * 1e3:.1f} ms" if t < 1 else f"{t:.1f} s")
            )

        if p < 0.01:
            ax.text(
                p * 1.5,
                y,
                lab(m),
                color=TEXT,
                fontsize=11,
                ha="left",
                va="center",
                fontweight="semibold",
            )
        else:
            ax.text(
                m,
                y + 0.28,
                lab(m),
                color=TEXT,
                fontsize=11,
                ha="center",
                va="bottom",
                fontweight="semibold",
            )
            ax.text(
                p,
                y + 0.28,
                lab(p),
                color=MUTED,
                fontsize=10.5,
                ha="center",
                va="bottom",
            )
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=11.5)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.spines["left"].set_visible(False)
    ax.set_xscale("log")
    ax.set_xlim(2e-5, 3)
    ax.set_ylim(-0.5, len(rows) - 0.25)
    ax.axvline(0.05, color=TEXT, lw=1.3)
    ax.set_xticks(
        [1e-4, 1e-3, 1e-2, 1e-1, 1], ["100 µs", "1 ms", "10 ms", "100 ms", "1 s"]
    )
    ax.minorticks_off()
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel(
        "time to choose one jump: dot = median, bar end = slowest 5%   ← faster is better"
    )
    save(f, "speed")


def hard_maps():
    """Slide: courses built from the 15 jump shapes the Q-table scores lowest are harder in general.
    Left: how many of the 150 plans land each jump (the jump encyclopedia; agent-independent).
    Right: the two learners' streaks on random vs hard courses (hard-maps.json)."""
    d = json.loads((EXP / "e06_hard_maps/hard-maps.json").read_text())
    shape = lambda e: (e["gap"], e["side"], e["rise"], e["length"], e["width"])  # noqa: E731
    book = {shape(e): e for e in d["encyclopedia"]}
    landable = [e["working"] for e in d["encyclopedia"] if e["working"] > 0]
    hard = [book[shape(p)]["working"] for p in d["pools"]["hard"]]
    f, (a1, a2) = plt.subplots(
        1,
        2,
        figsize=(9.0, 2.6),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.2]},
    )
    f.get_layout_engine().set(wspace=0.12)

    # Left: ways to land each jump.
    rows = [
        ("typical jump shape", statistics.mean(landable), BASE),
        ("hard-course shapes", statistics.mean(hard), LOOK),
    ]
    for y, (_n, v, col) in enumerate(rows):
        a1.barh(y, v, height=0.5, color=col)
        a1.text(
            v + 3,
            y,
            f"{v:.0f}",
            va="center",
            ha="left",
            fontsize=13,
            fontweight="bold",
            color=TEXT,
        )
    a1.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=11)
    a1.tick_params(axis="y", length=0, labelcolor=TEXT)
    a1.set_ylim(-0.6, len(rows) - 0.4)
    a1.invert_yaxis()
    a1.set_xlim(0, 150)
    a1.set_xticks([0, 50, 100, 150])
    a1.grid(axis="x")
    a1.set_axisbelow(True)
    a1.spines["left"].set_visible(False)
    a1.set_xlabel("plans (of 150) that land it   ← fewer = harder")
    caption(a1, "Ways to land each jump", y=1.04)

    # Right: the learners on random vs hard courses.
    names, cols = ["Q-table", "DQN"], [TABLE, DQN]
    pct = {
        g: {
            n: d["scores"][g][n]["chain"] / d["scores"][g][n]["jumps"] * 100
            for n in names
        }
        for g in ("random", "hard")
    }
    for y, (n, col) in enumerate(zip(names, cols, strict=True)):
        e, h = pct["random"][n], pct["hard"][n]
        a2.annotate(
            "",
            xy=(h + 1.0, y),
            xytext=(e - 1.0, y),
            arrowprops={
                "arrowstyle": "-|>",
                "color": AXIS,
                "lw": 1.8,
                "mutation_scale": 12,
            },
        )
        a2.scatter([e], [y], s=80, color=BASE, zorder=3, edgecolor=CARD, lw=1.2)
        a2.scatter([h], [y], s=90, color=col, zorder=3, edgecolor=CARD, lw=1.2)
        a2.text(
            e + 1.8,
            y - 0.3,
            f"{e:.0f}%",
            va="center",
            ha="left",
            fontsize=10.5,
            color=MUTED,
        )
        a2.text(
            h,
            y - 0.33,
            f"{h:.0f}%",
            va="center",
            ha="center",
            fontsize=12,
            color=TEXT,
            fontweight="bold",
        )
        a2.text(
            77,
            y,
            f"{h / e - 1:+.0%}",
            va="center",
            ha="left",
            fontsize=11.5,
            color=BAD,
            fontweight="semibold",
        )
    a2.set_yticks(range(len(names)), names, fontsize=11.5)
    a2.tick_params(axis="y", length=0, labelcolor=TEXT)
    a2.set_ylim(-0.7, len(names) - 0.4)
    a2.invert_yaxis()
    a2.set_xlim(25, 85)
    a2.set_xticks([25, 50, 75], ["25%", "50%", "75%"])
    a2.grid(axis="x")
    a2.set_axisbelow(True)
    a2.spines["left"].set_visible(False)
    a2.set_xlabel("streak, % of all jumps   → higher is better")
    key(a2, [("random courses", BASE), ("hard courses", TEXT)], y=1.04)
    save(f, "hard-maps")


def why_plans():
    """Explainer: why one plan per jump helps. Same jump, two ways of deciding; where the reward lands."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    f, ax = fig(9.1, 3.45)
    ax.set_xlim(0, 10)
    ax.set_ylim(0.3, 4.3)
    ax.axis("off")

    def block(x, y, w=0.9):
        ax.add_patch(
            FancyBboxPatch(
                (x, y - 0.34), w, 0.34, boxstyle="square,pad=0", fc="#2A2A31", ec="none"
            )
        )

    def arc(x0, x1, y0, y1, col):
        """Jump from the take-off edge (x0, y0) to the landing block's top (x1, y1)."""
        t = np.linspace(0, 1, 40)
        ax.plot(
            x0 + (x1 - x0) * t,
            y0 + (y1 - y0) * t + 0.6 * np.sin(np.pi * t),
            color=col,
            lw=1.6,
            ls=(0, (2, 2)),
        )

    # Row 1: buttons every 2 ticks
    y1 = 3.0
    ax.text(
        0.0,
        y1 + 1.0,
        "BEFORE  ·  a button every 2 ticks",
        color=MUTED,
        fontsize=10.5,
        fontweight="bold",
    )
    block(0.0, y1, 5.3)
    block(6.6, y1 - 0.2)
    for i in range(18):
        x = 0.15 + i * 0.28
        ax.add_patch(
            FancyBboxPatch(
                (x, y1 + 0.08),
                0.2,
                0.2,
                boxstyle="round,pad=0,rounding_size=0.04",
                fc=BASE,
                ec="none",
            )
        )
    arc(5.3, 7.05, y1, y1 - 0.2, MUTED)
    ax.text(
        7.7, y1 + 0.12, "±100", color=TEXT, fontsize=15, fontweight="bold", va="center"
    )
    ax.add_patch(
        FancyArrowPatch(
            (7.6, y1 + 0.42),
            (2.7, y1 + 0.42),
            connectionstyle="arc3,rad=0.28",
            arrowstyle="-|>",
            mutation_scale=12,
            color=BAD,
            lw=1.4,
        )
    )
    ax.text(
        8.45,
        y1 + 0.12,
        "~20 presses share it:\nwhich one was wrong?",
        color=BAD,
        fontsize=10.5,
        va="center",
        fontweight="semibold",
        linespacing=1.25,
    )

    # Row 2: one plan per jump
    y2 = 0.95
    ax.text(
        0.0,
        y2 + 1.0,
        "AFTER  ·  one plan per jump",
        color=MUTED,
        fontsize=10.5,
        fontweight="bold",
    )
    block(0.0, y2, 5.3)
    block(6.6, y2 - 0.2)
    ax.add_patch(
        FancyBboxPatch(
            (0.15, y2 + 0.06),
            4.95,
            0.3,
            boxstyle="round,pad=0,rounding_size=0.06",
            fc=CYAN,
            ec="none",
        )
    )
    ax.text(
        2.62,
        y2 + 0.21,
        "run-up 1.6  ·  sprint  ·  jump at the edge  ·  brake",
        color="#001014",
        fontsize=10,
        ha="center",
        va="center",
        fontweight="bold",
    )
    arc(5.3, 7.05, y2, y2 - 0.2, CYAN)
    ax.text(
        7.7, y2 + 0.12, "±100", color=TEXT, fontsize=15, fontweight="bold", va="center"
    )
    ax.add_patch(
        FancyArrowPatch(
            (7.6, y2 + 0.42),
            (4.6, y2 + 0.42),
            connectionstyle="arc3,rad=0.25",
            arrowstyle="-|>",
            mutation_scale=12,
            color=GOOD,
            lw=1.4,
        )
    )
    ax.text(
        8.45,
        y2 + 0.12,
        "lands on the one\nchoice that caused it",
        color=GOOD,
        fontsize=10.5,
        va="center",
        fontweight="semibold",
        linespacing=1.25,
    )
    save(f, "why-plans")


def transfer():
    """Slide: share of landable jumps landed on shapes never practised, per learner (transfer.json, seed 999)."""
    d = json.loads((DATA / "transfer.json").read_text())["seeds"]["999"]
    groups = [
        ("gap3", "3-block gaps", "between practised gaps"),
        ("drop3", "3-block drops", "between practised drops"),
        ("up1", "1-block climbs", "beyond anything practised"),
    ]
    learners = [("table-base", "Q-table", TABLE), ("dqn", "DQN", DQN)]
    f, ax = fig(9.1, 3.55)
    w = 0.24
    for gi, (g, _name, _sub) in enumerate(groups):
        G = d[g]
        rnd = (
            next(
                v["random_plan_expectation"] for v in G.values() if isinstance(v, dict)
            )
            * 100
        )
        ax.plot(
            [gi - 0.42, gi + 0.42],
            [rnd, rnd],
            color=TEXT,
            lw=1.3,
            ls=(0, (2, 2)),
            zorder=4,
        )
        if gi == 2:
            ax.text(
                gi + 0.46,
                rnd,
                "random\nplan",
                color=TEXT,
                fontsize=9.5,
                va="center",
                ha="left",
                zorder=4,
            )
        for li, (lk, _label, col) in enumerate(learners):
            if lk not in G:
                continue
            v = G[lk]["held_out_trained"]["held_out_shapes"]["landed_of_landable"] * 100
            x = gi + (li - 0.5) * (w + 0.03)
            ax.bar(x, v, w, color=col, zorder=2)
            ax.text(
                x,
                v + 2,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=12,
                color=TEXT,
                fontweight="bold",
            )
            if (
                lk == "dqn" and g == "up1"
            ):  # the copy DQN's selection check kept vs its last copy
                last = (
                    d[g]["dqn-final"]["held_out_trained"]["held_out_shapes"][
                        "landed_of_landable"
                    ]
                    * 100
                )
                ax.plot(
                    [x - w / 2, x + w / 2],
                    [last, last],
                    color=BG,
                    lw=2,
                    ls=(0, (2, 1.5)),
                    zorder=3,
                )
                ax.text(
                    x + w / 2 + 0.03,
                    last,
                    f"last copy\n{last:.0f}",
                    color=MUTED,
                    fontsize=9,
                    va="center",
                    ha="left",
                )
    ax.axhline(100, color=GOOD, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks(
        range(len(groups)), [f"{n}\n{s_}" for _, n, s_ in groups], fontsize=11
    )
    ax.tick_params(axis="x", length=0, labelcolor=TEXT)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_xlim(-0.55, 2.95)
    caption(
        ax,
        "% of landable never-practised jumps landed   ↑ higher is better      green line: after practising them, 98–100%",
        y=1.09,
    )
    key(ax, [(lab, c) for _, lab, c in learners], y=1.02)
    look(
        ax,
        "the table falls\ntoward random",
        (2 - (w + 0.03) / 2 - w / 2 - 0.02, 30),
        (1.45, 87),
        curve=0.3,
    )
    save(f, "transfer")


def background():
    """OLED backdrop: pure black."""
    Image.new("RGB", (1600, 900), (0, 0, 0)).save(OUT / "bg.png")


def title_frame():
    """Title backdrop: a live gameplay frame with the HUD cropped out, darkened on the left for text."""
    im = Image.open(OUT / "live-final.png").convert(
        "RGB"
    )  # 1280 x 720; HUD at top (y < 110), progress bar and pit edge below y = 645
    im = im.crop((60, 112, 60 + 939, 112 + 528)).resize((1600, 900), Image.LANCZOS)
    a = np.asarray(im).astype(float) / 255
    xx = np.linspace(0, 1, 1600)[None, :, None]
    shade = np.clip(
        1.15 - 1.25 * xx, 0.25, 0.92
    )  # strong on the left, light on the right
    bg = np.zeros(3)[None, None, :]
    out = a * (1 - shade) + bg * shade
    Image.fromarray((out * 255).astype(np.uint8)).save(OUT / "title.png")


def gif_frames(name, start):
    im = Image.open(OUT / name)
    for i in range(start, im.n_frames):
        im.seek(i)
        yield im.convert("RGB"), im.info.get("duration", 100)


def save_gif(frames, name):
    imgs, durs = zip(*frames, strict=False)
    pal = [f.quantize(colors=255, method=Image.Quantize.MEDIANCUT) for f in imgs]
    pal[0].save(
        OUT / name,
        save_all=True,
        append_images=pal[1:],
        duration=list(durs),
        loop=0,
        disposal=1,
    )


def live_gifs():
    """Drop the first frames, which show Minecraft's 'Chat messages can't be verified' box.
    live-60k (task slide) is also zoomed on the course, with the Jump n/28 counter pasted back."""
    COUNTER = (594, 13, 705, 46)  # 'Jump n / 28' box in the 720 x 405 recording
    save_gif(gif_frames("live-final.gif", 3), "live-final-clean.gif")
    out = []
    for f, d in gif_frames("live-60k.gif", 10):
        z = f.crop(
            (68, 71, 608, 375)
        )  # 540 x 304, left at native resolution to keep the GIF small
        c = f.crop(COUNTER)
        c = c.resize((c.width * 4 // 5, c.height * 4 // 5), Image.LANCZOS)
        z.paste(c, (540 - c.width - 10, 10))
        out.append((z, d))
    save_gif(out, "live-60k-zoom.gif")


if __name__ == "__main__":
    for fn in (
        why_plans,
        transfer,
        plans_result,
        learning_curve,
        ceiling,
        choices,
        table_cells,
        lookahead_how,
        speed,
        hard_maps,
        background,
        title_frame,
        live_gifs,
    ):
        fn()
        print("drew", fn.__name__)
