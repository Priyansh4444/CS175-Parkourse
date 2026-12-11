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
# One colour per agent across every chart: Q-table cyan, DQN violet.
# Every mark also carries a text label.
TABLE, DQN, LA = CYAN, VIOLET, PINK
PPO_C = PINK  # PPO; amber stays for call-outs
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
    """Slide: one plan per jump vs buttons every 2 ticks, streaks per map (plans-vs-buttons.json)."""
    f, ax = fig(6.0, 3.55)
    maps = ["Map 1\n(validation)", "Map 2\n(test, unseen)", "Map 3\n(test, unseen)"]
    d = json.loads((DATA / "plans-vs-buttons.json").read_text())
    before, after = d["buttons_pct"], d["plans_pct"]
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

    dx, dy = line(["dqn-17", "dqn-43"], VIOLET, "DQN")
    px, py = line(["ppo-17", "ppo-43"], PPO_C, "PPO")
    tx, ty = line(["table-17", "table-43"], CYAN, "Q-table")
    # plateaus: mean of the last 3 checks of the 2-seed mean
    dq, tb = statistics.mean(dy[-3:]), statistics.mean(ty[-3:])
    target = 640
    first = lambda xs, ys: next(x for x, y in zip(xs, ys, strict=True) if y >= target)  # noqa: E731
    ratio = round(first(tx, ty) / first(dx, dy) / 10) * 10
    ax.set_xscale("log")
    ax.set_xlim(2e4, 8e6)
    # DQN and PPO end close together: put the higher label above, the other below.
    up = 9 if py[-1] >= dy[-1] else -9
    ax.text(
        px[-1] * 1.18,
        py[-1] + up,
        "PPO",
        color=TEXT,
        fontsize=12.5,
        fontweight="semibold",
        va="center",
    )
    ax.text(
        dx[-1] * 1.18,
        dy[-1] - up,
        "DQN",
        color=TEXT,
        fontsize=12.5,
        fontweight="semibold",
        va="center",
    )
    ax.text(
        tx[-1] * 1.12,
        ty[-1] - 14,
        "Q-table",
        color=TEXT,
        fontsize=12.5,
        fontweight="semibold",
        va="center",
    )
    ax.set_ylim(520, 760)
    ax.set_xticks([25e3, 1e5, 1e6, 3.4e6], ["25k", "100k", "1M", "3.4M"])
    ax.minorticks_off()
    ax.set_yticks([550, 600, 650, 700, 750])
    ax.grid(axis="y")
    ax.set_xlabel("jumps of practice (log scale)")
    caption(ax, "streak on 150 held-out courses (max 1,198)   ↑ higher is better")
    ax.hlines(dq, 2.5e5, 7e5, color=VIOLET, lw=1, ls=(0, (3, 3)))
    ax.hlines(tb, 2.2e6, 3.6e6, color=CYAN, lw=1, ls=(0, (3, 3)))
    ax.hlines(
        dq, 1.1e6, 3.9e6, color=VIOLET, lw=0.8, ls=(0, (1, 3))
    )  # starts after the labels
    ax.annotate(
        "",
        xy=(3.9e6, tb),
        xytext=(3.9e6, dq),
        arrowprops={"arrowstyle": "<->", "color": LOOK, "lw": 1.3},
    )
    ax.text(
        4.3e6,
        (dq + tb) / 2,
        f"~{round(dq - tb, -1):.0f}\nlower",
        color=LOOK,
        fontsize=11,
        fontweight="semibold",
        va="center",
    )
    ax.annotate(
        "",
        xy=(first(tx, ty), target),
        xytext=(first(dx, dy), target),
        arrowprops={"arrowstyle": "<->", "color": LOOK, "lw": 1.3},
    )
    ax.text(
        1.05e5,
        target - 9,
        f"~{ratio}× less practice to reach {target}",
        color=LOOK,
        fontsize=11,
        fontweight="semibold",
        ha="center",
        va="top",
    )
    save(f, "learning-curve")


def choices():
    """Slide sl_11: share of right choices on decisions where some plan lands (landable-choices.json).
    Impossible jumps and bad set-ups are skipped."""
    d = json.loads((DATA / "landable-choices.json").read_text())
    ceiling = d["row_ceiling_pct"]
    decisions = d["DQN"]["counts"]["landable decisions"]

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
    ]
    if "PPO" in d:
        rows.append(("PPO", pct("PPO"), d["PPO"]["counts"]["wrong"], PPO_C))
    top = len(rows) - 0.1
    f, ax = fig(6.1, 2.9)
    ys = np.arange(len(rows))[::-1]
    ax.axvline(ceiling, color=TEXT, ls=(0, (4, 3)), lw=1.2)
    ax.text(
        ceiling - 0.15,
        top - 0.3,
        f"a table with the best\nplan in every row: {ceiling:.1f}%",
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
    ax.set_ylim(-0.5, top)
    ax.set_xticks(
        [90, 92, 94, 96, 98, 100], ["90%", "92%", "94%", "96%", "98%", "100%"]
    )
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel(
        f"right plan picked, on ~{round(decisions, -1):,} jumps some plan can land   → higher is better"
    )
    save(f, "choices")


def table_cells():
    """Slide sl_12: (row, plan) cells in the rows the table reached, and how many were ever tried, as a 10 x 10 waffle."""
    d = json.loads((DATA / "table-cells.json").read_text())
    f, ax = fig(4.6, 3.6)
    n = round(d["cells_tried"] / d["cells"] * 100)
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
        0.75,
        11.45,
        f"tried at least once ({d['cells_tried'] / 1000:.0f}k)",
        color=TEXT,
        fontsize=10.5,
        va="bottom",
    )
    ax.text(0, 12.25, "■", color="#3A3A44", fontsize=12, va="bottom")
    ax.text(
        0.75,
        12.25,
        f"never tried ({(d['cells'] - d['cells_tried']) / 1000:.0f}k)",
        color=TEXT,
        fontsize=10.5,
        va="bottom",
    )
    ax.set_ylim(-0.1, 13.2)
    save(f, "table-cells")


def hard_maps():
    """Slide: courses built from the 15 jump shapes the Q-table scores lowest are harder in general.
    Left: how many of the 150 plans land each jump (the jump encyclopedia; agent-independent).
    Right: the three learners' streaks on random vs hard courses (hard-maps*.json)."""
    d = json.loads((DATA / "hard-maps.json").read_text())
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
        ("average jump", statistics.mean(landable), BASE),
        ("the table's 15 lowest", statistics.mean(hard), LOOK),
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
    a1.set_xlabel("fewer plans that work = harder jump")
    caption(a1, "Of 150 plans, how many land the jump", y=1.04)

    # Right: the learners on random vs hard courses (DQN and PPO: mean of seeds 17 and 43).
    names, cols = ["Q-table", "DQN", "PPO"], [TABLE, DQN, PPO_C]
    runs = [d, json.loads((DATA / "hard-maps-seed43.json").read_text())]
    # Fair baseline: random practice-mix courses of landable shapes only, like the hard pool.
    base = "landable"
    pct = {
        g: {
            n: statistics.mean(
                r["scores"][g][n]["chain"] / r["scores"][g][n]["jumps"] * 100
                for r in runs
            )
            for n in names
        }
        for g in (base, "hard")
    }
    for y, (n, col) in enumerate(zip(names, cols, strict=True)):
        e, h = pct[base][n], pct["hard"][n]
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
            e,
            y - 0.36,
            f"{e:.0f}%",
            va="center",
            ha="center",
            fontsize=10.5,
            color=MUTED,
        )
        a2.text(
            h,
            y - 0.36,
            f"{h:.0f}%",
            va="center",
            ha="center",
            fontsize=12,
            color=TEXT,
            fontweight="bold",
        )
        a2.text(
            93,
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
    a2.set_xlim(25, 103)
    a2.set_xticks([25, 50, 75, 100], ["25%", "50%", "75%", "100%"])
    a2.grid(axis="x")
    a2.set_axisbelow(True)
    a2.spines["left"].set_visible(False)
    a2.set_xlabel("streak, % of all jumps   → higher is better")
    key(
        a2,
        [
            (
                "random landable courses",
                BASE,
            ),
            ("hard courses", TEXT),
        ],
        y=1.04,
    )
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
        ("flat", "same height,\nany gap", "between ±1 block"),
        ("flat4", "4-block gaps,\nsame height", "longest flat gap"),
        ("gap3", "3-block gaps", "between 2 and 4"),
        ("gap4", "4-block gaps", "between 3 and 5"),
        ("drop3", "3-block drops", "between 2 and 4"),
        ("up1", "1-block climbs", "beyond practice"),
    ]
    learners = [("table-count", "Q-table", TABLE), ("dqn", "DQN", DQN)]
    f, ax = fig(9.1, 3.6)
    w = 0.33
    ticks = 0
    for gi, (g, _name, _sub) in enumerate(groups):
        G = d[g]
        rnd = G["dqn"]["random_plan_expectation"] * 100
        ax.plot(  # a random plan: the no-learning floor, in the "bad" ink
            [gi - 0.42, gi + 0.42],
            [rnd, rnd],
            color=BAD,
            lw=2.6,
            ls=(0, (3, 1.5)),
            solid_capstyle="butt",
            zorder=4,
        )
        for li, (lk, _label, col) in enumerate(learners):
            v = G[lk]["held_out_trained"]["held_out_shapes"]["landed_of_landable"] * 100
            x = gi + (li - 0.5) * (w + 0.03)
            ax.bar(x, v, w, color=col, zorder=2)
            if lk == "table-count":  # the same table when it did practise these jumps
                ctrl = G[lk]["control"]["held_out_shapes"]["landed_of_landable"] * 100
                ax.bar(x, ctrl, w, color=col, alpha=0.3, lw=0, zorder=1.5)  # faded
            inside = 85 <= v < 99.5  # keep the label off the 100% line
            ax.text(
                x,
                v - 3 if inside else max(v, rnd + 1 if abs(v - rnd) < 6 else v) + 2,
                f"{v:.0f}",
                ha="center",
                va="top" if inside else "bottom",
                zorder=5,
                fontsize=11.5,
                color=TEXT,
                fontweight="bold",
            )
            if lk == "dqn":  # DQN's last copy, where it differs from the kept one
                last = (
                    G["dqn-final"]["held_out_trained"]["held_out_shapes"][
                        "landed_of_landable"
                    ]
                    * 100
                )
                if abs(last - v) >= 5:
                    ticks += 1
                    ax.plot(
                        [x + w / 2 + 0.03, x + w / 2 + 0.13],
                        [last, last],
                        color=LOOK,
                        lw=2.5,
                        zorder=3,
                    )
                    ax.text(
                        x + w / 2 + 0.15,
                        last,
                        f"{last:.0f}",
                        color=LOOK,
                        fontsize=9,
                        va="center",
                        ha="left",
                    )
    ax.axvline(1.5, color=MUTED, lw=0.8, zorder=1)
    ax.text(
        0.5,
        121,
        "SAME HEIGHT",
        ha="center",
        color=MUTED,
        fontsize=9.5,
        fontweight="bold",
    )
    ax.text(
        3.5,
        121,
        "OTHER HEIGHTS",
        ha="center",
        color=MUTED,
        fontsize=9.5,
        fontweight="bold",
    )
    ax.set_xticks(
        range(len(groups)), [f"{n}\n{s_}" for _, n, s_ in groups], fontsize=9.5
    )
    ax.tick_params(axis="x", length=0, labelcolor=TEXT)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_xlim(-0.55, 5.95)
    caption(
        ax,
        "% of landable never-practised jumps landed   ↑ higher is better"
        + ("      amber tick: DQN's last copy" if ticks else ""),
        y=1.09,
    )
    key(ax, [(lab, c) for _, lab, c in learners], y=1.02)
    ax.text(
        1.0,
        1.1,
        "faded bar: the Q-table when it did practise them",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.5,
        color=MUTED,
    )
    ax.text(
        1.0,
        1.035,
        "red dashes: a random plan, no learning",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        color=BAD,
        fontweight="bold",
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
        choices,
        table_cells,
        hard_maps,
        background,
        title_frame,
        live_gifs,
    ):
        fn()
        print("drew", fn.__name__)
