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
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXP = ROOT / "experiments"
DATA = HERE / "data"
OUT = HERE / "img"
OUT.mkdir(exist_ok=True)
for f in [*(HERE / "fonts").glob("*.ttf"), *(Path.home() / ".local/share/fonts/google").glob("GoogleSans-*.ttf")]:
    font_manager.fontManager.addfont(str(f))

# Deck tokens. Text inks for all words; series hues only on marks.
BG, CARD, LINE = "#000000", "#0D0D0F", "#1C1C21"
TEXT, MUTED, AXIS = "#F5F5F7", "#9A9AA3", "#3A3A42"
# Categorical series, validated on the dark surface (validate_palette.js --mode dark --pairs all):
CYAN, VIOLET, PINK = "#08AFCB", "#8B5CF6", "#F06292"
# One colour per agent across every chart: Q-table cyan, trees light grey, DQN violet,
# learned lookahead orange, simulator planners pink. Every mark also carries a text label.
TABLE, TREES, DQN, LLA, PLAN = CYAN, "#D4D4D8", VIOLET, "#FB923C", PINK
BASE = "#4A5568"  # neutral baseline ("before", out of reach)
GOOD, BAD, LOOK = "#34D399", "#F87171", "#FBBF24"  # status inks; amber marks the one thing to look at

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
    ax.text(x, y, text, transform=ax.transAxes, color=MUTED, fontsize=10, ha="left", va="bottom")


def look(ax, text, xy, xytext, ha="left", curve=0.0, va="center", coords="data"):
    """Amber arrow plus a 3-6 word label: the one thing to look at."""
    ax.annotate(
        text, xy=xy, xytext=xytext, textcoords=coords, color=LOOK, fontsize=11, ha=ha, va=va,
        fontweight="semibold", linespacing=1.2,
        arrowprops={"arrowstyle": "-|>", "color": LOOK, "lw": 1.4, "shrinkA": 4, "shrinkB": 4,
                    "connectionstyle": f"arc3,rad={curve}", "mutation_scale": 13},
    )


def key(ax, items, x=0.0, y=1.03):
    """One-row legend: coloured square + text-ink label, left to right."""
    f_ = ax.figure
    f_.canvas.draw()
    r = f_.canvas.get_renderer()
    pos = x
    for name, col in items:
        sq = ax.text(pos, y, "■", transform=ax.transAxes, ha="left", va="bottom", fontsize=12, color=col)
        sb = sq.get_window_extent(r).transformed(ax.transAxes.inverted())
        lab = ax.text(sb.x1 + 0.008, y, name, transform=ax.transAxes, ha="left", va="bottom", fontsize=10.5, color=TEXT)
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
    for x, b, a, al in zip(xs, before, after, alpha):
        ax.bar(x - w / 2 - 0.02, b, w, color=BASE, alpha=al)
        ax.bar(x + w / 2 + 0.02, a, w, color=CYAN, alpha=al)
    for x, b, a in zip(xs, before, after):
        ax.text(x - w / 2 - 0.02, b + 2, f"{b}%", ha="center", color=MUTED, fontsize=11)
        ax.text(x + w / 2 + 0.02, a + 2, f"{a}%", ha="center", color=TEXT, fontsize=13, fontweight="bold")
    ax.set_xticks(xs, maps, color=TEXT)
    ax.tick_params(axis="x", length=0, pad=6, labelcolor=TEXT)
    bare(ax, y=False)
    ax.set_ylim(0, 100)
    key(ax, [("buttons every 2 ticks", BASE), ("one plan per jump", CYAN)], y=1.0)
    caption(ax, "streak: % of the most possible   ↑ higher is better", y=1.09)
    look(ax, "unseen maps: about 2×", (1 + w / 2 + 0.02, 44), (1.25, 72), curve=0.25)
    ax.annotate("", xy=(2 + w / 2 + 0.02, 23), xytext=(1.6, 68),
                arrowprops={"arrowstyle": "-|>", "color": LOOK, "lw": 1.4, "shrinkA": 4, "shrinkB": 4,
                            "connectionstyle": "arc3,rad=-0.2", "mutation_scale": 13})
    save(f, "plans-result")


def learning_curve():
    """Slide: held-out chain score vs practice, mean of 2 seeds each."""
    f, ax = fig(9.0, 3.45)
    c = curves()

    def line(names, color, label):
        rows = [c[n] for n in names]
        n = min(len(r) for r in rows)
        xs = [statistics.mean(r[i][0] for r in rows) for i in range(n)]
        ys = [statistics.mean(r[i][1] for r in rows) for i in range(n)]
        ax.plot(xs, ys, color=color, lw=2.4, marker="o", ms=5, markeredgecolor=CARD, markeredgewidth=1)
        return xs, ys

    dx, dy = line(["dqn-curve-17", "dqn-curve-43"], VIOLET, "DQN")
    tx, ty = line(["count-own-1.2m", "count-own-1.2m-43"], CYAN, "Q-table")
    ax.set_xscale("log")
    ax.set_xlim(2e4, 8e6)
    ax.text(dx[-1] * 1.18, dy[-1], "DQN", color=TEXT, fontsize=12.5, fontweight="semibold", va="center")
    ax.text(2.2e6, 637, "Q-table", color=TEXT, fontsize=12.5, fontweight="semibold", va="center")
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
    ax.annotate("", xy=(3.9e6, 680), xytext=(3.9e6, 711), arrowprops={"arrowstyle": "<->", "color": LOOK, "lw": 1.3})
    ax.hlines(711, 7e5, 3.9e6, color=VIOLET, lw=0.8, ls=(0, (1, 3)))
    ax.text(4.3e6, 695.5, "~30\nlower", color=LOOK, fontsize=11, fontweight="semibold", va="center")
    ax.annotate("", xy=(1.0e6, 640), xytext=(5.2e4, 640), arrowprops={"arrowstyle": "<->", "color": LOOK, "lw": 1.3})
    ax.text(2.3e5, 616, "~20× less practice to reach 640", color=LOOK, fontsize=11, fontweight="semibold",
            ha="center", va="top")
    save(f, "learning-curve")


def ceiling():
    """Slide: every agent vs the search ceiling, held-out seed 999."""
    f, ax = fig(9.0, 3.55)
    rows = [  # (label, score, colour)
        ("Q-table imitating the planner (DAgger)", 676, TABLE),  # decisions.json dagger, table student, final round
        ("Q-table", 680, TABLE),  # parallel 1.2M, step 1/visits, last 3 checks, seeds 17/43: 681/678
        ("DQN", 711, DQN),  # 710/712
        ("Trees (fitted Q)", 733, TREES),  # 732/734
        ("1-jump lookahead (uses simulator)", 821, PINK),
        ("2-jump lookahead (uses simulator)", 907, PINK),
    ]
    ys = np.arange(len(rows))
    ax.barh(ys, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
    for y, (name, v, col) in zip(ys, rows):
        ax.text(v - 14, y, f"{v}", va="center", ha="right", color=BG, fontsize=11.5, fontweight="bold")
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=11)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.axvline(911, color=TEXT, ls=(0, (4, 3)), lw=1.2)
    ax.text(928, len(rows) - 0.45, "best possible\n≥ 911 (search)", ha="left", va="center", fontsize=10.5, color=TEXT)
    ax.set_xlim(0, 1199)
    ax.set_ylim(-0.55, len(rows) - 0.4)
    ax.set_xticks([0, 300, 600, 900, 1199], ["0", "300", "600", "900", "1,199"])
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("streak on 150 held-out courses   ↑ higher is better")
    key(ax, [("Q-table", TABLE), ("DQN", DQN), ("trees", TREES), ("planners (use the simulator)", PLAN)], y=1.02)
    look(ax, "learners: at most\n~80% of search", (745, 3), (960, 2.0), curve=0.25)
    save(f, "ceiling")


def waterfall():
    """Slide: where the trees' missed jumps go. Search ceiling is a lower bound, so learner
    mistakes are >= 911 - 733 = 178, and up to 178 + 65 if every timed-out jump is landable."""
    f, ax = fig(9.0, 3.4)
    trees = 733
    steps = [
        ("All jumps", 1199, None, BASE, None),
        ("Behind an\nunlandable jump", -223, "need new moves", "#64748B", None),
        ("Search\ntimed out", -65, "unknown", BASE, "//"),
        ("Learner\nmistakes", -(911 - trees), "−178 or more", BAD, None),
        ("Trees\n(fitted Q)", trees, None, CYAN, None),
    ]
    top = 1199
    for i, (name, v, tag, col, hatch) in enumerate(steps):
        if v > 0:
            ax.bar(i, v, 0.6, color=col)
            ax.text(i, v + 25, f"{v:,}", ha="center", fontsize=13, fontweight="bold", color=TEXT)
        else:
            ax.bar(i, -v, 0.6, bottom=top + v, color="none" if hatch else col, edgecolor=col if hatch else None,
                   hatch=hatch, lw=1.2)
            lab = tag if tag.startswith("−1") else f"−{-v}"
            ax.text(i, top + 25, lab, ha="center", fontsize=13, fontweight="bold", color=TEXT)
            if not tag.startswith("−1"):
                ax.text(i, top + v - 30, tag, ha="center", fontsize=10, color=MUTED, va="top")
            top += v
        if i < len(steps) - 1:
            ax.plot([i + 0.3, i + 0.7], [top, top], color=AXIS, lw=1, ls=(0, (2, 2)))
    ax.set_xticks(range(5), [s[0] for s in steps], fontsize=10.5)
    ax.tick_params(axis="x", length=0, labelcolor=TEXT, pad=6)
    bare(ax, y=False)
    ax.set_ylim(0, 1330)
    ax.set_xlim(-0.5, 4.5)
    ax.spines["bottom"].set_bounds(-0.45, 4.45)
    caption(ax, "streak on 150 held-out courses (max 1,199)   ↑ higher is better   red = what better learning can win back")
    look(ax, "up to 243 if the\nunknowns are landable", (2.68, 760), (1.9, 420), ha="center", curve=-0.2)
    save(f, "waterfall")


def table_fill():
    """Slide: same 60k practice runs, three learners (README section 9, mean of seeds 17/43)."""
    f, ax = fig(5.0, 3.5)
    rows = [("Q-table\n(60k runs)", 591, TABLE), ("Trees on the\ntable's rows", 695, TREES), ("Trees on\nraw inputs", 733, TREES)]
    xs = np.arange(3)
    ax.bar(xs, [r[1] for r in rows], 0.58, color=[r[2] for r in rows])
    for x, (_, v, _) in zip(xs, rows):
        ax.text(x, v + 18, f"{v}", ha="center", fontsize=13, fontweight="bold", color=TEXT)
    for x, d in ((1, 695 - 591), (2, 733 - 695)):
        ax.text(x, 470, f"+{d}", ha="center", fontsize=12, fontweight="bold", color=BG)
    ax.set_xticks(xs, [r[0] for r in rows], fontsize=10.5)
    ax.tick_params(axis="x", length=0, labelcolor=TEXT, pad=6)
    bare(ax, y=False)
    ax.set_ylim(0, 860)
    caption(ax, "streak, same 60k practice runs   ↑ higher is better")
    look(ax, "sharing between rows", (0.69, 600), (-0.35, 800), curve=-0.25)
    save(f, "table-fill")


def lookahead():
    """Slide sl_t2: fresh courses (seed 5151, scored once), lookahead_learned.json."""
    f, ax = fig(9.0, 3.5)
    a = json.loads((DATA / "lookahead-learned.json").read_text())["seed_5151"]["agents"]
    rows = [("Q-table", a["Q-table"]["chain"], TABLE), ("DQN", a["DQN"]["chain"], DQN), ("Trees", a["Trees"]["chain"], TREES),
            ("Learned\nlookahead", a["Hindsight: split"]["chain"], LLA), ("1-jump\nlookahead", a["Lookahead-1"]["chain"], PINK),
            ("2-jump\nlookahead", a["Lookahead-2"]["chain"], PINK)]
    assert [r[1] for r in rows] == [734, 754, 824, 846, 920, 1014]
    xs = np.arange(len(rows))
    ax.bar(xs, [r[1] for r in rows], 0.6, color=[r[2] for r in rows])
    for x, (_, v, _) in zip(xs, rows):
        ax.text(x, v - 22, f"{v:,}", ha="center", va="top", fontsize=12, fontweight="bold", color=BG)
    ax.axhline(1020, color=TEXT, ls=(0, (4, 3)), lw=1.2)
    ax.text(5.45, 1045, "best possible ≥ 1,020 (search)", fontsize=10.5, color=TEXT, va="bottom", ha="right")
    ax.set_xticks(xs, [r[0] for r in rows], fontsize=10.5)
    ax.tick_params(axis="x", length=0, labelcolor=TEXT, pad=6)
    ax.set_ylim(0, 1200)
    ax.set_yticks([0, 300, 600, 900, 1200], ["0", "300", "600", "900", "1,200"])
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    key(ax, [("learned lookahead (no simulator)", LLA), ("planners (use the simulator)", PLAN)], y=1.09)
    caption(ax, "streak on a NEW set of 150 courses (max 1,200)   ↑ higher is better", y=1.02)
    look(ax, "+22 ≈ the 18-point gap between\ntwo tree training seeds", (2.5, 860), (1.0, 905), ha="center", curve=-0.25)
    ax.plot([2, 3], [824, 846], color=LOOK, lw=1.4, ls=(0, (2, 2)))
    save(f, "lookahead")


def speed():
    """Slide: time per decision, median dot and slowest-5% line, one CPU thread (seed 999)."""
    d = decisions()["chain_and_decision_time"]
    new = json.loads((DATA / "lookahead-learned.json").read_text())["seed_999"]["new"]
    rows = [  # (label, median s, p95 s or None, colour)
        ("Q-table", d["Q-table"]["decision_us_median"] / 1e6, d["Q-table"]["decision_us_p95"] / 1e6, TABLE),
        ("Q-table copying the planner", 23.4e-6, None, TABLE),  # dagger final round median
        ("DQN", d["DQN"]["decision_us_median"] / 1e6, d["DQN"]["decision_us_p95"] / 1e6, DQN),
        # trees timed single-threaded (decisions.json used n_jobs=4, which adds overhead)
        ("Trees", new["Trees (same data)"]["decision_us_median"] / 1e6, new["Trees (same data)"]["decision_us_p95"] / 1e6, TREES),
        ("Learned lookahead", new["Hindsight: split"]["decision_us_median"] / 1e6, new["Hindsight: split"]["decision_us_p95"] / 1e6, LLA),
        ("1-jump lookahead", d["Lookahead-1"]["decision_us_median"] / 1e6, d["Lookahead-1"]["decision_us_p95"] / 1e6, PINK),
        ("2-jump lookahead", d["Lookahead-2"]["decision_us_median"] / 1e6, d["Lookahead-2"]["decision_us_p95"] / 1e6, PINK),
    ]
    f, ax = fig(6.1, 3.55)
    ys = np.arange(len(rows))[::-1]
    ax.axvspan(0.05, 3, color=BAD, alpha=0.15, lw=0)
    ax.text(0.45, -0.45, "too slow", color=BAD, fontsize=10.5, fontweight="semibold", ha="center", va="center")
    for y, (name, m, p, col) in zip(ys, rows):
        if p:
            ax.plot([m, p], [y, y], color=col, lw=2.2, solid_capstyle="round", alpha=0.75)
            ax.plot([p], [y], marker="|", ms=9, mew=2, color=col)
        ax.scatter([m], [y], s=60, color=col, zorder=3, edgecolor=CARD, lw=1.2)
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=10.5)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.spines["left"].set_visible(False)
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 3)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.axvline(0.05, color=TEXT, lw=1.3)
    ax.text(0.058, len(rows) - 0.55, "one game tick\n(50 ms)", fontsize=10, color=TEXT, va="top")
    ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1], ["10 µs", "100 µs", "1 ms", "10 ms", "100 ms", "1 s"])
    ax.minorticks_off()
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel("time to choose one jump: dot = median, line = slowest 5%   ← faster is better")
    look(ax, "planners'\nslow tail", (0.6, 1.2), (0.42, 3.0), ha="center", curve=0.15)
    ax.annotate("", xy=(1.25, 0.2), xytext=(0.6, 2.75), arrowprops={"arrowstyle": "-|>", "color": LOOK, "lw": 1.4,
                "shrinkA": 8, "shrinkB": 4, "connectionstyle": "arc3,rad=-0.15", "mutation_scale": 13})
    save(f, "speed")


def hard_maps():
    """Slide: random vs hard courses (hard = built from the 15 jump shapes the table rates lowest), hard-maps.json."""
    f, ax = fig(9.0, 3.1)
    d = json.loads((EXP / "e06_hard_maps/hard-maps.json").read_text())["scores"]
    names = ["Q-table", "DQN", "Trees"]
    pct = {g: {n: d[g][n]["chain"] / d[g][n]["jumps"] * 100 for n in names} for g in ("random", "hard")}
    for y, n in enumerate(names):
        e, h = pct["random"][n], pct["hard"][n]
        ax.annotate("", xy=(h + 1.0, y), xytext=(e - 1.0, y),
                    arrowprops={"arrowstyle": "-|>", "color": AXIS, "lw": 1.8, "mutation_scale": 12})
        ax.scatter([e], [y], s=80, color=BASE, zorder=3, edgecolor=CARD, lw=1.2)
        ax.scatter([h], [y], s=80, color=TEXT, zorder=3, edgecolor=CARD, lw=1.2)
        ax.text(e + 1.8, y, f"{e:.0f}%", va="center", fontsize=11, color=MUTED)
        ax.text(h - 1.8, y, f"{h:.0f}%", va="center", ha="right", fontsize=12, color=TEXT, fontweight="bold")
        ax.text(81, y, f"−{1 - h / e:.0%}", va="center", ha="left", fontsize=11.5, color=BAD, fontweight="semibold")
    ax.set_yticks(range(len(names)), names, fontsize=11.5)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.set_ylim(-0.6, len(names) + 0.05)
    ax.invert_yaxis()
    ax.set_xlim(25, 88)
    ax.set_xticks([25, 50, 75], ["25%", "50%", "75%"])
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("streak, % of all jumps on the courses   → higher is better")
    key(ax, [("random courses", BASE), ("hard courses (shapes the table scores lowest)", TEXT)], y=1.03)
    look(ax, "every learner loses 30–47%", (80.5, 2.2), (55, 2.6), curve=0.2)
    save(f, "hard-maps")


def why_plans():
    """Explainer: why one plan per jump helps. Same jump, two ways of deciding; where the reward lands."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    f, ax = fig(9.1, 3.45)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    def block(x, y, w=0.9):
        ax.add_patch(FancyBboxPatch((x, y - 0.34), w, 0.34, boxstyle="square,pad=0", fc="#2A2A31", ec="none"))

    def arc(x0, x1, y, col):
        t = np.linspace(0, 1, 40)
        ax.plot(x0 + (x1 - x0) * t, y + 0.55 * np.sin(np.pi * t), color=col, lw=1.6, ls=(0, (2, 2)))

    # Row 1: buttons every 2 ticks
    y1 = 3.0
    ax.text(0.0, y1 + 1.0, "BEFORE  ·  a button every 2 ticks", color=MUTED, fontsize=10.5, fontweight="bold")
    block(0.0, y1, 4.3)
    block(6.6, y1 - 0.2)
    for i in range(18):
        x = 0.15 + i * 0.29
        ax.add_patch(FancyBboxPatch((x, y1 + 0.08), 0.2, 0.2, boxstyle="round,pad=0,rounding_size=0.04", fc=BASE, ec="none"))
    arc(5.35, 6.95, y1 + 0.05, MUTED)
    ax.text(7.7, y1 + 0.12, "±100", color=TEXT, fontsize=15, fontweight="bold", va="center")
    ax.add_patch(FancyArrowPatch((7.6, y1 + 0.42), (2.7, y1 + 0.42), connectionstyle="arc3,rad=0.28",
                                 arrowstyle="-|>", mutation_scale=12, color=BAD, lw=1.4))
    ax.text(8.45, y1 + 0.12, "~20 presses share it:\nwhich one was wrong?", color=BAD, fontsize=10.5, va="center",
            fontweight="semibold", linespacing=1.25)

    # Row 2: one plan per jump
    y2 = 0.95
    ax.text(0.0, y2 + 1.0, "AFTER  ·  one plan per jump", color=MUTED, fontsize=10.5, fontweight="bold")
    block(0.0, y2, 4.3)
    block(6.6, y2 - 0.2)
    ax.add_patch(FancyBboxPatch((0.15, y2 + 0.06), 5.1, 0.3, boxstyle="round,pad=0,rounding_size=0.06", fc=CYAN, ec="none"))
    ax.text(2.7, y2 + 0.21, "run-up 1.6  ·  sprint  ·  jump at the edge  ·  brake", color="#001014", fontsize=10,
            ha="center", va="center", fontweight="bold")
    arc(5.35, 6.95, y2 + 0.05, CYAN)
    ax.text(7.7, y2 + 0.12, "±100", color=TEXT, fontsize=15, fontweight="bold", va="center")
    ax.add_patch(FancyArrowPatch((7.6, y2 + 0.42), (4.6, y2 + 0.42), connectionstyle="arc3,rad=0.25",
                                 arrowstyle="-|>", mutation_scale=12, color=GOOD, lw=1.4))
    ax.text(8.45, y2 + 0.12, "lands on the one\nchoice that caused it", color=GOOD, fontsize=10.5, va="center",
            fontweight="semibold", linespacing=1.25)
    ax.text(0.0, 0.05, "150 plans = 5 run-ups × 2 paces × 5 take-off points × 3 air moves; the plan then presses the buttons every tick",
            color=MUTED, fontsize=9.5)
    save(f, "why-plans")


def transfer():
    """Slide: share of landable jumps landed on shapes never practised, per learner (transfer.json, seed 999)."""
    d = json.loads((DATA / "transfer.json").read_text())["seeds"]["999"]
    groups = [("gap3", "3-block gaps", "between practised gaps"), ("drop3", "3-block drops", "between practised drops"),
              ("up1", "1-block climbs", "beyond anything practised")]
    learners = [("table-base", "Q-table", TABLE), ("fqi-raw", "Trees", TREES), ("dqn", "DQN", DQN)]
    f, ax = fig(9.1, 3.55)
    w = 0.24
    for gi, (g, name, sub) in enumerate(groups):
        G = d[g]
        rnd = next(v["random_plan_expectation"] for v in G.values() if isinstance(v, dict)) * 100
        ax.plot([gi - 0.42, gi + 0.42], [rnd, rnd], color=TEXT, lw=1.3, ls=(0, (2, 2)), zorder=4)
        if gi == 2:
            ax.text(gi + 0.46, rnd, "random\nplan", color=TEXT, fontsize=9.5, va="center", ha="left", zorder=4)
        for li, (lk, label, col) in enumerate(learners):
            if lk not in G:
                continue
            v = G[lk]["held_out_trained"]["held_out_shapes"]["landed_of_landable"] * 100
            x = gi + (li - 1) * (w + 0.03)
            ax.bar(x, v, w, color=col, zorder=2)
            ax.text(x, v + 2, f"{v:.0f}", ha="center", va="bottom", fontsize=12, color=TEXT, fontweight="bold")
            if lk == "dqn" and g == "up1":  # the copy DQN's selection check kept vs its last copy
                last = d[g]["dqn-final"]["held_out_trained"]["held_out_shapes"]["landed_of_landable"] * 100
                ax.plot([x - w / 2, x + w / 2], [last, last], color=BG, lw=2, ls=(0, (2, 1.5)), zorder=3)
                ax.text(x + w / 2 + 0.03, last, f"last copy\n{last:.0f}", color=MUTED, fontsize=9, va="center", ha="left")
    ax.axhline(100, color=GOOD, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks(range(len(groups)), [f"{n}\n{s_}" for _, n, s_ in groups], fontsize=11)
    ax.tick_params(axis="x", length=0, labelcolor=TEXT)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_xlim(-0.55, 2.95)
    caption(ax, "% of landable never-practised jumps landed   ↑ higher is better      green line: after practising them, 98–100%", y=1.09)
    key(ax, [(l, c) for _, l, c in learners], y=1.02)
    look(ax, "the table falls\ntoward random", (2 - (w + 0.03) - w / 2 - 0.02, 26), (1.45, 87), curve=0.3)
    save(f, "transfer")


def background():
    """OLED backdrop: pure black."""
    Image.new("RGB", (1600, 900), (0, 0, 0)).save(OUT / "bg.png")


def title_frame():
    """Title backdrop: a live gameplay frame with the HUD cropped out, darkened on the left for text."""
    im = Image.open(OUT / "live-final.png").convert("RGB")  # 1280 x 720; HUD at top (y < 110), progress bar and pit edge below y = 645
    im = im.crop((60, 112, 60 + 939, 112 + 528)).resize((1600, 900), Image.LANCZOS)
    a = np.asarray(im).astype(float) / 255
    xx = np.linspace(0, 1, 1600)[None, :, None]
    shade = np.clip(1.15 - 1.25 * xx, 0.25, 0.92)  # strong on the left, light on the right
    bg = np.zeros(3)[None, None, :]
    out = a * (1 - shade) + bg * shade
    Image.fromarray((out * 255).astype(np.uint8)).save(OUT / "title.png")


def gif_frames(name, start):
    im = Image.open(OUT / name)
    for i in range(start, im.n_frames):
        im.seek(i)
        yield im.convert("RGB"), im.info.get("duration", 100)


def save_gif(frames, name):
    imgs, durs = zip(*frames)
    pal = [f.quantize(colors=255, method=Image.Quantize.MEDIANCUT) for f in imgs]
    pal[0].save(OUT / name, save_all=True, append_images=pal[1:], duration=list(durs), loop=0, disposal=1)


def live_gifs():
    """Drop the first frames, which show Minecraft's 'Chat messages can't be verified' box.
    live-60k (task slide) is also zoomed on the course, with the Jump n/28 counter pasted back."""
    COUNTER = (594, 13, 705, 46)  # 'Jump n / 28' box in the 720 x 405 recording
    save_gif(gif_frames("live-final.gif", 3), "live-final-clean.gif")
    out = []
    for f, d in gif_frames("live-60k.gif", 10):
        z = f.crop((68, 71, 608, 375))  # 540 x 304, left at native resolution to keep the GIF small
        c = f.crop(COUNTER)
        c = c.resize((c.width * 4 // 5, c.height * 4 // 5), Image.LANCZOS)
        z.paste(c, (540 - c.width - 10, 10))
        out.append((z, d))
    save_gif(out, "live-60k-zoom.gif")


if __name__ == "__main__":
    for fn in (why_plans, transfer, plans_result, learning_curve, ceiling, waterfall, table_fill, lookahead, speed, hard_maps, background,
               title_frame, live_gifs):
        fn()
        print("drew", fn.__name__)
