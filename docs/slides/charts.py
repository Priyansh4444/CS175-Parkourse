"""Slide charts for the Parkourse deck: dark theme, annotated, transparent PNGs.

Run from anywhere:  python docs/slides/charts.py
Reads results from experiments/ and docs/slides/data/, writes docs/slides/img/.
Fonts (Inter, Space Grotesk; SIL OFL) live in docs/slides/fonts/.
"""

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EXP = ROOT / "experiments"
DATA = HERE / "data"
OUT = HERE / "img"
OUT.mkdir(exist_ok=True)
for f in (HERE / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))

# Deck tokens. Text inks for all words; series hues only on marks.
BG, CARD, LINE = "#0B0F17", "#121826", "#1F2A3A"
TEXT, MUTED, AXIS = "#E6EDF3", "#8B98A9", "#3A475A"
# Categorical series, validated on the dark surface (validate_palette.js --mode dark --pairs all):
CYAN, VIOLET, PINK = "#08AFCB", "#8B5CF6", "#F06292"  # our table / DQN / planners
BASE = "#4A5568"  # neutral baseline ("before")
GOOD, BAD, LOOK = "#34D399", "#F87171", "#FBBF24"  # status inks: better-arrow, bad, "look here"
HEAD = "Space Grotesk"

plt.rcParams.update(
    {
        "font.family": ["Inter", "DejaVu Sans"],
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


def better(ax, text, up=True, x=0.0, y=1.03):
    ax.text(x, y, f"{'▲' if up else '▼'} {text}", transform=ax.transAxes, color=GOOD,
            fontsize=10.5, fontweight="semibold", ha="left", va="bottom")


def look(ax, text, xy, xytext, ha="left", curve=0.0, coords="data", va="center"):
    """Amber 'look here' call-out with an arrow pointing at the evidence."""
    ax.annotate(
        text, xy=xy, xytext=xytext, textcoords=coords, color=LOOK, fontsize=10.5, ha=ha, va=va,
        linespacing=1.25, bbox={"boxstyle": "square,pad=0.25", "fc": "none", "ec": "none"},
        arrowprops={"arrowstyle": "-|>", "color": LOOK, "lw": 1.3, "shrinkA": 3, "shrinkB": 4,
                    "connectionstyle": f"arc3,rad={curve}", "mutation_scale": 12},
    )


def key(ax, items, x=1.0, y=1.03, ha="right"):
    """Legend as colored squares + text-ink labels, in one row above the plot."""
    s = "      ".join(f"■ {name}" for name, _ in items)
    t = ax.text(x, y, s, transform=ax.transAxes, ha=ha, va="bottom", fontsize=10.5, color=TEXT)
    # recolor squares: draw each item separately for exact colours
    t.remove()
    fig_ = ax.figure
    fig_.canvas.draw()
    r = fig_.canvas.get_renderer()
    pos = x
    for name, col in reversed(items) if ha == "right" else items:
        lab = ax.text(pos, y, name, transform=ax.transAxes, ha=ha, va="bottom", fontsize=10.5, color=TEXT)
        bb = lab.get_window_extent(r).transformed(ax.transAxes.inverted())
        sq_x = bb.x0 - 0.012 if ha == "right" else pos
        sq = ax.text(sq_x, y, "■", transform=ax.transAxes, ha="right" if ha == "right" else "left",
                     va="bottom", fontsize=12, color=col)
        if ha == "right":
            sb = sq.get_window_extent(r).transformed(ax.transAxes.inverted())
            pos = sb.x0 - 0.04
        else:
            sb = sq.get_window_extent(r).transformed(ax.transAxes.inverted())
            lab.set_x(sb.x1 + 0.008)
            bb = lab.get_window_extent(r).transformed(ax.transAxes.inverted())
            pos = bb.x1 + 0.04


def vkey(ax, items, x, y, dy):
    """Stacked legend in data coordinates: colored square + text-ink label."""
    for i, (name, col) in enumerate(items):
        ax.text(x, y - i * dy, "■", color=col, fontsize=12, va="center", ha="left")
        ax.annotate(name, (x, y - i * dy), xytext=(14, 0), textcoords="offset points", color=TEXT, fontsize=10.5, va="center")


def save(f, name, pad=0.15):
    f.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=pad)
    plt.close(f)


def size_note(name, w, h):
    print(f"  {name}: {w} x {h} in")


def curves():
    return json.loads((DATA / "parallel-curves.json").read_text())


# ---------------------------------------------------------------------------


def plans_result():
    f, ax = fig(5.4, 3.3)
    maps = ["Map 1\nvalidation", "Map 2\ntest", "Map 3\ntest"]
    before, after = [39, 17, 10], [82, 40, 19]
    xs = np.arange(3)
    w = 0.34
    ax.bar(xs - w / 2 - 0.02, before, w, color=BASE)
    ax.bar(xs + w / 2 + 0.02, after, w, color=CYAN)
    for x, b, a in zip(xs, before, after):
        ax.text(x - w / 2 - 0.02, b + 2, f"{b}%", ha="center", color=MUTED, fontsize=11)
        ax.text(x + w / 2 + 0.02, a + 2, f"{a}%", ha="center", color=TEXT, fontsize=12, fontweight="bold")
    ax.set_xticks(xs, maps)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(0, 100)
    better(ax, "higher is better: jumps landed in a row, % of max", y=1.10)
    key(ax, [("buttons every 2 ticks", BASE), ("one plan per jump", CYAN)], y=1.0)
    look(ax, "look here: both test maps\nroughly double, so the gain\nis not memorising Map 1",
         (2 + w + 0.04, 12), (1.3, 66), ha="left", curve=-0.35)
    save(f, "plans-result")


def spiky():
    f, (a, b) = plt.subplots(1, 2, figsize=(8.9, 3.0), gridspec_kw={"width_ratios": [1, 1.1]}, layout="constrained")
    p = json.loads((EXP / "e02_jump_plans/plans-curves.json").read_text())["17"]
    xs = [r / 1000 for r, _ in p]
    ys = [v for _, v in p]
    a.plot(xs, ys, color=BAD, lw=1.8)
    i = max(range(len(ys)), key=ys.__getitem__)
    a.scatter([xs[i]], [ys[i]], color=BAD, zorder=3, s=28, edgecolor=CARD, lw=1.5)
    look(a, "look here: we kept this peak,\nthe best of 30 noisy checks", (xs[i], ys[i]), (xs[i] + 8, ys[i] + 75), curve=-0.2)
    a.set_title("Before: judged on Map 1 (28 jumps)", fontsize=11.5, loc="left", color=TEXT, pad=26, fontweight="semibold")
    a.set_xlabel("practice runs (thousands)")
    a.set_ylim(0, 420)
    a.set_yticks([0, 200, 400])
    a.grid(axis="y")
    a.text(0, 1.03, "▲ higher is better: Map 1 streaks (max 406)", transform=a.transAxes, color=GOOD, fontsize=10, fontweight="semibold")
    c = curves()
    for name, color, label in (("base-own-1.2m", BASE, "step size 0.1"), ("count-own-1.2m", CYAN, "step size 1 / visits")):
        xs2 = [r / 1e6 for r, _ in c[name]]
        ys2 = [v for _, v in c[name]]
        b.plot(xs2, ys2, color=color, lw=2.0 if color == CYAN else 1.5, marker="o", ms=3.5)
        b.text(xs2[-1] + 0.1, ys2[-1] + (10 if color == CYAN else -12), label, color=TEXT if color == CYAN else MUTED,
               fontsize=10.5, va="center", fontweight="semibold" if color == CYAN else "normal")
    b.set_title("After: judged on 150 held-out courses", fontsize=11.5, loc="left", color=TEXT, pad=26, fontweight="semibold")
    b.set_xlabel("jumps of practice (millions)")
    b.set_ylim(540, 770)
    b.set_xlim(0, 4.9)
    b.set_yticks([550, 600, 650, 700])
    b.grid(axis="y")
    b.text(0, 1.03, "▲ higher is better: chain score (max 1,199)", transform=b.transAxes, color=GOOD, fontsize=10, fontweight="semibold")
    look(b, "look here: averaging every try\nevens out the swings", (2.9, 703), (0.15, 745), curve=-0.2, va="center")
    save(f, "spiky")


def learning_curve():
    f, ax = fig(8.9, 3.3)
    c = curves()

    def line(names, color, label):
        rows = [c[n] for n in names]
        n = min(len(r) for r in rows)
        xs = [statistics.mean(r[i][0] for r in rows) for i in range(n)]
        ys = [statistics.mean(r[i][1] for r in rows) for i in range(n)]
        ax.plot(xs, ys, color=color, lw=2.2, marker="o", ms=4.5, markeredgecolor=CARD, markeredgewidth=1)
        ax.text(xs[-1] * 1.15, ys[-1], label, color=TEXT, fontsize=12, fontweight="semibold", va="center")
        return xs, ys

    key(ax, [("DQN", VIOLET), ("Q-table", CYAN)])
    dx, dy = line(["dqn-curve-17", "dqn-curve-43"], VIOLET, "DQN")
    tx, ty = line(["count-own-1.2m", "count-own-1.2m-43"], CYAN, "Q-table")
    ax.set_xscale("log")
    ax.set_xlim(2e4, 9e6)
    ax.set_ylim(520, 780)
    ax.set_xticks([25e3, 1e5, 1e6, 3.5e6], ["25k", "100k", "1M", "3.5M"])
    ax.minorticks_off()
    ax.set_yticks([550, 600, 650, 700, 750])
    ax.grid(axis="y")
    ax.set_xlabel("jumps of practice (log scale)")
    better(ax, "higher is better: chain score on 150 held-out courses (max 1,199)")
    ax.annotate("", xy=(1.0e6, 600), xytext=(5.5e4, 600), arrowprops={"arrowstyle": "<->", "color": MUTED, "lw": 1.2})
    ax.text(2.35e5, 606, "20× more practice", color=MUTED, fontsize=10.5, ha="center", va="bottom")
    look(ax, "look here: DQN passes 640 after 50k\njumps, because one network shares\nwhat it learns across similar jumps",
         (dx[1], dy[1]), (2.2e4, 740), curve=0.0, va="center")
    look(ax, "look here: the table needs ~1M jumps for the same\nscore, then levels off 30–50 below DQN: each row learns alone",
         (tx[3], ty[3]), (1.2e5, 548), curve=0.25)
    save(f, "learning-curve")


def ceiling():
    f, ax = fig(7.3, 3.25)
    rows = [
        ("Q-table (1.2M runs)", 638, CYAN),
        ("Table copying the planner (DAgger)", 679, CYAN),
        ("DQN", 678, CYAN),
        ("Trees (fitted Q)", 732, CYAN),
        ("PPO", 748, CYAN),
        ("1-jump lookahead", 821, PINK),
        ("2-jump lookahead", 907, PINK),
    ]
    rows.sort(key=lambda r: r[1])
    ys = np.arange(len(rows))
    ax.barh(ys, [r[1] for r in rows], color=[r[2] for r in rows], height=0.6)
    for y, (name, v, col) in zip(ys, rows):
        if v > 800:
            ax.text(v - 12, y, f"{v}", va="center", ha="right", color=BG, fontsize=11.5, fontweight="bold")
        else:
            ax.text(v + 10, y, f"{v}", va="center", color=TEXT, fontsize=11.5, fontweight="bold")
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=11, color=TEXT)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.axvline(911, color=TEXT, ls=(0, (4, 3)), lw=1.1)
    ax.text(935, len(rows) - 0.05, "search over all plans ≥ 911", ha="left", va="bottom", fontsize=10.5, color=TEXT)
    ax.set_xlim(0, 1300)
    ax.set_ylim(-0.6, len(rows) + 0.25)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    better(ax, "higher is better: chain score on 150 held-out courses (max 1,199)", x=-0.3, y=1.03)
    vkey(ax, [("learned policy", CYAN), ("planner: tests plans in the simulator", PINK)], 960, 0.25, 0.75)
    look(ax, "look here: PPO = 748 / 911 = 82%.\nLearners guess from past tries;\nplanners test each plan first",
         (842, 4), (960, 2.6), ha="left", curve=0.3)
    save(f, "ceiling")


def waterfall():
    f, ax = fig(8.9, 3.0)
    steps = [
        ("Every jump\n(max)", 1199, None, BASE),
        ("No plan\ncan land it", -223, "fix: new moves", BASE),
        ("Search ran\nout of time", -65, "unknown", BASE),
        ("Learner\nmistakes", -163, "fix: better learner", BAD),
        ("PPO, our\nbest learner", 748, None, CYAN),
    ]
    top = 1199
    for i, (name, v, tag, col) in enumerate(steps):
        if i in (0, 4):
            ax.bar(i, v, 0.58, color=col)
            ax.text(i, v + 25, f"{v:,}", ha="center", fontsize=12.5, fontweight="bold", color=TEXT)
        else:
            ax.bar(i, -v, 0.58, bottom=top + v, color=col)
            ax.text(i, top + 25, f"−{-v}", ha="center", fontsize=12.5, fontweight="bold", color=TEXT)
            ax.text(i, top + v - 40, tag, ha="center", fontsize=10, color=MUTED, va="top")
            top += v
        if i < 4:
            nxt = top
            ax.plot([i + 0.29, i + 0.71], [nxt, nxt], color=AXIS, lw=1, ls=(0, (2, 2)))
    ax.set_xticks(range(5), [s[0] for s in steps], fontsize=10.5, color=TEXT)
    ax.tick_params(axis="x", length=0, labelcolor=TEXT, pad=6)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(0, 1420)
    ax.set_xlim(-0.5, 5.9)
    ax.spines["bottom"].set_bounds(-0.45, 4.45)
    better(ax, "higher is better: jumps landed in a row on 150 held-out courses")
    look(ax, "look here: 288 of the 451 missing\njumps (223 + 65) are out of reach\nbecause no plan in the 150 lands\nthem, or search could not tell",
         (1.32, 1080), (4.5, 1180), ha="left", curve=0.15)
    save(f, "waterfall")


def speed():
    f, ax = fig(5.45, 3.3)
    pts = [
        ("Q-table", 80e-6, 638, CYAN, (8, -2), "left"),
        ("Table copying\nthe planner", 22e-6, 676, CYAN, (7, 13), "left"),
        ("DQN", 509e-6, 678, CYAN, (8, -10), "left"),
        ("PPO", 720e-6, 748, CYAN, (0, 13), "center"),
        ("Trees", 25.6e-3, 732, CYAN, (0, 13), "center"),
        ("1-jump lookahead", 5e-3, 821, PINK, (-8, 0), "right"),
        ("2-jump lookahead", 11.4e-3, 907, PINK, (-8, -4), "right"),
    ]
    for name, t, v, col, off, ha in pts:
        ax.scatter([t], [v], s=55, color=col, zorder=3, edgecolor=CARD, lw=1.2)
        ax.annotate(name, (t, v), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=10, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 4e-1)
    ax.set_ylim(550, 960)
    ax.axhline(911, color=TEXT, ls=(0, (4, 3)), lw=1)
    ax.text(1.2e-5, 922, "search over all plans ≥ 911 (minutes per course)", fontsize=10, color=TEXT)
    ax.axvline(0.05, color=AXIS, lw=1.5)
    ax.text(0.058, 870, "one game\ntick\n(50 ms)", ha="left", va="center", fontsize=10, color=MUTED)
    ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1], ["10 µs", "100 µs", "1 ms", "10 ms", "100 ms"])
    ax.minorticks_off()
    ax.set_yticks([600, 700, 800, 900])
    ax.grid(axis="y")
    ax.set_xlabel("time to choose one jump plan (log scale)")
    better(ax, "higher is better: chain score (max 1,199)")
    look(ax, "look here: every median sits left of the tick line;\nplanners' slowest 5% still take 0.6 s and 1.3 s", (0.049, 585),
         (1.15e-5, 585), ha="left", curve=0.0, va="center")
    save(f, "speed")


def two_ticks():
    f, ax = fig(2.85, 3.3)
    ax.bar([0, 1], [1114, 1088], 0.55, color=[CYAN, BASE])
    ax.text(0, 1114 + 4, "1,114", ha="center", fontsize=12.5, fontweight="bold", color=TEXT)
    ax.text(1, 1088 + 4, "1,088", ha="center", fontsize=12.5, fontweight="bold", color=TEXT)
    ax.set_ylim(1000, 1250)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 1], ["buttons\nevery tick", "buttons every\n2 ticks"], color=TEXT)
    ax.tick_params(axis="x", length=0, labelcolor=TEXT)
    look(ax, "look here: loses 27 hard\njumps, gains 1 (net 26);\nthe 27 need the last\ntakeoff tick", (1.31, 1078), (-0.3, 1215), curve=-0.3, ha="left")
    better(ax, "higher is better: standing\njumps some plan lands", y=1.03)
    save(f, "two-ticks")


def tries():
    f, ax = fig(4.3, 3.3)
    rows = [("gap 1 down 1", 105, 2), ("gap 4 down 1", 30, 13), ("gap 6 down 5", 9, 53), ("gap 4 flat", 9, 62), ("gap 3 up 1", 15, 100)]
    for name, w, t in rows:
        ax.scatter([w], [t], s=55, color=CYAN, zorder=3, edgecolor=CARD, lw=1.2)
        right = w >= 100
        ax.annotate(name, (w, t), xytext=(-7 if right else 7, 7), textcoords="offset points", fontsize=10,
                    color=TEXT, ha="right" if right else "left")
    ax.set_xscale("log")
    ax.set_xlim(6, 170)
    ax.set_ylim(0, 128)
    ax.set_xticks([10, 30, 100], ["10", "30", "100"])
    ax.minorticks_off()
    ax.set_xlabel("plans (of 150) that land this jump")
    ax.set_yticks([0, 50, 100])
    ax.grid(axis="y")
    better(ax, "lower is better: tries until the\ntable's favourite plan lands", up=False)
    look(ax, "look here: few working plans\n= many tries to find one", (9.6, 52), (16, 40), ha="left", curve=-0.25)
    save(f, "tries")


def hard_maps():
    f, ax = fig(4.3, 3.3)
    d = json.loads((EXP / "e06_hard_maps/hard-maps.json").read_text())["scores"]
    names = ["Q-table", "PPO", "Trees", "DQN"]
    pct = {g: {n: d[g][n]["chain"] / d[g][n]["jumps"] * 100 for n in names} for g in ("easy", "hard")}
    for y, n in enumerate(names):
        e, h = pct["easy"][n], pct["hard"][n]
        ax.annotate("", xy=(h + 1.2, y), xytext=(e - 1.2, y),
                    arrowprops={"arrowstyle": "-|>", "color": AXIS, "lw": 1.6, "mutation_scale": 11})
        ax.scatter([e], [y], s=60, color=BASE, zorder=3, edgecolor=CARD, lw=1.2)
        ax.scatter([h], [y], s=60, color=CYAN, zorder=3, edgecolor=CARD, lw=1.2)
        ax.text(e + 3, y, f"{e:.0f}%", va="center", fontsize=10, color=MUTED)
        ax.text(h - 3, y, f"{h:.0f}%", va="center", ha="right", fontsize=10.5, color=TEXT, fontweight="bold")
        cut = 1 - h / e
        ax.text(107, y, f"−{cut:.0%}", va="center", ha="left", fontsize=10.5, color=BAD, fontweight="semibold")
    ax.set_yticks(range(len(names)), names, color=TEXT)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.set_ylim(-0.6, len(names) + 0.9)
    ax.invert_yaxis()
    ax.set_xlim(20, 118)
    ax.set_xticks([25, 50, 75, 100], ["25%", "50%", "75%", "100%"])
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("jumps landed in a row, % of jumps")
    better(ax, "higher is better", y=1.12)
    key(ax, [("easy courses", BASE), ("hard courses (built from table)", CYAN)], x=0.0, y=1.01, ha="left")
    look(ax, "look here: every learner drops, so the table's\nlow scores mark jumps that are hard for all",
         (pct["hard"]["DQN"], 3.15), (37, 4.2), ha="left", curve=0.0)
    save(f, "hard-maps")


def background():
    """Subtle keynote backdrop: near-black with two faint glows."""
    w, h = 1600, 900
    yy, xx = np.mgrid[0:h, 0:w]
    xx, yy = xx / w, yy / h * 0.5625

    def glow(cx, cy, r, col, a):
        d = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
        return d[..., None] * np.array(col)[None, None, :] * a

    base = np.array([0x0B, 0x0F, 0x17], float)[None, None, :] / 255
    img = base + glow(1.0, 0.0, 0.32, (0x22 / 255, 0xD3 / 255, 0xEE / 255), 0.07)
    img = img + glow(0.0, 0.5625, 0.35, (0xA7 / 255, 0x8B / 255, 0xFA / 255), 0.06)
    img = np.clip(img, 0, 1)
    plt.imsave(OUT / "bg.png", img)


if __name__ == "__main__":
    for fn in (plans_result, spiky, learning_curve, ceiling, waterfall, speed, two_ticks, tries, hard_maps, background):
        fn()
        print("drew", fn.__name__)
