"""Slide charts for the parkour deck: annotated PNGs, transparent background."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).parent
OUT = HERE / "img"
OUT.mkdir(exist_ok=True)
for f in (HERE.parent / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
EXP = Path("/home/pronsh/School/CS175-Parkourse-merge/experiments")
RUNS = Path("/home/pronsh/School/parkour-runs")

INK, MUTED, FAINT, GRAY = "#1A1A1A", "#595959", "#E3E3E3", "#BDBDBD"
BLUE, ORANGE, GREEN, RED = "#1A6BB8", "#E07B39", "#2E8B57", "#C0392B"
plt.rcParams.update(
    {
        "font.family": ["Lato", "DejaVu Sans"],
        "font.size": 15,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRAY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.transparent": True,
        "figure.dpi": 200,
    }
)


def fig(w: float = 9.0, h: float = 3.9):
    f, ax = plt.subplots(figsize=(w, h))
    return f, ax


def better(ax, text: str = "higher is better", where: str = "up", x: float = 0.0, y: float = 1.04):
    arrow = "▲" if where == "up" else "◀" if where == "left" else "▶" if where == "right" else "▼"
    ax.text(x, y, f"{arrow} {text}", transform=ax.transAxes, color=GREEN, fontsize=13, fontweight="bold", ha="left", va="bottom")


def note(ax, text, xy, xytext, color=INK, ha="left", size=13, bold=False, curve=0.0):
    ax.annotate(
        text, xy=xy, xytext=xytext, color=color, fontsize=size, ha=ha, va="center",
        fontweight="bold" if bold else "normal",
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.4, "shrinkA": 2, "shrinkB": 4,
                    "connectionstyle": f"arc3,rad={curve}", "mutation_scale": 14},
    )


def save(f, name):
    f.tight_layout()
    f.savefig(OUT / f"{name}.png")
    plt.close(f)


def plans_result():
    f, ax = fig(5.6, 3.9)
    maps = ["Map 1\nvalidation", "Map 2\ntest", "Map 3\ntest"]
    before, after = [39, 17, 10], [82, 40, 19]
    xs = range(3)
    w = 0.36
    ax.bar([x - w / 2 - 0.02 for x in xs], before, w, color=GRAY)
    ax.bar([x + w / 2 + 0.02 for x in xs], after, w, color=BLUE)
    for x, b, a in zip(xs, before, after):
        ax.text(x - w / 2 - 0.02, b + 2, f"{b}%", ha="center", color=MUTED, fontsize=14)
        ax.text(x + w / 2 + 0.02, a + 2, f"{a}%", ha="center", color=BLUE, fontsize=15, fontweight="bold")
    ax.set_xticks(list(xs), maps)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(0, 100)
    ax.text(0.98, 0.95, "■ buttons every 2 ticks", color=MUTED, transform=ax.transAxes, ha="right", fontsize=13)
    ax.text(0.98, 0.86, "■ one plan per jump", color=BLUE, transform=ax.transAxes, ha="right", fontsize=13, fontweight="bold")
    better(ax, "higher is better: jumps landed in a row, % of max")
    save(f, "plans-result")


def spiky():
    f, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.9), gridspec_kw={"width_ratios": [1, 1.1]})
    p = json.loads((EXP / "e02_jump_plans/plans-curves.json").read_text())["17"]
    xs = [r / 1000 for r, _ in p]
    ys = [v for _, v in p]
    a.plot(xs, ys, color=RED, lw=1.6)
    i = max(range(len(ys)), key=ys.__getitem__)
    a.scatter([xs[i]], [ys[i]], color=RED, zorder=3, s=30)
    note(a, "we kept this peak:\nthe best of 30 noisy checks", (xs[i], ys[i]), (xs[i] + 6, ys[i] + 50), color=RED, size=12)
    a.set_title("Before: judged on Map 1 (28 jumps)", fontsize=14, loc="left", color=INK, pad=24)
    a.set_xlabel("practice runs (thousands)")
    a.set_ylim(0, 420)
    a.set_yticks([0, 200, 400])
    a.text(0, 1.03, "▲ Map 1 streaks (max 406)", transform=a.transAxes, color=GREEN, fontsize=12, fontweight="bold")
    c = json.loads((RUNS / "jumpgym-parallel-20261208/curves.json").read_text())
    for name, color, label in (("base-own-1.2m", GRAY, "step size 0.1"), ("count-own-1.2m", BLUE, "step size 1 / visits")):
        xs2 = [r / 1e6 for r, _ in c[name]]
        ys2 = [v for _, v in c[name]]
        b.plot(xs2, ys2, color=color, lw=2.2 if color == BLUE else 1.6, marker="o", ms=3.5)
        b.text(xs2[-1] + 0.08, ys2[-1] + (8 if color == BLUE else -10), label, color=color if color == BLUE else MUTED, fontsize=12, va="center", fontweight="bold" if color == BLUE else "normal")
    b.set_title("After: judged on 150 held-out courses", fontsize=14, loc="left", color=INK, pad=24)
    b.set_xlabel("jumps of practice (millions)")
    b.set_ylim(540, 720)
    b.set_xlim(0, 4.6)
    b.text(0, 1.03, "▲ chain score (max 1,199)", transform=b.transAxes, color=GREEN, fontsize=12, fontweight="bold")
    note(b, "averaging every try\nevens out the swings", (2.9, 703), (0.5, 700), color=BLUE, size=12, curve=-0.1)
    save(f, "spiky")


def learning_curve():
    f, ax = fig()
    c = json.loads((RUNS / "jumpgym-parallel-20261208/curves.json").read_text())

    def line(names, color, label, lw):
        import statistics

        rows = [c[n] for n in names]
        n = min(len(r) for r in rows)
        xs = [statistics.mean(r[i][0] for r in rows) for i in range(n)]
        ys = [statistics.mean(r[i][1] for r in rows) for i in range(n)]
        ax.plot(xs, ys, color=color, lw=lw, marker="o", ms=4)
        ax.text(xs[-1] * 1.12, ys[-1], label, color=color, fontsize=14, fontweight="bold", va="center")
        return xs, ys

    dx, dy = line(["dqn-curve-17", "dqn-curve-43"], BLUE, "DQN", 2.4)
    tx, ty = line(["count-own-1.2m", "count-own-1.2m-43"], ORANGE, "Q-table", 2.4)
    ax.set_xscale("log")
    ax.set_xlim(2e4, 8e6)
    ax.set_ylim(500, 760)
    ax.set_xticks([25e3, 1e5, 1e6, 3.5e6], ["25k", "100k", "1M", "3.5M"])
    ax.set_yticks([500, 600, 700])
    ax.grid(axis="y", color=FAINT)
    ax.set_xlabel("jumps of practice (log scale)")
    better(ax, "higher is better: chain score on 150 held-out courses (max 1,199)")
    note(ax, "DQN passes 640\nafter 50k jumps", (dx[1], dy[1]), (5.0e4, 735), color=BLUE)
    note(ax, "the table needs ~1M jumps\nfor the same score", (tx[3], ty[3]), (1.6e5, 560), color=ORANGE, curve=0.2)
    ax.annotate("", xy=(1.0e6, 610), xytext=(5.5e4, 610), arrowprops={"arrowstyle": "<->", "color": MUTED, "lw": 1.2})
    ax.text(2.3e5, 618, "20× more practice", color=MUTED, fontsize=12, ha="center")
    save(f, "learning-curve")


def ceiling():
    f, ax = fig()
    rows = [
        ("Q-table (1.2M runs)", 638, BLUE),
        ("Table copying the planner (DAgger)", 679, BLUE),
        ("DQN", 678, BLUE),
        ("Trees (fitted Q)", 732, BLUE),
        ("PPO", 748, BLUE),
        ("1-jump lookahead*", 821, ORANGE),
        ("2-jump lookahead*", 907, ORANGE),
    ]
    rows.sort(key=lambda r: r[1])
    ys = range(len(rows))
    ax.barh(list(ys), [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
    for y, (name, v, col) in zip(ys, rows):
        if v > 880:
            ax.text(v - 10, y, f"{v}", va="center", ha="right", color="white", fontsize=14, fontweight="bold")
        else:
            ax.text(v + 8, y, f"{v}", va="center", color=col, fontsize=14, fontweight="bold")
    ax.set_yticks(list(ys), [r[0] for r in rows], fontsize=13)
    ax.axvline(911, color=INK, ls="--", lw=1.2)
    ax.text(911, len(rows) - 0.35, "search over all plans ≥ 911", ha="right", fontsize=12, color=INK)
    ax.set_xlim(0, 960)
    ax.set_ylim(-1.1, len(rows) - 0.1)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    better(ax, "longer is better: chain score on 150 held-out courses", x=-0.02, y=1.02)
    f.text(0.30, 0.03, "■ learned policy", ha="left", fontsize=12.5, color=BLUE, fontweight="bold")
    f.text(0.52, 0.03, "■ *checks plans in the simulator (planning)", ha="left", fontsize=12.5, color=ORANGE, fontweight="bold")
    save(f, "ceiling")


def waterfall():
    f, ax = fig()
    steps = [
        ("Every jump\n(max)", 1199, None, GRAY),
        ("No plan\ncan land it", -223, "fix: new moves", GRAY),
        ("Search ran\nout of time", -65, "unknown", GRAY),
        ("Learner\nmistakes", -163, "fix: better learner", RED),
        ("PPO, our\nbest learner", 748, None, BLUE),
    ]
    top = 1199
    for i, (name, v, tag, col) in enumerate(steps):
        if i in (0, 4):
            ax.bar(i, v, 0.6, color=col)
            ax.text(i, v + 25, f"{v:,}", ha="center", fontsize=15, fontweight="bold", color=col if col != GRAY else INK)
        else:
            ax.bar(i, -v, 0.6, bottom=top + v, color=col)
            ax.text(i, top + 25, f"−{-v}", ha="center", fontsize=15, fontweight="bold", color=col if col != GRAY else MUTED)
            ax.text(i, top + v - 60, tag, ha="center", fontsize=11.5, color=col if col != GRAY else MUTED, va="top")
            top += v
    ax.set_xticks(range(5), [s[0] for s in steps], fontsize=13)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(0, 1380)
    better(ax, "jumps landed in a row on 150 held-out courses")
    save(f, "waterfall")


def speed():
    f, ax = fig()
    pts = [
        ("Q-table", 80e-6, 638, BLUE, (10, 0), "left"),
        ("Table copying\nthe planner", 22e-6, 676, BLUE, (0, 30), "center"),
        ("DQN", 509e-6, 678, BLUE, (0, -24), "center"),
        ("PPO", 720e-6, 748, BLUE, (0, 22), "center"),
        ("Trees", 25.6e-3, 732, BLUE, (0, 20), "center"),
        ("1-jump lookahead", 5e-3, 821, ORANGE, (-10, 0), "right"),
        ("2-jump lookahead", 11.4e-3, 907, ORANGE, (-10, -14), "right"),
    ]
    for name, t, v, col, off, ha in pts:
        ax.scatter([t], [v], s=70, color=col, zorder=3, edgecolor="white", lw=1.5)
        ax.annotate(name, (t, v), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=12.5, color=col)
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 4e-1)
    ax.set_ylim(600, 960)
    ax.axhline(911, color=INK, ls="--", lw=1)
    ax.text(1.1e-5, 922, "search over all plans ≥ 911 (minutes per course)", fontsize=12)
    ax.axvline(0.05, color=GRAY, lw=1.5)
    ax.text(0.058, 640, "one game\ntick\n(50 ms)", ha="left", fontsize=12, color=MUTED)
    ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1], ["10 µs", "100 µs", "1 ms", "10 ms", "100 ms"])
    ax.minorticks_off()
    ax.set_yticks([650, 750, 850])
    ax.grid(axis="y", color=FAINT)
    ax.set_xlabel("time to choose one jump plan (log scale)     ◀ lower is faster")
    better(ax, "higher is better: chain score (max 1,199)")
    save(f, "speed")


def two_ticks():
    f, ax = fig(5.4, 3.9)
    ax.bar([0, 1], [1114, 1088], 0.55, color=[BLUE, GRAY])
    ax.text(0, 1114 + 4, "1,114", ha="center", fontsize=15, fontweight="bold", color=BLUE)
    ax.text(1, 1088 + 4, "1,088", ha="center", fontsize=15, fontweight="bold", color=MUTED)
    ax.set_ylim(1000, 1160)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 1], ["buttons every tick", "buttons every 2 ticks"])
    ax.text(1, 1128, "−27: all of them\nthe hardest shapes", ha="center", color=RED, fontsize=13)
    better(ax, "higher is better: standing jumps some plan lands")
    save(f, "two-ticks")


def tries():
    f, ax = fig(5.4, 3.9)
    rows = [("gap 1 down 1", 105, 2), ("gap 4 down 1", 30, 13), ("gap 6 down 5", 9, 53), ("gap 4 flat", 9, 62), ("gap 3 up 1", 15, 100)]
    for name, w, t in rows:
        ax.scatter([w], [t], s=70, color=BLUE, zorder=3)
        dx = 6 if w < 100 else -6
        ax.annotate(name, (w, t), xytext=(dx, 6), textcoords="offset points", fontsize=12, color=INK, ha="left" if w < 100 else "right")
    ax.set_xscale("log")
    ax.set_xlim(6, 160)
    ax.set_ylim(0, 115)
    ax.set_xticks([10, 30, 100], ["10", "30", "100"])
    ax.set_xlabel("plans (of 150) that land this jump")
    ax.set_yticks([0, 50, 100])
    ax.grid(axis="y", color=FAINT)
    better(ax, "lower is better: tries until the favourite plan lands", where="down")
    save(f, "tries")


def hard_maps():
    f, ax = fig(5.4, 3.9)
    d = json.loads((EXP / "e06_hard_maps/hard-maps.json").read_text())["scores"]
    groups = ["easy", "hard"]
    w = 0.36
    for i, g in enumerate(groups):
        t, q = d[g]["Q-table"]["chain"], d[g]["DQN"]["chain"]
        n = d[g]["Q-table"]["jumps"]
        ax.bar(i - w / 2 - 0.02, t / n * 100, w, color=ORANGE)
        ax.bar(i + w / 2 + 0.02, q / n * 100, w, color=GRAY)
        ax.text(i - w / 2 - 0.02, t / n * 100 + 2, f"{t / n:.0%}", ha="center", color=ORANGE, fontweight="bold")
        ax.text(i + w / 2 + 0.02, q / n * 100 + 2, f"{q / n:.0%}", ha="center", color=MUTED)
    ax.set_xticks([0, 1], ["easy courses", "hard courses\n(built from table)"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(0, 105)
    ax.text(0.98, 0.95, "■ Q-table", color=ORANGE, transform=ax.transAxes, ha="right", fontweight="bold", fontsize=13)
    ax.text(0.98, 0.86, "■ DQN", color=MUTED, transform=ax.transAxes, ha="right", fontsize=13)
    better(ax, "higher is better: jumps landed in a row, %")
    save(f, "hard-maps")


if __name__ == "__main__":
    for fn in (plans_result, spiky, learning_curve, ceiling, waterfall, speed, two_ticks, tries, hard_maps):
        fn()
        print("drew", fn.__name__)
