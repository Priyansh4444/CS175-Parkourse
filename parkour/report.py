"""Turn results/runs/ into every table in the READMEs. Nothing else writes numbers.

    python -m parkour.report          rewrite the tables
    python -m parkour.report --check  fail if a table is stale or a run is incomplete

A run counts only if it has exactly one row for every test case splits.py
defines for its suite. A short, padded, or duplicated run stops the report.
Each learner is scored against the same ceiling: the starts some routine can
land from.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .experiments import LEARNERS, LIVE, OFFLINE, RUNS
from .splits import MAPS, SUITES, Case, live_cases
from .train import ROOT

OUTCOMES = {"landed", "fell", "timeout", "abstained"}
DIFFICULTIES = (
    "Easy",
    "Easy-Medium",
    "Medium",
    "Medium-Hard",
    "Hard",
    "Very Hard",
    "Insane",
)
TARGETS = {
    ROOT / "README.md": "summary",
    ROOT / "results" / "README.md": "results",
}


class IncompleteRun(Exception):
    pass


def read_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        raise IncompleteRun(f"{path.name} is missing. Run parkour.experiments.")
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def by_case(path: Path, cases: list[Case], field: str) -> dict[str, object]:
    """The run's value per case, after checking it covers exactly these cases."""
    rows = read_rows(path)
    ids = [str(r["case"]) for r in rows]
    expected = [c.id for c in cases]
    if sorted(ids) != sorted(expected):
        missing = len(set(expected) - set(ids))
        extra = len(ids) - len(set(ids)) + len(set(ids) - set(expected))
        raise IncompleteRun(f"{path.name}: {missing} cases missing, {extra} extra")
    values = {str(r["case"]): r[field] for r in rows}
    if field == "outcome" and not set(map(str, values.values())) <= OUTCOMES:
        raise IncompleteRun(f"{path.name}: unknown outcome")
    return values


def landed(outcomes: dict[str, object], ids: list[str]) -> int:
    return sum(outcomes[i] == "landed" for i in ids)


def pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.1f}%)" if d else "0/0"


def tables() -> dict[str, str]:
    maps = SUITES["maps"]()
    encyclopedia = SUITES["encyclopedia"]()
    names = [f"map {n}" for n in MAPS]
    per_map = {name: [c.id for c in maps if c.layout.name == name] for name in names}
    ceiling_maps = by_case(RUNS / "ceiling--maps.jsonl", maps, "reachable")
    ceiling_enc = by_case(
        RUNS / "ceiling--encyclopedia.jsonl", encyclopedia, "reachable"
    )

    head = "| Learner | Test is | " + " | ".join(n.title() for n in names) + " |"
    rule = "| --- | --- |" + " ---: |" * len(names)
    lines = ["**Simulator, first jump of each map (100 starts each)**", "", head, rule]
    for (learner, suite), relation in OFFLINE.items():
        if suite != "maps":
            continue
        out = by_case(RUNS / f"{learner}--maps.jsonl", maps, "outcome")
        row = " | ".join(f"{landed(out, per_map[n])}/100" for n in names)
        lines.append(f"| {LEARNERS[learner]} | {relation} | {row} |")
    reach = " | ".join(
        f"{sum(ceiling_maps[i] is True for i in per_map[n])}/100" for n in names
    )
    lines.append(f"| Ceiling: any routine lands | | {reach} |")

    lines += [
        "",
        "**Live Minecraft, first jump of each map (50 starts each)**",
        "",
        head,
        rule,
    ]
    for (learner, _), relation in LIVE.items():
        cells: list[str] = []
        for n in MAPS:
            cases = live_cases(n)
            out = by_case(RUNS / f"{learner}--live-map-{n}.jsonl", cases, "outcome")
            cells.append(f"{landed(out, [c.id for c in cases])}/50")
        lines.append(f"| {LEARNERS[learner]} | {relation} | {' | '.join(cells)} |")
    maps_table = "\n".join(lines)

    reachable = [c.id for c in encyclopedia if ceiling_enc[c.id] is True]
    lines = [
        f"**Simulator, the 65 encyclopedia block jumps, 30 starts each ({len(encyclopedia)} starts, {len(reachable)} reachable)**",
        "",
        "| Learner | Test is | Landed / reachable | Landed / all starts | Abstained | Landed when it chose a routine |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    by_difficulty: dict[str, dict[str, tuple[int, int]]] = {}
    for (learner, suite), relation in OFFLINE.items():
        if suite != "encyclopedia":
            continue
        out = by_case(RUNS / f"{learner}--encyclopedia.jsonl", encyclopedia, "outcome")
        counts = Counter(str(v) for v in out.values())
        chose = len(encyclopedia) - counts["abstained"]
        lines.append(
            f"| {LEARNERS[learner]} | {relation} | {pct(landed(out, reachable), len(reachable))}"
            f" | {pct(counts['landed'], len(encyclopedia))} | {counts['abstained']}"
            f" | {pct(counts['landed'], chose)} |"
        )
        by_difficulty[learner] = {
            d: (
                landed(
                    out,
                    [
                        c.id
                        for c in encyclopedia
                        if c.difficulty == d and ceiling_enc[c.id] is True
                    ],
                ),
                sum(
                    1
                    for c in encyclopedia
                    if c.difficulty == d and ceiling_enc[c.id] is True
                ),
            )
            for d in DIFFICULTIES
        }
    learners = list(by_difficulty)
    lines += [
        "",
        "| Difficulty (sheet) | " + " | ".join(LEARNERS[x] for x in learners) + " |",
        "| --- |" + " ---: |" * len(learners),
    ]
    for d in DIFFICULTIES:
        row = " | ".join(
            f"{by_difficulty[x][d][0]}/{by_difficulty[x][d][1]}" for x in learners
        )
        lines.append(f"| {d} | {row} |")
    encyclopedia_table = "\n".join(lines)
    return {
        "summary": maps_table
        + "\n\n"
        + encyclopedia_table.split("\n\n| Difficulty")[0],
        "results": "\n\n".join(
            [
                maps_table,
                curve_table(),
                encyclopedia_table,
                speed_table(),
                pathfinder_table(),
            ]
        ),
    }


def curve_table() -> str:
    """The maps Q-table scored after more and more training jumps."""
    rows = read_rows(RUNS / "curve--maps.jsonl")
    lines = [
        "**Grounded Q-table (maps): the same 300 test starts after more training**",
        "",
        "| Training jumps | Table rows | Landed |",
        "| ---: | ---: | ---: |",
    ]
    for r in rows:
        n = int(str(r["cases"]))
        lines.append(
            f"| {int(str(r['episodes'])):,} | {r['rows']} | {pct(int(str(r.get('landed', 0))), n)} |"
        )
    return "\n".join(lines)


def speed_table() -> str:
    path = RUNS / "speed.json"
    if not path.exists():
        raise IncompleteRun("speed.json is missing. Run results/bench_decisions.py.")
    speed = json.loads(path.read_text(encoding="utf8"))
    lines = [
        f"**Decision time on {speed['cpu']}** (median and 95th percentile)",
        "",
        "| Controller | Median | p95 |",
        "| --- | ---: | ---: |",
    ]
    for name, t in speed["rows"].items():
        lines.append(f"| {name} | {t['median_us']:,.1f} µs | {t['p95_us']:,.1f} µs |")
    return "\n".join(lines)


def pathfinder_table() -> str:
    lines = [
        "**mineflayer-pathfinder 2.4.5 on each map's nominal start (live)**",
        "",
        "| Map | Attempts | Landed | No path |",
        "| --- | ---: | ---: | ---: |",
    ]
    for n in MAPS:
        rows = read_rows(ROOT / "results" / "pathfinder" / f"map-{n}.jsonl")
        attempts = [r for r in rows if "attempt" in r]
        lines.append(
            f"| {n} | {len(attempts)} | {sum(r['outcome'] == 'landed' for r in attempts)}"
            f" | {sum(r['outcome'] == 'no path' for r in attempts)} |"
        )
    return "\n".join(lines)


def rewrite(text: str, name: str, body: str) -> str:
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if start not in text or end not in text:
        raise IncompleteRun(f"Missing the {start} and {end} markers")
    before, rest = text.split(start, 1)
    after = rest.split(end, 1)[1]
    return f"{before}{start}\n<!-- Generated by python -m parkour.report. Do not edit. -->\n\n{body}\n\n{end}{after}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    try:
        bodies = tables()
        stale: list[str] = []
        for path, name in TARGETS.items():
            old = path.read_text(encoding="utf8")
            new = rewrite(old, name, bodies[name])
            if new != old:
                stale.append(path.name)
                if not options.check:
                    path.write_text(new, encoding="utf8")
    except IncompleteRun as error:
        sys.exit(f"Report stopped: {error}")
    if options.check and stale:
        sys.exit(f"Stale tables in {', '.join(stale)}. Run python -m parkour.report.")
    print("Tables are up to date" if options.check else "Tables written")


if __name__ == "__main__":
    main()
