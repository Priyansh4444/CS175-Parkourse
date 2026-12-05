"""A tile-coded Q-table shared by every jump.

Each decision looks up several coarse, overlapping grids ("tiles") over the
jump-frame features instead of one fine grid. An action's value is the mean of
its rows in those tiles, and an update moves every active row by the same
amount. Nearby states share tiles, so a state the bot has never visited still
gets the values of its neighbors: this is still a table, but it generalizes.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from math import floor
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast

from .jumps import Features, JumpFrame, on_takeoff
from .q_learning import ACTIONS
from .rewards import Frame

Key = tuple[int, ...]
"""(grounded, tile index, *bins)."""
Keys = tuple[Key, ...]
Table = dict[Key, list[float]]
ReadTable = Mapping[Key, Sequence[float]]
Tile = tuple[tuple[int, ...], tuple[float, ...], float]
"""Feature columns, bin widths, and the grid offset in bins."""

GROUNDED_TILES: tuple[Tile, ...] = (
    ((0, 1, 2, 4), (0.45, 0.85, 0.065, 0.24), 0.00),
    ((0, 1, 2, 4), (0.45, 0.85, 0.065, 0.24), 0.50),
    ((0, 1, 2, 4, 5, 6), (0.75, 1.20, 0.09, 0.37, 0.45, 0.11), 0.23),
)
"""On the takeoff platform: distance to target, height, forward speed, distance
to the takeoff edge, and in the third tile the sideways margin and speed."""
AIR_TILES: tuple[Tile, ...] = (
    ((0, 1, 2, 3), (0.45, 0.55, 0.065, 0.085), 0.00),
    ((0, 1, 2, 3), (0.45, 0.55, 0.065, 0.085), 0.50),
    ((0, 1, 2, 3, 5, 6), (0.75, 0.85, 0.09, 0.125, 0.48, 0.11), 0.23),
)
"""In the air: vertical speed replaces the distance to the takeoff edge."""

STEP_SIZE = 0.16
DISCOUNT = 0.97
REPLAYS = 4
"""Backward replays of each landing episode, so the +100 reaches the run-up."""
FORMAT = "parkour-tiles-v1"


def bins(features: Features, tile: Tile) -> tuple[int, ...]:
    columns, widths, shift = tile
    return tuple(
        floor(features[column] / width + shift + 1e-8)
        for column, width in zip(columns, widths, strict=True)
    )


Ranges = dict[tuple[int, int], tuple[float, float]]
"""(grounded, feature column) -> the interval the backbone tile clips that feature to."""
BACKBONE: dict[int, tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...]]] = {
    1: ((4, 2, 1), (0.30, 0.08, 3.0), (0.5, 0.5, 0.0)),
    0: ((0, 2, 3, 1), (0.90, 0.10, 0.30, 3.0), (0.5, 0.5, 0.5, 0.0)),
}
"""A fourth, very coarse tile: grounded it reads the distance to the takeoff
edge, forward speed and height; airborne the distance to the target, forward
and vertical speed and height. Height bins of 3 blocks group drops of
+1..0, -1..-3 and -4..-6. Features are clipped to the range the base table has
visited, so a state outside it still lands in a populated backbone row."""


def encode(frame: Frame, view: JumpFrame, ranges: Ranges | None = None) -> Keys:
    """Return the decision's tile keys, plus the backbone key when `ranges` is given."""
    features = view.features(frame)
    grounded = on_takeoff(frame, view.jump)
    tiles = GROUNDED_TILES if grounded else AIR_TILES
    keys = tuple(
        (int(grounded), index, *bins(features, tile))
        for index, tile in enumerate(tiles)
    )
    if ranges is None:
        return keys
    columns, widths, shifts = BACKBONE[int(grounded)]
    clipped = [
        min(max(value, ranges[int(grounded), c][0]), ranges[int(grounded), c][1])
        if (int(grounded), c) in ranges
        else value
        for c, value in enumerate(features)
    ]
    backbone = tuple(
        floor(clipped[c] / width + shift + 1e-8)
        for c, width, shift in zip(columns, widths, shifts, strict=True)
    )
    return (*keys, (int(grounded), len(tiles), *backbone))


def clip_ranges(table: ReadTable) -> Ranges:
    """Per (grounded, feature): the interval whose bins every tile using it has visited.

    Computed from a table trained without the backbone tile.
    """
    ranges: Ranges = {}
    for grounded, tiles in ((1, GROUNDED_TILES), (0, AIR_TILES)):
        for index, (columns, widths, shift) in enumerate(tiles):
            seen = [key[2:] for key in table if key[0] == grounded and key[1] == index]
            if not seen:
                raise ValueError(f"The table has no rows for tile {grounded, index}")
            for i, (column, width) in enumerate(zip(columns, widths, strict=True)):
                low = (min(b[i] for b in seen) - shift) * width
                high = (max(b[i] for b in seen) + 1 - shift) * width
                old = ranges.get((grounded, column))
                ranges[grounded, column] = (
                    (low, high)
                    if old is None
                    else (max(old[0], low), min(old[1], high))
                )
    return {k: (low + 1e-6, high - 1e-6) for k, (low, high) in ranges.items()}


def ranges_to_json(ranges: Ranges) -> list[list[float]]:
    return [[g, c, low, high] for (g, c), (low, high) in sorted(ranges.items())]


def ranges_from_json(saved: object) -> Ranges | None:
    if not isinstance(saved, list):
        return None
    rows = cast(list[list[float]], saved)
    return {(int(g), int(c)): (low, high) for g, c, low, high in rows}


class Neighbors:
    """Fill rows the table has never seen from the nearest rows it has.

    Used only when playing a frozen table, never in training. An unseen key
    takes the mean row of the populated keys in the same tile that differ only
    in the height bin, at the smallest height difference. If no such key exists
    it takes the nearest populated key in the same tile by L1 distance over all
    bins. Without this, a decision whose keys are all unseen scores every
    action 0 and picks a button at random.
    """

    def __init__(self, table: ReadTable) -> None:
        self.groups: dict[Key, list[tuple[Key, Sequence[float]]]] = {}
        for key, row in table.items():
            self.groups.setdefault(key[:2], []).append((key[2:], row))
        self.cache: dict[Key, list[float]] = {}

    def row(self, key: Key) -> list[float]:
        hit = self.cache.get(key)
        if hit is None:
            hit = self.cache[key] = self._fill(key)
        return hit

    def _fill(self, key: Key) -> list[float]:
        grounded, tile = key[:2]
        group = self.groups.get(key[:2])
        if not group:
            return [0.0] * len(ACTIONS)
        if tile == len(GROUNDED_TILES):
            columns = BACKBONE[grounded][0]
        else:
            columns = (GROUNDED_TILES if grounded else AIR_TILES)[tile][0]
        height = columns.index(1)
        want = key[2:]
        near = nearest(
            (abs(bins[height] - want[height]), row)
            for bins, row in group
            if all(
                a == b
                for i, (a, b) in enumerate(zip(bins, want, strict=True))
                if i != height
            )
        )
        if near:
            return near
        return nearest(
            (sum(abs(a - b) for a, b in zip(bins, want, strict=True)), row)
            for bins, row in group
        )


def nearest(candidates: Iterable[tuple[int, Sequence[float]]]) -> list[float]:
    """The mean row of the candidates at the smallest distance ([] if none)."""
    best: int | None = None
    rows: list[Sequence[float]] = []
    for distance, row in candidates:
        if best is None or distance < best:
            best, rows = distance, [row]
        elif distance == best:
            rows.append(row)
    return [sum(column) / len(rows) for column in zip(*rows, strict=True)]


def values(
    table: ReadTable, keys: Keys, fallback: Neighbors | None = None
) -> list[float]:
    """Each action's value: the mean of its rows over the active keys.

    A key the table has never seen counts as a row of zeros, or as its
    neighbors' row when a `fallback` is given.
    """
    if fallback is not None and not all(key in table for key in keys):
        rows = [table[key] if key in table else fallback.row(key) for key in keys]
        return [sum(column) / len(keys) for column in zip(*rows, strict=True)]
    rows = [table[key] for key in keys if key in table]
    if not rows:
        return [0.0] * len(ACTIONS)
    return [sum(column) / len(keys) for column in zip(*rows, strict=True)]


def update(
    table: Table, keys: Keys, action: int, reward: float, after: Keys | None
) -> None:
    """One Q-learning step. `after` is None when the transition ended the jump."""
    future = 0.0 if after is None else max(values(table, after))
    delta = STEP_SIZE * (reward + DISCOUNT * future - values(table, keys)[action])
    for key in keys:
        table.setdefault(key, [0.0] * len(ACTIONS))[action] += delta


def average(tables: Sequence[ReadTable]) -> Table:
    """Key-wise mean of several tables; a table without a key counts as zeros.

    The values of the average equal the average of each table's values, so
    the merged table acts like a vote weighted by each table's confidence.
    """
    merged: Table = {}
    union: set[Key] = set()
    for table in tables:
        union.update(table)
    for key in sorted(union):
        rows = [table[key] for table in tables if key in table]
        merged[key] = [sum(column) / len(tables) for column in zip(*rows, strict=True)]
    return merged


def save(path: Path, table: ReadTable, meta: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT,
        **meta,
        "actions": [str(action) for action in ACTIONS],
        "q": [[list(key), list(row)] for key, row in table.items()],
    }
    with NamedTemporaryFile(
        "w", encoding="utf8", dir=path.parent, delete=False, suffix=".tmp"
    ) as output:
        json.dump(payload, output, separators=(",", ":"))
        output.write("\n")
    Path(output.name).replace(path)


def load(path: Path) -> tuple[Table, dict[str, object]]:
    saved = json.loads(path.read_text(encoding="utf8"))
    if saved.get("format") != FORMAT or saved.get("actions") != [
        str(action) for action in ACTIONS
    ]:
        raise ValueError(f"{path} is not a {FORMAT} table")
    table: Table = {tuple(key): list(row) for key, row in saved.pop("q")}
    return table, saved
