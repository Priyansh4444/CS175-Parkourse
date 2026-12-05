"""A tile-coded Q-table shared by every jump.

Each decision looks up several coarse, overlapping grids ("tiles") over the
jump-frame features instead of one fine grid. An action's value is the mean of
its rows in those tiles, and an update moves every active row by the same
amount. Nearby states share tiles, so a state the bot has never visited still
gets the values of its neighbors: this is still a table, but it generalizes.
"""

import json
from collections.abc import Mapping, Sequence
from math import floor
from pathlib import Path
from tempfile import NamedTemporaryFile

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


def encode(frame: Frame, view: JumpFrame) -> Keys:
    features = view.features(frame)
    grounded = on_takeoff(frame, view.jump)
    tiles = GROUNDED_TILES if grounded else AIR_TILES
    return tuple(
        (int(grounded), index, *bins(features, tile))
        for index, tile in enumerate(tiles)
    )


def values(table: ReadTable, keys: Keys) -> list[float]:
    """Each action's value: the mean of its rows over the active keys.

    A key the table has never seen counts as a row of zeros.
    """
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
