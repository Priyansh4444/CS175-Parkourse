"""The Q-table: round what the bot sees into a row, then keep one score per button.

Every measurement is cut into boxes of a fixed width, like a ruler with thick
marks. Nearby moments land in the same row, so what the bot learns on one
practice jump is reused on every jump that looks the same.

On the ground a row is (1, gap, rise, to_edge, speed): "how far is the jump,
how high, how close am I to the edge, how fast am I going". In the air it is
(0, ahead, rise, speed, going_up): "how far is the landing block, how high
above it am I, how fast, am I still rising".
"""

import json
from math import floor
from pathlib import Path
from random import Random

from .env import BUTTONS, Seen

GAP_BOX = 0.5  # blocks
RISE_BOX = 0.5  # blocks
EDGE_BOX = 0.25  # blocks; a sprint covers about 0.56 blocks per two-tick step
AHEAD_BOX = 0.5  # blocks
SPEED_BOX = 0.05  # blocks per tick; walking is box 4, sprinting box 5

Row = tuple[int, ...]


def box(value: float, width: float, lowest: int, highest: int) -> int:
    """Which box of `width` the value falls in, clamped to [lowest, highest]."""
    return min(max(floor(value / width), lowest), highest)


def row(seen: Seen) -> Row:
    speed = box(seen.speed, SPEED_BOX, -4, 12)
    if seen.on_ground:
        return (
            1,
            box(seen.gap, GAP_BOX, 0, 12),
            box(seen.rise, RISE_BOX, -14, 4),
            box(seen.to_edge, EDGE_BOX, -2, 16),
            speed,
        )
    return (
        0,
        box(seen.ahead, AHEAD_BOX, -4, 14),
        box(seen.rise, RISE_BOX, -14, 6),
        speed,
        int(seen.up_speed > 0),
    )


class QTable:
    """A dictionary from row to one score per button. Unseen rows score 0."""

    def __init__(self, scores: dict[Row, list[float]] | None = None) -> None:
        self.scores = scores or {}

    def get(self, r: Row) -> list[float]:
        return self.scores.get(r, [0.0] * len(BUTTONS))

    def best_button(self, r: Row, rng: Random) -> int:
        """The highest-scoring button. Ties, like an unseen row, pick at random."""
        scores = self.get(r)
        best = max(scores)
        return rng.choice([b for b, s in enumerate(scores) if s == best])

    def learn(
        self,
        r: Row,
        button: int,
        reward: float,
        next_row: Row | None,
        alpha: float,
        gamma: float,
    ) -> None:
        """Q-learning: nudge the score toward reward + gamma * best next score.

        next_row is None only after a fall: nothing comes next, so no future
        score is added. A time-out still passes the next row.
        """
        future = 0.0 if next_row is None else gamma * max(self.get(next_row))
        scores = self.scores.setdefault(r, [0.0] * len(BUTTONS))
        scores[button] += alpha * (reward + future - scores[button])

    def copy(self) -> "QTable":
        return QTable({r: list(s) for r, s in self.scores.items()})

    def save(self, path: Path, notes: dict[str, object]) -> None:
        rows = {",".join(map(str, r)): v for r, v in self.scores.items()}
        path.write_text(
            json.dumps({"notes": notes, "buttons": list(BUTTONS), "rows": rows})
        )

    @classmethod
    def load(cls, path: Path) -> "QTable":
        saved = json.loads(path.read_text())
        if saved["buttons"] != list(BUTTONS):
            raise ValueError(f"{path} was saved with different buttons")
        rows: dict[str, list[float]] = saved["rows"]
        return cls({tuple(int(n) for n in k.split(",")): v for k, v in rows.items()})
