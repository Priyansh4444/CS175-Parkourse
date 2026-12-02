import json
from io import StringIO
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase

from .grounded import (
    ROUTINES,
    Routine,
    State,
    Table,
    aim,
    choose,
    encode,
    episode_return,
    greedy_policy,
    learn,
    load,
    run_live,
    save,
    tabular_chooser,
)
from .layouts import (
    Jump,
    Layout,
    blocks_of,
    course_layout,
    encyclopedia,
    training_grid,
    two_block_layout,
)
from .rewards import Platform


def rotated(layout: Layout) -> Layout:
    """The same jump turned 90 degrees: +z becomes +x."""

    def turn(p: Platform) -> Platform:
        return Platform(
            min_x=p.min_z,
            max_x=p.max_z,
            min_z=1 - p.max_x,
            max_z=1 - p.min_x,
            top_y=p.top_y,
        )

    x, y, z = layout.pose
    start, target = turn(layout.start), turn(layout.target)
    return Layout(layout.name, start, target, (z, y, -x + 1), blocks_of(start, target))


class GroundedTest(TestCase):
    def test_rotating_a_jump_keeps_its_state(self) -> None:
        jump = two_block_layout("4>2-1", 4, 2, -1)
        turned = rotated(jump)
        self.assertEqual(encode(jump.pose, jump), encode(turned.pose, turned))
        # The bot faces each target; only the yaw differs, by the 90 degree turn.
        self.assertAlmostEqual(
            (aim(jump.pose, jump.target) - aim(turned.pose, turned.target)) % 360, 90
        )

    def test_state_reads_the_jump_along_the_aim_line(self) -> None:
        jump = two_block_layout("3", 3, 0, 0)
        # Half a block to the edge, three empty blocks, one block of landing, level.
        self.assertEqual(
            encode(jump.pose, jump), State(edge=40, back=2, gap=6, depth=2, rise=0)
        )
        deep = two_block_layout("10-23", 10, 0, -23)
        self.assertEqual(encode(deep.pose, deep).rise, -6)

    def test_routine_has_no_midair_phases_beyond_its_fixed_timings(self) -> None:
        self.assertEqual(
            Routine(back=4, run=0, air=8).steps(),
            [("back", 4), ("run_jump", 1), ("run", 8), ("idle", 60)],
        )
        self.assertEqual(len(ROUTINES), 5 * 15 * 11)

    def test_values_are_sample_averages_and_unseen_states_return_none(self) -> None:
        table: Table = {}
        state = State(1, 2, 3, 4, 0)
        self.assertIsNone(choose(table, state, Random(0)))
        learn(table, state, 7, episode_return("landed", 20))
        learn(table, state, 7, episode_return("fell", 10))
        self.assertEqual(table[state][0][7], (90 + -105) / 2)
        learn(table, state, 3, episode_return("landed", 20))
        self.assertEqual(choose(table, state, Random(0)), 3)

    def test_live_run_chooses_once_from_the_grounded_reset(self) -> None:
        layout = course_layout("1")
        state = encode(layout.pose, layout)
        values = [-1.0] * len(ROUTINES)
        values[ROUTINES.index(Routine(0, 2, 2))] = 50.0
        table: Table = {state: (values, [1] * len(ROUTINES))}
        ground = {
            "position": list(layout.pose),
            "velocity": [0, 0, 0],
            "on_ground": True,
        }
        air = {**ground, "position": [19.5, -6.5, 12], "on_ground": False}
        landed = {**ground, "position": [19.5, -6, 13.5]}
        replies = [ground, [ground, ground], [air], [air, landed]]
        requests = StringIO()
        result = run_live(
            requests,
            StringIO("".join(json.dumps({"result": r}) + "\n" for r in replies)),
            layout,
            layout.pose,
            tabular_chooser(greedy_policy(table), layout),
        )
        self.assertEqual(result, ("landed", Routine(0, 2, 2)))
        sent = [json.loads(line) for line in requests.getvalue().splitlines()]
        self.assertEqual([m["op"] for m in sent], ["reset", "step", "step", "step"])
        self.assertEqual(
            [m.get("action") for m in sent[1:]], ["run", "run_jump", "run"]
        )

    def test_checkpoint_round_trip(self) -> None:
        table: Table = {
            State(1, 2, 3, 1, 0): ([0.5] * len(ROUTINES), [2] * len(ROUTINES))
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / "g.json"
            save(table, path, seed=17)
            self.assertEqual(load(path), table)

    def test_training_grid_never_contains_an_encyclopedia_jump(self) -> None:
        held_out = {encyclopedia_key(j) for j, _ in encyclopedia()}
        self.assertEqual(len(held_out), 65)
        for layout in training_grid():
            self.assertNotIn(layout_key(layout), held_out)


def encyclopedia_key(jump: Jump) -> tuple[int, int, int]:
    return (jump.gap, jump.side, jump.rise)


def layout_key(layout: Layout) -> tuple[int, int, int]:
    t = layout.target
    return (int(t.min_z) - 1, int(t.min_x), int(t.top_y) - 1)
