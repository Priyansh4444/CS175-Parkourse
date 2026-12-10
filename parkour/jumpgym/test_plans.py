from math import atan2, degrees
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase

from ..courses import facing
from ..rewards import Platform
from .env import ParkourEnv, Seen, aim
from .jumps import write_platforms
from .plan_learn import Table, choose, learn, row
from .plans import (
    AIMED_PLANS,
    AT_ONCE,
    FARTHEST,
    KEEP,
    PLANS,
    Plan,
    PlanEnv,
    button,
    first_phase,
)

STANDING = Seen(
    on_ground=1, gap=3, rise=0, to_edge=0.8, ahead=4.3, speed=0, up_speed=0, behind=1.0
)
FLYING_OVER = Seen(
    on_ground=0, gap=3, rise=-0.5, to_edge=-3.2, ahead=0.3, speed=0.3, up_speed=-0.2
)


class PlanButtonTest(TestCase):
    def test_keep_runs_then_jumps_at_the_chosen_distance(self) -> None:
        plan = Plan(KEEP, "run", 0.45, "go")
        self.assertEqual(button(plan, STANDING), ("run", "go"))
        near = STANDING._replace(to_edge=0.3)
        self.assertEqual(button(plan, near), ("run_jump", "go"))
        self.assertEqual(
            button(Plan(KEEP, "run", AT_ONCE, "go"), STANDING)[0], "run_jump"
        )

    def test_runup_stops_backs_up_stops_then_goes(self) -> None:
        plan = Plan(1.6, "run", 0.3, "go")
        phase = first_phase(plan)
        moving = STANDING._replace(speed=0.25)
        self.assertEqual(button(plan, moving, phase), ("sneak", "stop"))
        self.assertEqual(button(plan, STANDING, "stop"), ("back", "back"))
        backing = STANDING._replace(to_edge=1.2, speed=-0.1)
        self.assertEqual(button(plan, backing, "back"), ("back", "back"))
        far = STANDING._replace(to_edge=1.7, speed=-0.1)
        self.assertEqual(button(plan, far, "back"), ("sneak", "halt"))
        self.assertEqual(button(plan, far._replace(speed=0), "halt"), ("run", "go"))

    def test_backing_up_stops_short_of_the_back_edge(self) -> None:
        cramped = STANDING._replace(behind=-0.3)
        self.assertEqual(
            button(Plan(FARTHEST, "run", 0.3, "go"), cramped, "back")[1], "go"
        )

    def test_on_the_landing_lip_steps_forward(self) -> None:
        lip = STANDING._replace(to_edge=-2.8)
        self.assertEqual(button(Plan(KEEP, "run", 0.3, "go"), lip)[0], "walk")

    def test_in_the_air_stop_lets_go_only_over_the_landing_block(self) -> None:
        self.assertEqual(button(Plan(KEEP, "run", 0.3, "stop"), FLYING_OVER)[0], "idle")
        self.assertEqual(button(Plan(KEEP, "run", 0.3, "go"), FLYING_OVER)[0], "run")
        brake = Plan(KEEP, "walk", 0.3, "brake")
        self.assertEqual(button(brake, FLYING_OVER)[0], "back")
        short = FLYING_OVER._replace(to_edge=-1.0)  # still over the gap
        self.assertEqual(button(brake, short)[0], "walk")

    def test_one_step_plays_a_whole_jump(self) -> None:
        course = [
            Platform(0, 1, 0, 1, 0),
            Platform(0, 1, 2, 5, 0),
            Platform(0, 1, 6, 9, 0),
        ]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hops.csv"
            write_platforms(path, course)
            env = PlanEnv(ParkourEnv([course], str(path)))
            try:
                env.reset()
                _, reward, terminated, _, info = env.step(
                    PLANS.index(Plan(KEEP, "run", AT_ONCE, "stop"))
                )
                self.assertTrue(info["landed"])
                self.assertFalse(terminated)
                self.assertGreater(reward, 90)  # +100, minus one per two ticks
            finally:
                env.close()


class PlanLearnTest(TestCase):
    def test_rows_ignore_where_on_the_map_the_jump_is(self) -> None:
        self.assertEqual(row(STANDING), (1, 6, 0, 1, 2, 1, 0, 0))

    def test_untried_plans_are_explored_but_never_used_in_tests(self) -> None:
        table: Table = {(0,): [None] * len(PLANS)}
        table[(0,)][3] = 5.0
        self.assertNotEqual(choose(table, (0,), Random(1), explore=True), 3)
        self.assertEqual(choose(table, (0,), Random(1), explore=False), 3)

    def test_new_arrivals_borrow_the_jump_shape_scores(self) -> None:
        table: Table = {}
        learn(table, (1, 6, 0, 1, 1, 1, 0, 0), 4, reward=99, next_row=None)
        moving = (1, 6, 0, 1, 1, 2, 3, 0)
        self.assertEqual(choose(table, moving, Random(1), explore=False), 4)

    def test_first_result_is_kept_then_nudged(self) -> None:
        table: Table = {(1,): [10.0] * len(PLANS)}
        learn(table, (0,), 2, reward=99, next_row=(1,))
        self.assertAlmostEqual(table[(0,)][2] or 0, 99 + 0.9 * 10)
        learn(table, (0,), 2, reward=-101, next_row=None)
        self.assertAlmostEqual(table[(0,)][2] or 0, 108 + 0.1 * (-101 - 108))


class AimTest(TestCase):
    def test_near_aims_at_the_closest_part_of_the_landing_block(self) -> None:
        landing = Platform(4, 5, 0, 1, 0)  # x 4..5, z 0..1
        start = (0.5, 1.0, 2.5)  # off to the side, past the block's far z edge
        centre, near = aim(start, landing, None), aim(start, landing, 0.05)
        self.assertAlmostEqual(centre, facing(start, landing))
        # Near aims at (4.05, 0.95): flatter toward +x than the centre (4.5, 0.5).
        self.assertAlmostEqual(near, degrees(atan2(-(4.05 - 0.5), 0.95 - 2.5)))
        self.assertNotAlmostEqual(near, centre)

    def test_aimed_plans_double_the_plans(self) -> None:
        self.assertEqual(len(AIMED_PLANS), 2 * len(PLANS))
        self.assertEqual(AIMED_PLANS[: len(PLANS)], PLANS)
        self.assertTrue(all(p.aim == "near" for p in AIMED_PLANS[len(PLANS) :]))
