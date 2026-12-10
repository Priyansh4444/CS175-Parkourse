from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase

from .ceiling import longest_chain, solo
from .env import ParkourEnv, Seen
from .hill import Learner, Variant
from .jumps import write_platforms
from .plans import PlanEnv
from .test_deep import HOPS


class CeilingTest(TestCase):
    def test_search_lands_every_easy_hop(self) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "hops.csv"
            write_platforms(path, HOPS)
            env = PlanEnv(ParkourEnv([HOPS], str(path)))
            try:
                found = longest_chain(env, 0)
                self.assertEqual(found, {"ceiling": 3, "jumps": 3})
                for jump in solo(env, 0, 1):
                    self.assertGreater(jump["working"], 0)
            finally:
                env.close()


class HillVariantTest(TestCase):
    def test_names_turn_into_switches(self) -> None:
        self.assertEqual(Variant.parse("base"), Variant())
        self.assertEqual(Variant.parse("nogo-lcb"), Variant(nogo=True, lcb=True))
        with self.assertRaises(ValueError):
            Variant.parse("nogo-turbo")

    def test_nogo_drops_a_third_of_the_plans(self) -> None:
        self.assertEqual(len(Variant(nogo=True).allowed()), 100)

    def test_finer_gap_bins(self) -> None:
        seen = Seen(1, gap=2.6, rise=0, to_edge=0.5, ahead=3.6, speed=0, up_speed=0)
        self.assertEqual(Variant().row(seen)[1], 5)  # half blocks
        self.assertEqual(Variant(gap10=True).row(seen)[1], 26)

    def test_lcb_prefers_the_well_tried_plan_when_playing(self) -> None:
        r = Variant().row(
            Seen(1, gap=2, rise=0, to_edge=0.5, ahead=3, speed=0, up_speed=0)
        )
        picks = list[int]()
        for variant in (Variant(lcb=True), Variant()):
            learner = Learner(variant, Random(0))
            for _ in range(25):
                learner.learn(r, 0, 80.0, None)  # tried often, a bit worse
            learner.learn(r, 1, 90.0, None)  # tried once, looks better
            picks.append(learner.choose(r, explore=False))
        self.assertEqual(picks, [0, 1])


class ParallelMergeTest(TestCase):
    def test_scores_average_by_new_tries_and_visits_add(self) -> None:
        from experiments.e05_parallel_table.parallel import Rows, merge

        from .plan_learn import Row

        learner = Learner(Variant(), Random(0))
        r: Row = (1, 2, 0, 1, 1, 0, 0, 0)
        learner.table[r] = [10.0] + [None] * 149
        learner.visits[r] = [4] + [0] * 149
        one: Rows = {r: ([20.0, 5.0] + [None] * 148, [1, 2] + [0] * 148)}
        two: Rows = {r: ([40.0, None] + [None] * 148, [3, 0] + [0] * 148)}
        merged = merge(learner, [one, two])
        self.assertEqual(learner.table[r][0], (20 * 1 + 40 * 3) / 4)
        self.assertEqual(learner.table[r][1], 5.0)
        self.assertIsNone(learner.table[r][2])
        self.assertEqual(learner.visits[r][:3], [8, 2, 0])
        self.assertEqual(set(merged), {r})
