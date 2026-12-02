"""Training and testing never overlap, and the test starts never drift.

If a test here fails, a change touched what the learners are scored on. Fix the
change, or, if the test set really should change, update the pinned fingerprint
and rerun every experiment so all results use the new set.
"""

import json
import subprocess
from random import Random
from unittest import TestCase

from .layouts import course_layout, encyclopedia, shape, training_grid
from .routines import ROUTINES
from .splits import (
    EDGE_MARGIN,
    ENCYCLOPEDIA_STARTS,
    LIVE_TEST_STARTS,
    MAP_TEST_STARTS,
    MAPS,
    TEST_SEED,
    TRAIN_SEED,
    encyclopedia_cases,
    fingerprint,
    live_cases,
    map_cases,
    training_layouts,
    training_start,
)
from .train import ROOT

PINNED = {"maps": "309c1864d9900b85", "encyclopedia": "6eb85f234aa057c9"}


class SplitsTest(TestCase):
    def test_test_starts_are_pinned(self) -> None:
        self.assertEqual(fingerprint(map_cases()), PINNED["maps"])
        self.assertEqual(fingerprint(encyclopedia_cases()), PINNED["encyclopedia"])

    def test_test_sets_have_the_documented_sizes(self) -> None:
        self.assertEqual(len(map_cases()), len(MAPS) * MAP_TEST_STARTS)
        self.assertEqual(len(encyclopedia_cases()), 65 * ENCYCLOPEDIA_STARTS)
        for number in MAPS:
            live = live_cases(number)
            self.assertEqual(len(live), LIVE_TEST_STARTS)
            # Live starts are the first offline starts of the same map.
            offline = [c for c in map_cases() if c.layout.name == live[0].layout.name]
            self.assertEqual(
                [c.pose for c in live], [c.pose for c in offline[:LIVE_TEST_STARTS]]
            )
        for suite in (map_cases(), encyclopedia_cases()):
            ids = [c.id for c in suite]
            self.assertEqual(len(ids), len(set(ids)))

    def test_every_test_start_stands_on_its_block(self) -> None:
        for case in map_cases() + encyclopedia_cases():
            s, (x, _, z) = case.layout.start, case.pose
            self.assertTrue(
                s.min_x + EDGE_MARGIN - 1e-9 <= x <= s.max_x - EDGE_MARGIN + 1e-9
            )
            self.assertTrue(
                s.min_z + EDGE_MARGIN - 1e-9 <= z <= s.max_z - EDGE_MARGIN + 1e-9
            )

    def test_training_never_sees_a_test_layout(self) -> None:
        encyclopedia_shapes = {shape(layout) for _, layout in encyclopedia()}
        map_shapes = {shape(course_layout(n)) for n in MAPS}
        grid_shapes = {shape(layout) for layout in training_grid()}
        self.assertEqual(len(encyclopedia_shapes), 65)
        self.assertFalse(grid_shapes & encyclopedia_shapes)
        self.assertFalse(grid_shapes & map_shapes)

    def test_training_and_testing_draw_different_starts(self) -> None:
        self.assertNotEqual(TRAIN_SEED, TEST_SEED)
        tests = {c.pose for c in map_cases() + encyclopedia_cases()}
        rng = Random(TRAIN_SEED)
        for name in ("maps", "grid"):
            layouts = training_layouts(name)
            for _ in range(20000):
                pose = training_start(name, rng.choice(layouts), rng)
                self.assertNotIn(pose, tests - {c.layout.pose for c in map_cases()})

    def test_python_and_typescript_list_the_same_routines(self) -> None:
        script = (
            'import { ROUTINES } from "./src/trajectory.ts";'
            "console.log(JSON.stringify(ROUTINES.map((r) => [r.back, r.run, r.air])));"
        )
        out = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        self.assertEqual([tuple(r) for r in json.loads(out)], list(ROUTINES))
