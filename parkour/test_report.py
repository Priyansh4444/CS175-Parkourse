"""Every number in the READMEs matches results/runs/, and every run is complete.

This fails when someone edits a results table by hand, when a run is missing
cases, or when the data changed without rerunning python -m parkour.report.
"""

from unittest import TestCase

from .report import TARGETS, rewrite, tables


class ReportTest(TestCase):
    def test_readme_tables_match_the_runs(self) -> None:
        bodies = tables()
        for path, name in TARGETS.items():
            text = path.read_text(encoding="utf8")
            with self.subTest(file=path.name):
                self.assertEqual(rewrite(text, name, bodies[name]), text)
