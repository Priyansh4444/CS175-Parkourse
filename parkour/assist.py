"""Find and execute a first-jump recovery routine for a known starting pose."""

import json
import subprocess
from dataclasses import astuple
from typing import IO

from scripts.smoke import array_items, decode_frame

from .courses import Course
from .q_learning import Action
from .rewards import MAX_STEPS, Outcome, Platform, outcome
from .train import ROOT, request


def plan_jump(map_number: str, course: Course) -> list[tuple[Action, int]]:
    case = {"start": course.start, "yaw": course.yaw, "target": astuple(course.target)}
    result = subprocess.run(
        ["node", "src/jump-plan.ts", map_number, json.dumps([case])],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    (steps,) = json.loads(result.stdout)
    if steps is None:
        raise RuntimeError(f"No simulated landing sequence for map {map_number}")
    return [(Action(move), int(ticks)) for move, ticks in steps]


def run_plan(
    stdin: IO[str], stdout: IO[str], course: Course, plan: list[tuple[Action, int]]
) -> tuple[Outcome, int]:
    request(stdin, stdout, {"op": "reset", "start": course.start, "yaw": course.yaw})
    return execute_plan(stdin, stdout, course.target, plan)


def execute_plan(
    stdin: IO[str], stdout: IO[str], target: Platform, plan: list[tuple[Action, int]]
) -> tuple[Outcome, int]:
    """Send a fixed movement sequence from the current pose without replanning."""
    decisions = 0
    for action, ticks in plan:
        while ticks:
            batch = min(ticks, 2)
            frames = array_items(
                request(stdin, stdout, {"op": "step", "action": action, "ticks": batch})
            )
            decisions += 1
            for frame in frames:
                result = outcome(decode_frame(frame), target, 0)
                if result is not Outcome.RUNNING:
                    return result, decisions
            if decisions == MAX_STEPS:
                return Outcome.TIMEOUT, decisions
            ticks -= batch
    return Outcome.TIMEOUT, decisions
