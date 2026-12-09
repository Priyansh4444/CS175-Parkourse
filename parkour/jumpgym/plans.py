"""Jump plans: choose once per jump instead of once every two ticks.

A plan is four choices a parkour player makes before a jump:

- runup: keep the landing speed and go now, or stop, back up until this
  many blocks from the edge (as far as the block allows), and stop again.
  Stopping turns every landing, fast or slow, into the same standing start.
- pace: sprint (long gaps) or walk (short gaps, less overshoot)
- takeoff: how close to the edge to jump (blocks), or jump at once
- air: once over the landing block, keep going, let go, or press back

The plan then presses the same seven buttons as before, but every tick
(PlanEnv sets step_ticks = 1), looking at the landing block. Nothing in a
plan knows which map, jump or direction it is on; the Q-table learns which
plan suits which situation.

PlanEnv is a Gymnasium wrapper where one step plays one whole plan, from
standing (or landing) on one block until the bot lands on the next, falls,
or runs out of steps.
"""

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from .env import BUTTONS, Observation, ParkourEnv, Seen

AT_ONCE = 9.0
"""A takeoff distance so large that the bot jumps on its first grounded step."""

KEEP = -1.0
"""A runup that keeps the landing speed: no stopping, no backing up."""

FARTHEST = 9.0
"""A runup that backs up as far as the block allows."""

STOPPED = 0.03
"""Blocks per tick: below this, forward and sideways, the bot counts as stopped."""

ROOM = -0.25
"""Stop backing up before the bot's centre is this far past the back edge.
Negative: like a real player, the centre may hang off the back a little,
since the body (BODY either side) still stands on the block."""

CARRY = 4
"""Ticks of backward speed allowed for when deciding to back up once more."""

NEAR = 0.05
"""Aiming "near": look at the closest point of the landing block that is this
far inside its edges (a landing counts once the centre is on the block)."""

BODY = 0.3
"""Half the player's width: the body still touches a block whose edge is this
far from the bot's centre."""


@dataclass(frozen=True)
class Plan:
    runup: float  # KEEP, or blocks from the edge to back up to (after stopping)
    pace: str  # "run" (sprint) or "walk"
    takeoff: float  # jump once this close to the edge, in blocks
    air: str  # over the landing block: "go" keep pressing, "stop" let go, "brake" press back
    aim: str = "centre"  # look at the landing block's "centre", or its "near" part


PLANS = tuple(
    Plan(runup, pace, takeoff, air)
    for runup in (KEEP, 0.0, 0.8, 1.6, FARTHEST)
    for pace in ("run", "walk")
    # Negative: the centre is past the edge. At -0.5 the bot usually runs off
    # the edge without jumping, which suits short drops.
    for takeoff in (AT_ONCE, 0.5, 0.0, -0.25, -0.5)
    for air in ("go", "stop", "brake")
)


AIMED_PLANS = PLANS + tuple(
    Plan(p.runup, p.pace, p.takeoff, p.air, "near") for p in PLANS
)
"""The 150 plans looking at the landing centre, then the same 150 aiming near."""


def stopped(seen: Seen) -> bool:
    return (
        bool(seen.on_ground) and abs(seen.speed) < STOPPED and seen.side_speed < STOPPED
    )


def first_phase(plan: Plan) -> str:
    return "go" if plan.runup == KEEP else "stop"


def button(plan: Plan, seen: Seen, phase: str = "go") -> tuple[str, str]:
    """The button a plan presses right now, and the phase it is in afterwards.

    Phases on the ground: "stop" (sneak until stopped), "back" (back up to
    the runup), "halt" (sneak until stopped again), then "go" (run and jump).
    """
    if not seen.on_ground:
        over_landing = (
            seen.to_edge + seen.gap <= 0
        )  # past the landing block's near edge
        if over_landing and plan.air != "go":
            return ("idle" if plan.air == "stop" else "back"), phase
        return plan.pace, phase
    if seen.to_edge + seen.gap < BODY:  # standing on the landing block's near lip
        return "walk", phase
    if phase == "stop":
        if not stopped(seen):
            return "sneak", phase
        phase = "back"
    if phase == "back":
        coming = CARRY * min(seen.speed, 0.0)  # backward drift still to come
        if seen.to_edge < plan.runup and seen.behind + coming > ROOM:
            return "back", phase
        phase = "halt"
    if phase == "halt":
        if not stopped(seen):
            return "sneak", phase
        phase = "go"
    jump = seen.to_edge < plan.takeoff
    return (f"{plan.pace}_jump" if jump else plan.pace), phase


class PlanEnv(gym.Wrapper[Observation, np.int64, Observation, np.int64]):
    """One step = one jump, played by PLANS[action]."""

    def __init__(self, env: ParkourEnv, plans: tuple[Plan, ...] = PLANS) -> None:
        super().__init__(env)
        self.parkour, self.plans = env, plans
        env.step_ticks = 1  # a plan reacts every tick, to time the jump exactly
        self.action_space = gym.spaces.Discrete(len(plans))
        self.last: Observation = np.zeros(len(Seen._fields), dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        self.parkour.aim_near = None
        self.last, info = self.parkour.reset(seed=seed, options=options)
        return self.last, info

    def step(
        self, action: np.int64 | int
    ) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        plan, total = self.plans[int(action)], 0.0
        phase = first_phase(plan)
        self.parkour.aim_near = NEAR if plan.aim == "near" else None
        while True:
            press, phase = button(plan, Seen(*map(float, self.last)), phase)
            self.last, reward, terminated, truncated, info = self.parkour.step(
                BUTTONS.index(press)
            )
            total += reward
            if info["landed"] or terminated or truncated:
                return self.last, total, terminated, truncated, info
