# Decision speed, what the missing 40% is, and the 2-tick question

Code and raw numbers: `experiments/e08_decisions/{gap,dagger,aliasing}.py` and
`experiments/e08_decisions/decisions.json`.

All numbers come from the simulator, not live Minecraft, on the 150 held-out practice
courses (seed 999, the validation seed). **Chain** = jumps landed in a row from each
course's start, added up over the 150 courses (max 1,199). Times are wall clock per
decision on one CPU thread.

## 1. Speed and accuracy

| Agent | Kind | Chain | Median time per decision |
|---|---|---:|---:|
| Q-table (1.2M runs) | learned | 638 | 80 µs |
| Table copying the 2-jump planner (DAgger) | learned from a teacher | 668–679 | 22 µs |
| DQN | learned | 678 | 0.51 ms |
| Trees copying the 2-jump planner (DAgger) | learned from a teacher | 650–682 | 3.3 ms |
| Trees (fitted Q) | learned | 732 | 25.6 ms |
| PPO | learned | 748 | 0.72 ms |
| 1-jump lookahead | planning (uses the simulator) | 821 | 5 ms (p95 0.6 s) |
| 2-jump lookahead | planning (uses the simulator) | 907 | 11 ms (p95 1.3 s) |
| Search over all plans | planning | ≥ 911 | minutes per course |

- The table's own work is tiny: 0.6 µs to build the row and 21 µs to rank the 150 plans.
  If the best plan per row is cached, the lookup takes 0.05 µs. Most of the 80 µs is Python overhead.
- One decision is made per jump (about 1–2 s of game time), while the buttons are
  pressed every tick (50 ms). Every learned agent decides far inside one tick.
  **Speed is not what limits us. Accuracy is.**
- More time buys accuracy only when the time is spent *checking plans in the simulator*.
  That is planning, not learning, and it needs a simulator that matches the game.

## 2. Where the missing ~40% goes

Best learned agent (PPO): 748 / 1,199 = 62%. The 451 missing jumps split into:

| Cause | Jumps | Share of 1,199 | Who can fix it |
|---|---:|---:|---|
| A jump that none of the 150 plans can land (29 courses) | ~223 | 19% | nobody with these plans; needs new plans (aiming at the near edge unlocks 21 of the 85 such jumps) |
| The search timed out, so the true best is unknown (20 courses) | ≤ 65 | ≤ 5% | unknown |
| Learner mistakes: wrong plan when one would land ("choice"), or a landing that leaves no plan for the next jump ("set-up") | ~163 | 14% | a better learner |

The 1-jump lookahead removes every choice mistake (821). The 2-jump lookahead removes all
but 2 set-up mistakes (907, about the search ceiling). So the learner's gap is exactly
"pick a plan that lands, and land somewhere the next jump is possible". About two thirds
of the missing 40% is not the learner's fault.

## 3. "A complete table would be optimal; DQN wins because it handles continuous data"

Tested by checking, for 1,706 states seen along the table's and the planner's runs, which
plans land, then asking how many a **perfectly filled** table could land.

| Rows | Rows used | Landable states a perfect table gets (of 1,590) |
|---|---:|---:|
| current (base) | 572 | 1,572 (98.9%) |
| gap rounded to 4 | 669 | 1,580 |
| gap rounded to 10 | 709 | 1,584 |
| gap 10 + next platform | 777 | 1,587 |

- **First half is right:** with every cell filled correctly, the current table would be
  near optimal over these plans. Merging states into rows costs only 18 landings.
  Finer rows win back 8–15 but need 17–36% more rows to fill.
- **What actually holds it back is filling the cells.** About 611k (row, plan) cells,
  about 80k ever tried, each learned on its own from noisy outcomes.
- **Second half is only partly right.** DQN and trees win because what they learn about
  one row also applies to nearby rows. Trees given the table's *own* rows gain +105 over
  the table; giving them the raw continuous numbers adds only +40 more.
- "Optimal" here means best over the 150 plans (hierarchical optimum, Dietterich 2000),
  not the best possible button sequence.
- Copying the 2-jump planner into the table (DAgger, ~10k labels) lifts it from 638 to
  ~678, level with DQN, but it stops there. The planner's skill comes from checking the
  next jump at decision time, and a lookup on the current row can't see that.

## 4. Deciding every 2 ticks

- Decisions are already made once per jump, not every 2 ticks. The 2-tick rule only
  applied to the early button-level learners.
- Pressing buttons every 2 ticks *inside* a plan loses 27 standing jumps (1,114 → 1,088),
  all of them the hardest shapes (gap 4 flat: 17; gap 6 down 5: 10). It gains 1.
- **Keep:** one decision per jump, buttons every tick.
- This matches the literature: Atari DQN repeats actions for 4 frames (Mnih 2015), but
  the best repeat depends on the game (Braylan 2015), and learned repeat lengths
  (FiGAR, TempoRL) or options (Sutton, Precup & Singh 1999) beat a fixed one. Very short
  steps also shrink the difference between actions' values (Tallec 2019), which is why
  per-tick Q-learning on buttons struggled.
- Other Minecraft agents: VPT and MineRL act every tick; Mineflayer's pathfinder and
  Baritone use hand-written per-tick moves and simulate a few jump timings before
  committing (a small lookahead like ours); course projects used 0.1–0.2 s steps on
  simpler jumps.

## 5. Not yet tried

Miss-weighted practice is not on this list: the `prio` hill variant already tried it
(60k runs, seeds 17/43). Alone it scored 592/605 on the held-out chain against
606/576 for the base table; with count-based step sizes it scored 650/628 against
621/636, so within seed noise (`experiments/e04_deep_rl_and_ceiling/optimality.json`).

- A learned 1-jump lookahead: a small model that predicts where a plan lands, then
  scores the next jump from there. This is the one thing the planner has and the learners lack.
- More plans for the 85 jumps no plan can land (near-edge aim first).
- More DAgger data with the tree student driving for more rounds.
