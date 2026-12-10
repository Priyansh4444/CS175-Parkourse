# jumpgym: practise on made-up jumps, then try the real maps

The bot never trains on Maps 1–3. It practises on random courses built from
a catalog of jumps, and the maps are only used to check it.

| Data | Used for |
|---|---|
| Generated practice courses | Training: the only place the Q-table is updated |
| Map 1 | Validation: picks which saved copy of the table to keep |
| Maps 2 and 3 | Test: scored once at the end |

## 1. Every jump is three numbers

![Eight copies of one jump fold into a 0–45 degree wedge](figures/fold.svg)

`jumps.py` describes a jump by **gap** (blocks of air ahead), **side** (blocks
of air sideways) and **rise** (how much higher the landing block is). Blocks
sit on a square grid, so turning a jump by 90° or mirroring it makes no
difference. That means every direction folds into a 0–45° wedge.

## 2. Practice courses come from the parkour wiki

![Three generated practice courses](figures/practice.svg)

A practice course is a start block plus up to 8 random jumps from the catalog. Each
jump goes straight or turns 90°, like the maps. How far a jump can be comes
from the [Minecraft Parkour Wiki](https://www.mcpk.wiki/wiki/Longest_Jumps):

| Rise | +1 | 0 | −1 | −2 | −3 | −4 | −5 | −6 |
|---|---|---|---|---|---|---|---|---|
| Wiki's longest jump, with strafing (blocks) | 4.0 | 4.3 | 4.6 | 5.0 | 5.3 | 5.6 | | |
| Widest gap the bot clears = widest in practice | 3 | 4 | 4 | 5 | 5 | 5 | 6 | 6 |

The player is 0.6 blocks wide, so it clears 0.6 blocks more air than it
flies. The bot can't strafe, so it reaches less than the wiki says. The
bottom row was measured in the simulator by trying every "back up, run,
sprint-jump" from standing on a 1x1 block. Map 3 has three gap-5 jumps at
rise −1, which no such try clears.

## 3. The gym

`env.py` wraps any course, practice or real, in a
[Gymnasium](https://gymnasium.farama.org/) environment.

```python
from pathlib import Path
from parkour.jumpgym.env import BUTTONS, practice_env

env = practice_env(courses=100, seed=1, folder=Path("."))
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(BUTTONS.index("run_jump"))
env.close()
```

| Event | Reward | Run over? |
|---|---|---|
| Any step (2 game ticks) | −1 | no |
| Land on the next block | +100 (so +99 with the step) | no: the next jump starts (yes after the last block) |
| Fall below the next block | −100 (so −101) | yes |
| 50 steps on one jump | | yes (`truncated`) |

Each observation is what the bot measures along the line from the takeoff
block to the landing block, so a jump looks the same whichever way it faces:

| Name | Meaning |
|---|---|
| `on_ground` | 1 standing on a block, 0 in the air |
| `gap` | blocks of air between the two blocks, along the line |
| `rise` | landing block top minus the bot's feet |
| `to_edge` | blocks left before the takeoff block ends |
| `ahead` | blocks to the landing block's centre |
| `speed` | forward speed, blocks per tick (sprinting is 0.28) |
| `up_speed` | vertical speed, blocks per tick |

## 4. The Q-table: one row per kind of moment

![One moment becomes one table row with seven scores](figures/row.svg)

`qtable.py` rounds what the bot sees into a short row of whole numbers, and
the row holds one learned score per button.

| Where | Row |
|---|---|
| On the ground | (1, gap ÷ 0.5, rise ÷ 0.5, to_edge ÷ 0.25, speed ÷ 0.05) |
| In the air | (0, ahead ÷ 0.5, rise ÷ 0.5, speed ÷ 0.05, still rising?) |

The box sizes come from the physics. A sprinting bot moves about 0.56
blocks per two-tick step, so 0.25-block edge boxes are finer than one step.
Walking (0.22 blocks per tick) and sprinting (0.28) fall in different
speed boxes. No row mentions a map, a jump number or a direction, so a row
learned on practice courses is reused on the maps.

The update is the one from the slides:

```text
score[row, button] += alpha * (reward + gamma * best score of the next row - score[row, button])
```

## 5. Train, validate, test

```sh
uv run --locked python -m parkour.jumpgym.train --seed 17 --out table.json
uv run --locked python -m parkour.jumpgym.evaluate table.json
```

`train.py` plays 600,000 practice runs (about an hour). Each run starts
standing on a random jump of a random practice course and carries on until a
miss. With chance epsilon (0.5 falling to 0.05) the bot starts holding a
random button for 1–4 steps; otherwise it presses the best one. After each jump it replays
that jump's steps backwards twice, so the +100 or −100 reaches the run-up.
A practice course's last jump is never played: landing on the block before
it ends the run like a time-out, so the table never learns that a landing
is the end. On the maps a route keeps going after a landing too.

Every 1,000 runs the table is scored on Map 1, and the best copy is kept.
That copy is what `evaluate.py` scores:

- **route**: start at the beginning of the map and count jumps landed in a
  row until the first miss, with no resets (12 runs per map; the simulator
  has no randomness, so the runs only differ where two buttons tie).
- **solo**: each jump on its own, from standing in the middle of its block.
- **unseen rows**: how often the bot reached a row that practice never filled.

## 6. Results

Everything below is from the offline simulator; nothing was run live. Three
seeds (17, 43, 71) each played 600,000 practice runs, about 55 minutes per
seed.

**How clean is the split?** Training never touches a map. Map 1 picked the
saved copy: the best of 600 noisy checks. So Map 1's scores are noticeably
optimistic.

The test maps were not completely untouched. While building this, a pilot
sweep of 9 settings (learning rate, discount, replays, practice mix) was
scored on all three maps. None of those alternatives was adopted, so the
final settings are the starting defaults. Still, Maps 2–3 had been looked at
before these final numbers.

![Training curves](../../experiments/e01_button_table/results-curves.svg)

- **Practice keeps rising,** partly because exploring drops to its lowest at
  the very end.
- **Validation is flat at about 24 of 55 after roughly 100,000 runs.** On
  this evidence, more of the same training is unlikely to help much.

![Every map jump tried alone](../../experiments/e01_button_table/results-jumps.svg)

Each cell lists seeds 17 / 43 / 71:

| | Map 1 (validation) | Map 2 (test) | Map 3 (test) |
|---|---|---|---|
| **Solo**: jumps landed alone, from standing | 25 / 24 / 27 of 28 | 15 / 16 / 20 of 24 | 16 / 17 / 23 of 28 |
| **Route**: landed in a row from the start | 18 / 20 / 18 of 28 | 0 / 6 / 0 of 24 | 0 / 0 / 0 of 28 |
| **Streaks**: landed in a row from every start, summed | 145 / 137 / 192 of 406 | 29 / 48 / 80 of 300 | 25 / 39 / 53 of 406 |
| Streaks for a simple baseline: "sprint, jump near the edge" (best of 3 edge distances) | 16 of 406 | 10 of 300 | 8 of 406 |
| Steps where the table had no learned scores | 0% | 0% | 0% |

The route was run 12 times per map, but the simulator has no randomness,
so all 12 runs played the same way. The table shows one run.

What this shows:

1. **Practice transfers to new layouts.** Every map jump has a shape the
   practice catalog contains, but the maps chain them in orders and turns
   the table never saw. Alone, it lands 31–43 of the 52 test-map jumps.
   Three Map 3 jumps (gap 5 at rise −1) are wider than any back-up, run and
   jump plan from standing could clear.
2. **No blank rows.** Every step the table reached during evaluation had
   learned scores, so this design needs no "tiles" or "fill-in" for unseen
   rows (the extra machinery in PRs #29 and #31).
3. **Diagonal practice: inconclusive.** In one pilot run on Map 1 (seed 17,
   300,000 runs, before the review fixes), straight-only practice landed
   fewer jumps alone (18 against 27) but more in a row from the start (216
   against 183, over 12 identical runs).
4. **Chaining is the weak spot.**
   - Maps 2 and 3 open with the hardest standing jump of their kind: a
     3-gap up one block, and a flat 4-gap. The table usually misses it, so
     5 of the 6 test routes score 0.
   - From other starts, test-map streaks are short mostly because a 60–80%
     per-jump success rate compounds. Arriving with speed is sometimes
     harder than standing (seeds 17 and 71) and sometimes not (seed 43).
5. **The old stack scored higher.** PRs #29–#31 trained on map jumps; their
   tiled table with fill-in scored 292–419 of 960 route landings over the
   three maps. This table scores 216–312 with no map training. The code and
   start rules differ, so this is a rough comparison.

Next steps:
- Practise standing starts on the longest jumps more often.
- Add sideways speed to the ground row, since the maps turn 90° between jumps.
- Try a stronger scripted baseline, such as the back-up, run and jump plans
  used to measure the widest gaps.

Redraw the figures, or recompute the streaks, with:

```sh
uv run --locked python -m experiments.e01_button_table.draw
uv run --locked python -m experiments.e01_button_table.streaks experiments/e01_button_table/streaks.json table-seed17.json ...
```

## 7. Jump plans: one choice per jump instead of one every 2 ticks

### Why the table above did not transfer

The row design was not the problem: every step on every map reached a row
with learned scores (0% unseen, section 6). What went wrong was **what the
table chose between**:

- **About 20 button choices per jump.** The +100 or −100 comes at the end,
  so most choices get only a faint, shared share of the credit. Validation
  stopped improving after about 100,000 runs, and 9 different learning
  settings all ended near the same score.
- **One row, many situations.** A row like "0.75 blocks from the edge, slow"
  happens on the run-up of a 2-gap and of a 4-gap. The best button differs,
  but it is the same row.
- **Chains broke on moving landings.** In a trace of failed Map 1 chains,
  every miss started from a landing with speed. Those rows get far less
  practice than standing starts.
- **2 ticks is too coarse to time a long jump.** The longest jumps need a
  takeoff at the last moment, with the bot's centre already past the edge.
  At 0.28 blocks per tick, a 2-tick decision can skip that moment.

### The new action: a jump plan

![What one plan does](../../experiments/e02_jump_plans/plans.svg)

`plans.py` turns the seven buttons into 150 **plans**. A plan is a small
fixed routine that a parkour player would recognise. It looks only at what
the bot measures (`Seen`), never at which map or jump it is on. Stopping
first (steps 1–3) turns any landing, fast or slow, into the same standing
start. So the long-standing weak spot, chaining after a moving landing,
becomes the solved problem of a standing jump.

`PlanEnv` wraps the gym so that **one step plays one whole plan**. The bot
presses buttons every tick until it lands, falls, or runs out of time (the
same 100-tick limit per jump). The Q-table (`plan_learn.py`) now makes one
choice per jump, so the +100 or −100 lands directly on that choice.

A row is still what the bot sees at the start of a jump: (gap, rise,
landing length, takeoff length, distance to the edge, speed, moving
sideways?). Each result also updates a shorter **shape row**, the first
five numbers: just the jump, not how the bot arrived. When the full row
has never tried a plan, it borrows the shape row's score. In a pilot sweep
(seed 17, 60,000 runs, Map 1 only, `experiments/e02_jump_plans/plans-sweep.json`), the best
validation was 166 of 406 without borrowing and 374 with it.

Training is the same idea as before: practice courses only, Map 1 to pick
the saved copy. Exploring tries every untried plan in a row first, then a
random plan 10% of the time.

```sh
uv run --locked python -m parkour.jumpgym.plan_learn --runs 60000 --seed 17 --out plans.json
uv run --locked python -m parkour.jumpgym.plan_learn --test plans.json   # Maps 1-3
uv run --locked python -m experiments.e02_jump_plans.draw_plans             # figures
```

60,000 practice runs take about 7 minutes per seed.

### Results (simulator only, 3 seeds)

![Old and new tables compared](../../experiments/e02_jump_plans/results-plans.svg)

Each cell lists seeds 17 / 43 / 71. Section 6's per-tick table is in
brackets.

| | Map 1 (validation) | Map 2 (test) | Map 3 (test) |
|---|---|---|---|
| **Solo** | 28 / 28 / 28 of 28 (25 / 24 / 27) | 23 / 23 / 23 of 24 (15 / 16 / 20) | 23 / 23 / 25 of 28 (16 / 17 / 23) |
| **Route** | 28 / 28 / 28 of 28 (18 / 20 / 18) | 13 / 13 / 6 of 24 (0 / 6 / 0) | 1 / 11 / 6 of 28 (0 / 0 / 0) |
| **Streaks** | 302 / 368 / 330 of 406 (145 / 137 / 192) | 107 / 129 / 123 of 300 (29 / 48 / 80) | 62 / 89 / 76 of 406 (25 / 39 / 53) |
| Shape row never practised | 0% | 0% | 0% |

What this shows:

1. **Almost every test jump lands alone:** 46–48 of the 52 test jumps, up
   from 31–43. Map 3's three gap-5-at-rise-−1 jumps are out of reach from
   standing with these plans, so 49 is the practical best.
2. **Test streaks are about twice as high** (Map 2: 40% of the most
   possible against 17%; Map 3: 19% against 10%). Test routes from the
   start: Map 2 lands 13 / 13 / 6 (was 0 / 6 / 0), Map 3 lands 1 / 11 / 6
   (was 0 / 0 / 0). Map 1 routes go start to finish.
3. **Chaining is still the weak spot on the test maps.** Test jumps land
   alone about 90% of the time; at 90% per jump, 10 in a row succeed only
   about a third of the time. Map 3 has the most drops
   and turns, and it scores lowest.
4. **Validation is noisy** (below). The kept copy is the best of 30 checks,
   so Map 1's numbers are optimistic. Maps 2–3 are the honest measure.

![Validation while training](../../experiments/e02_jump_plans/results-plans-curve.svg)

### What was tried and dropped

- **Arrival replay** restarted practice from remembered practice landings
  (position and speed). In the same pilot sweep, the best validation was
  374 with it and 381 without, so it was removed to keep the learner
  simple. The final runs use the code without it.
- **Fixed back-up step counts** ("back up 2 steps") behaved differently
  after a moving landing. They were replaced by "back up until this far
  from the edge".

### Honesty notes

- **Map 1 shaped the design, not just the saved copy.** Traces of Map 1
  misses led to stopping first, letting the centre hang off the back edge
  while backing up, the "landing lip" rule, and 1-tick timing. None of
  these name a map, jump or position. An independent review of the code
  found no map-specific code.
- **Maps 2–3 were scored once, at the end, for these plans.** The pilot
  sweep above scored Map 1 only. The section 6 pilot sweep had scored
  Maps 2–3 earlier with the per-tick table.
- **Practice never includes gap 5 at rise −1** (`MAX_GAP`). Re-checked with
  these plans on a 1x1 block, it is still out of reach from standing.
  Three Map 3 jumps have that shape. No standing start in practice has
  their shape row, yet the table above shows 0% unseen. Most likely the
  scores came from practice jumps started off-centre after a landing: the
  run-up is then slanted, so a 4-gap measures as 5. So 0% means "the table
  had a score to use", not "this exact jump was practised".
- A takeoff of −0.5 usually means "run off the edge without jumping",
  which suits short drops. A takeoff of −0.25 leaves only about 0.05
  blocks in which to jump, so at full sprint it is sometimes missed.
- Each practice course's last jump is never played (as in section 5), so
  about 1 in 8 generated jumps goes unused.
- Nothing here was run live in Minecraft.

## 8. Reading the table like a jump encyclopedia

### How the bot decides, in one line

Every time it lands (or starts), the bot measures the next jump (gap, rise,
block sizes, where it stands, how fast it moves). That is its **row**. It
picks the plan with the highest **score** in that row, and the plan plays
the whole jump. One decision per jump.

A score is "how many landings this plan leads to", discounted: roughly
100 for this landing, plus 0.9 × the best score at the next jump, and so
on. A sure plan on a long course approaches 1,000. A plan that falls scores
about −100.

### Which jumps are hard

![The jump encyclopedia](../../experiments/e03_encyclopedia/encyclopedia.svg)

For every straight jump from standing on a 1x1 block, the simulator tried
all 150 plans (big number = how many land). The table's view is the small
text. Reading it:

- **The table's beliefs match physics.** On 36 of the 37 landable types,
  all three seeds' favourite plans really land. The one exception is
  gap 2 down 1, where 2 of 3 do.
- **Hard = few plans work.** The hardest landable jumps are gap 4 flat
  (9 plans), gap 6 down 5 (9) and gap 3 up 1 (15). The table's score is
  lowest exactly there (about 300–450, against about 850 for easy jumps),
  because its favourite still fails from some arrivals.
- **The wiki says what is possible; the bot reaches less.** Red dashed
  cells are wider than the wiki's longest jump, so nobody can make them.
  Gap 5 down 1 and down 2, and gap 4 up 1, are inside the wiki's limits but
  no plan lands them: the bot cannot strafe or turn mid-air like a skilled
  player.
- **The maps lean on hard jumps.** Gap 4 flat is the most common map jump
  (17 of 80) and one of the hardest. Practice picks it about 1 time in 68,
  since every catalog shape is equally likely.

### What it takes to learn a jump type

`learn_speed.py` trained one fresh table (seed 17) and checked it every
few thousand runs. A "try" is any decision on that jump shape, from any
arrival.

| Jump | Plans that land | Favourite first lands after | Tries of that shape by then |
|---|---|---|---|
| gap 1 down 1 | 105 | 250 runs | 2 |
| gap 4 down 1 | 30 | 500 runs | 13 |
| gap 4 flat | 9 | 2,000 runs | 62 |
| gap 6 down 5 | 9 | 2,000 runs | 53 |
| gap 3 up 1 | 15 | 4,000 runs | 100 |

The fewer plans that work, the more tries it takes, roughly as with
guessing: with 9 good plans out of 150, random guesses need about 17 tries
on average to hit one, and the table needs a few hits to trust it. Some
easy types flip back and forth early on: many plans score about the same,
and scores borrowed from moving arrivals mix in (`experiments/e03_encyclopedia/learn-speed.json`
has every check).

### What this suggests next

Practice should spend its time where the table is unsure. For example,
practise each shape in proportion to how often its favourite plan still
misses. That uses only practice results, not the maps, and would give gap
4 flat and gap 3 up 1 many more tries.

```sh
uv run --locked python -m experiments.e03_encyclopedia.encyclopedia TABLE.json ...  # survey + figure
uv run --locked python -m experiments.e03_encyclopedia.learn_speed --seed 17
```

## 9. How close to the best? Search ceilings and other learners

Everything here is judged on **150 fresh practice courses** (seed 999) that
no learner trains on. Map 1 is too noisy to rank ideas: one PPO run scored
406, 368, then 179 in three checks 10,000 steps apart. Two caveats: every
jump type on these courses also occurs in training, and ideas were compared
on them, so they act as a second validation set, not a test.

- **chain**: jumps landed in a row from each course's start (at most 1,199)
- **solo**: each jump tried once from standing (1,199)

The simulator always gives the same result for the same moves, so a search
can try all 150 plans and find about the best any learner could do with them
(`parkour/jumpgym/ceiling.py`). Nearby states are merged at 0.01 blocks, and 20
courses hit a 3-minute cap, so the chain ceiling is a lower bound (at most
65 more).

| | Solo | Chain |
|---|---|---|
| Search ceiling | 1,114 | ≥ 911 |
| Plan Q-table, copy picked on Map 1 (3 seeds) | 1,050 / 1,097 / 1,091 | 550 / 568 / 621 |
| Plan Q-table after all 60,000 runs (2 seeds) | 1,097 / 1,097 | 606 / 576 |
| Same, with learning tweaks (`parkour/jumpgym/hill.py`, 1–3 seeds each) | ~1,100 | at most ~50 more on average (60 on one seed) |
| DQN over plans, 300k plan steps | 1,110 | 678 |
| PPO over plans, 300k plan steps (2 seeds) | 1,104 / 1,100 | 714 / 748 |
| Fitted Q-iteration with Extra-Trees (`fqi.py`), on the table's own 60,000 runs (2 seeds) | **1,114 / 1,114** | **732 / 734** |
| The same trees seeing only the table's row | 1,110 / 1,102 | 704 / 686 |
| A batch table: the table's rows, solved exactly on the same jumps | 1,026 / 1,001 | 445 / 425 |
| PPO over the 7 buttons: plain, with shaping, with Jump-Start guides (1 seed each, 3M steps) | greedy policy: 0 Map 1 landings at every check | |

What this says:

1. **From standing, the good learners are at the ceiling.** The trees land
   all 1,114 jumps some plan can land, and DQN and PPO about 99%. The tables
   land 94–98.5%. The 85 jumps no plan lands come in five shapes, mostly
   sideways ones (gap 4 sideways flat, gap 3 sideways up 1, ...). They need
   new moves, not more training.
2. **On chains, the table's weak spot is how it generalises, not its
   rows.** The decisive comparison uses one fixed set of logged practice
   jumps:
   - **Trees that see only the table's rounded row** get about 105 more
     landings than the table.
   - **Giving the trees the raw measurements** adds only about 40 more.
   - **A batch table** on the same jumps does worse. It has the same rows,
     borrowing and tried cells (80,198 of ~611,000), but its scores are
     plain averages updated over 30 sweeps. Why it is worse is not
     isolated; likely causes are maxing over noisy estimates and fixed
     tie-breaks.

   The table keeps every cell separate and borrows only from the coarse
   shape row. The trees share what they learn across nearby rows and
   similar plans (their most-used plan features are takeoff distance and
   run vs walk, `experiments/e04_deep_rl_and_ceiling/tree-importance.json`). The +105 mixes that sharing
   with batch fitting, but batch fitting alone did not help the table, so
   sharing is the likely source. Learning tweaks to the table (visit-count step size,
   epsilon decay, practising missed shapes, own-row bootstrapping, no "keep
   running" air plans, lower-confidence-bound play, finer gap bins, a ladder of borrowing
   levels) gained
   at most about 50, and finer bins made it worse. (Those runs used the
   scratch scripts that became `parkour/jumpgym/hill.py`; re-running the baseline
   with `hill.py` gives the identical 606 / 1,097 / 233.)
3. **Buttons alone: the greedy policy never landed a Map 1 jump.** A
   landing takes about 20 well-timed presses. Potential-based shaping
   ("closer is warmer") and Jump-Start guides did not change that within 3
   million steps. With guides the learner does see landings in practice;
   it does not learn the run-up from standing. Plans work because they turn
   the run-up into one choice.
4. **With 20 times the practice, the table catches up a little, then
   stops.** `experiments/e05_parallel_table/parallel.py` trains the table on 14 processes at once
   and merges their rows by visit-weighted averaging (60k runs in about a
   minute instead of eight). No copy is picked on Map 1; "plateau" is the
   mean chain of the last three checks, because one check can swing by
   about 40.

   | | Jumps of practice | Chain plateau |
   |---|---|---|
   | Plan table, plain (2 course setups) | 3.4M | 659 / 659 |
   | Plan table, visit-count step size (2 seeds) | 3.5M | 681 / 678 |
   | Finer rows with the extra data: quarter-block gap / + landing distance / + backoff | 1.6–1.7M | 671 / 630 / 663 |
   | DQN, no picking, mean of the 200k, 300k and 600k checks (2 seeds, `experiments/e05_parallel_table/dqn_curve.py`) | 0.6M | 710 / 712 |

   DQN reaches 640+ after only 25–50k jumps; the table needs about a
   million to get there. So the table's earlier gap was mostly too little
   practice for a learner that shares nothing between rows. With enough
   practice the table ties the Map-1-picked DQN head to head (solo: both
   land 1,101 jumps, DQN alone 9, the table alone 3). But it levels off
   about 30–50 below DQN trained without picking, and finer rows do not
   lift it, even with the data to fill them.

**A final check on untouched courses.** After all choices were made, the
main learners were scored once on 150 practice courses from a seed never
used before (`experiments/e04_deep_rl_and_ceiling/fresh-4242.json`). Chain, seed 17 / 43:
- plan table: 645 / 650
- DQN: 723 (seed 17 only)
- trees on the table's row: 741 / 748
- PPO: 773 / 806
- trees on raw measurements: 815 / 797

The order and the gaps match the main table.

Every number is in `experiments/e04_deep_rl_and_ceiling/optimality.json`. Honesty notes:
- The tables, DQN and PPO kept their best Map 1 copy, so their Map 1
  numbers are optimistic. That copy can also be an early one (the tables
  were picked at 16k, 34k and 60k runs), which is why both table rows are
  shown. Fitted Q-iteration used no Map 1 selection.
- DQN and PPO had 300k plan steps. The tables and trees had the ~146k
  jumps of 60,000 practice runs.
- The ppo-plans-17 history ends with repeated checks, from a since-fixed
  end-of-training bug.
- Maps 2–3 were not scored for any of this.

```sh
uv run --group deep python -m parkour.jumpgym.deep_train --algo ppo --level plans --steps 300000 --seed 43 --out runs/ppo-plans-43
uv run --group deep python -m parkour.jumpgym.deep_train --test runs/ppo-plans-43   # Map 1 only by default
uv run --group deep python -m parkour.jumpgym.fqi --runs 60000 --seed 17 --out runs/fqi-17
uv run --group deep python -m parkour.jumpgym.fqi --learner trees-row --data runs/fqi-17/data.npz --out runs/trees-row-17
uv run --group deep python -m parkour.jumpgym.fqi --learner table --iterations 30 --data runs/fqi-17/data.npz --out runs/batch-table-17
uv run python -m parkour.jumpgym.ceiling chain --part 0 --parts 6 --out chain-0.json
uv run python -m parkour.jumpgym.hill --variant lcb --seed 17 --out runs/lcb-17
uv run python -m experiments.e05_parallel_table.parallel --variant count --workers 14 --runs 1200000 --out runs/par-count
uv run --group deep python -m experiments.e05_parallel_table.dqn_curve --seed 17 --out runs/dqn-curve-17
```

## 10. A new move: aim at the near part of the landing block

The bot always looked at the landing block's centre. A player aims for the
closest part of a far block, which is a shorter jump, and the landing still
counts once the bot's centre is just inside the edge. A plan can now aim
"near": at the closest point 0.05 blocks inside the edges
(`plans.AIMED_PLANS`: the 150 plans twice, 300 in all).

- **Search.** Of the 85 held-out jumps no centre-aimed plan lands, 21
  become landable (gap 3 sideways up 1: 12 of 16; gap 6 sideways down 5: 9
  of 12). Aiming 0.3 blocks inside unlocks only 1
  (`experiments/e07_aim_near/aim-near.json`).
- **PPO over the 300 plans** (2 seeds, 300k plan steps): held-out chain 748
  / 759, against 714 / 748 for the 150 plans (+34 / +11, two seeds, copies
  picked on Map 1, so not a clear gain yet). Solo totals are about the same
  (1,102 / 1,104). Per-jump results were not saved, so whether PPO uses the
  newly possible jumps is not known.
- **Disclosure:** an old default made this test also score Maps 2–3, once
  (`experiments/e07_aim_near/aim.json`): streaks 123 / 109 of 300 on Map 2 and 97 / 91 of
  406 on Map 3. The #36 plan tables scored 107 / 129 / 123 and 62 / 89 /
  76. Nothing was tuned on these numbers.

```sh
uv run --group deep python -m parkour.jumpgym.deep_train --algo ppo --level aimed --steps 300000 --seed 17 --out runs/ppo-aimed-17
```
