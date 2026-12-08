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

![Training curves](figures/results-curves.svg)

- **Practice keeps rising,** partly because exploring drops to its lowest at
  the very end.
- **Validation is flat at about 24 of 55 after roughly 100,000 runs.** On
  this evidence, more of the same training is unlikely to help much.

![Every map jump tried alone](figures/results-jumps.svg)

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
uv run --locked python -m parkour.jumpgym.results.draw
uv run --locked python -m parkour.jumpgym.results.streaks parkour/jumpgym/results/streaks.json table-seed17.json ...
```
