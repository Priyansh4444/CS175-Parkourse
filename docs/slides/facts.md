# Slide facts

Every number the slides or speaker notes may use, with where it comes from.
**Sim** = our offline simulator. **Live** = a real Minecraft 26.1.2 server.
**Seed 999** = 150 generated courses (1,199 jumps), never trained on, but used to compare ideas, so it acts as validation.
**Seed 5151** = 150 new courses (1,200 jumps), scored once after all choices.
"Streak" = jumps landed in a row from each course start, summed over courses (higher is better).

The slides compare two learners from the course: the Q-table and DQN. Both decide on their own while playing; the simulator is only for practice and scoring. PPO is Flor's part and is left out. Agents that use the simulator while playing (lookahead, search) and the fitted-Q trees are not on the slides; their numbers are kept at the end for the record.

## Task
| Fact | Value | Source |
|---|---|---|
| Maps, jumps | Map 1: 28 (validation), Map 2: 24 and Map 3: 28 (test, never trained on) | `parkour/maps/map*-platforms.csv` |
| Reward | +100 landing, −100 fall, −1 per 0.1 s | report §3 |
| Map 3 jump 21 | 5-block gap past normal reach; landing lowered one block (documented in the README) | `parkour/full_course.py` |

## Attempt 1: a button every 2 ticks
| Fact | Value | Source |
|---|---|---|
| First jump from a fixed start | 40/40 (live and sim) | report §5 |
| Start moved by up to 0.2 blocks | 40 / 5 / 3 of 100 on Maps 1 / 2 / 3 | report §5 |

## Plans (one decision per jump)
| Fact | Value | Source |
|---|---|---|
| Plans | 150 = 5 run-ups × 2 paces × 5 take-off points × 3 air moves; the plan presses the buttons every tick | `parkour/jumpgym/plans.py` |
| Streak, % of max, mean of 3 seeds, sim | Map 1: 39 → 82% (validation); Map 2: 17 → 40%; Map 3: 10 → 19% | report Table 4 |
| Test jumps landed from standing | 46–48 of 52 (no plan can land more than 49) | report §6.2 |
| Training time per seed | 7 min (60k plan runs) vs 55 min (600k button runs) | report §6.2 |

## Q-table vs DQN (seed 999, sim)
| Agent | Streak | Source |
|---|---|---|
| DQN (plateau) | ≈ 711 (710 / 712) | `docs/slides/data/parallel-curves.json` |
| Q-table, step 1/visits (plateau, mean of last 3 checks) | ≈ 680 (681 / 678) | same |

- Sample efficiency: DQN passes 640 after about 50k jumps; the table needs about 1M, about 20× more. The table then plateaus about 30 below DQN.
- Fresh check (seed 5151, scored once): Q-table 734, DQN 754.

## Why the table stalls (sim)
| Fact | Value | Source |
|---|---|---|
| Perfectly filled table, current rows | lands 1,572 of 1,590 landable states (98.9%) | `decisions.json` → aliasing |
| Cells | about 611k (row, plan) cells, 80,198 ever tried (13%); 87% never tried | same |

## Wrong choices only (seed 999, sim)
Jumps no plan can land (impossible, or after a bad set-up) are skipped.

| Agent | Right plan picked | Wrong |
|---|---|---|
| Q-table | 95.2% | 53 |
| DQN | 95.1% | 54 |

- In all 53 table mistakes the right plan had already been tried in that row but scored lower; 26 lost by under 10 points.
- 29 of the 150 courses hit a jump that none of the 150 plans can land.

## Live and test maps
| Map | Q-table | DQN | Where |
|---|---|---|---|
| Map 1 (validation) | 28/28 | 28/28 | live, one take each; sim agrees |
| Map 2 (test) | 21/24, missed 13, 15, 20 | 22/24, missed 15, 20 | sim, restart on the next block after a miss |
| Map 3 (test) | 22/28, missed 7, 12, 13, 15, 21, 28 | 22/28, missed 9, 12, 15, 21, 26, 28 | same |

- Jumps no plan can land from standing: Map 2 jump 15; Map 3 jumps 12, 15, 21.
- Q-table live: the table after 1.2M practice runs, one take, no resets, video `docs/slides/img/live-final.gif`. A 60k-run table missed jumps 4 and 19, as the sim predicted.
- DQN live: `dqn-plans-17` (validation chain 678), one take, all 28 landed. Not filmed: the recording captured the wrong screen and was deleted.

## Hard courses (sim, one run, about 320 jumps per set)
Built from the 15 jump shapes the table rates lowest (6.5k–30k tries each).

| Agent | Random courses | Hard courses | Drop |
|---|---|---|---|
| Q-table | 55.9% | 39.4% | −30% |
| DQN | 66.9% | 35.3% | −47% |

- The table and DQN are about even on hard courses (126 vs 113 jumps).
- The table's scores rank jump difficulty with Spearman ρ = 0.69, against 0.61 for DQN's.

## New jump shapes (e09, sim, train seed 17)
One shape group held out of practice at a time, tested from standing.

| Held-out shapes | Q-table | DQN |
|---|---|---|
| 3-block gaps | 75% | 100% |
| Drops | 48% | 100% |
| 1-block climbs | 35% (random plan 29%) | 97% (best copy) |

Source: `parkour/jumpgym/results/transfer.json`.

## DQN upgrades (e11, sim)
Same DQN settings plus Double DQN (van Hasselt et al., 2016) and/or 3-step returns. 2 seeds each, 600k steps, checked every 100k on seed 999. Source: `experiments/e11_dqn_plus/results.json`.

| Variant | Validation, mean of last 3 checks (seed 17 / 43) |
|---|---|
| Base (re-run) | 714 (716 / 712) |
| Double DQN | 697 (697 / 697) |
| 3-step returns | 727 (728 / 727) |
| Double + 3-step | **734** (731 / 737) |

Picked on validation: Double + 3-step, each seed's best checkpoint, scored once.

| Copy | Fresh 5151 | Maps 1 / 2 / 3 (sim, restart after a miss) |
|---|---|---|
| Double + 3-step, seed 17 (742 val) | **809** | 27/28 (missed 21) · 22/24 · 23/28 |
| Double + 3-step, seed 43 (738 val) | 776 | 27/28 (missed 24) · 21/24 · 23/28 |
| Base re-run, seed 17 (734 val) | 738 | 25/28 · 20/24 · 22/28 |
| Slides' DQN (dqn-plans-17) | 754 | 28/28 · 22/24 · 22/28 |

- From standing, every copy lands about the same (1,128–1,130 of 1,200 fresh jumps). The gain is in chains: 3-step returns let a set-up that ruins the next jump cost the plan that caused it.
- Double DQN alone did not help (697 vs 714).
- On the three real maps the upgrade is even with the slides' DQN (72 of 80 either way); the live slide keeps the original DQN.

## Not on the slides (kept for the record)
These agents use the simulator while playing or are outside the course comparison.

| Agent (seed 999, sim) | Streak | Source |
|---|---|---|
| Search over every plan (lower bound) | ≥ 911 | `experiments/e04…/optimality.json` |
| 2-jump lookahead (checks plans in the sim) | 907; 904 with plans in random order | `experiments/e08_decisions/` |
| Fitted-Q trees | 733 | e04 |

Live 2-jump lookahead: 28/28, 23/24, 25/28; its misses are jumps no plan can land. `docs/slides/data/live-lookahead.json`.
