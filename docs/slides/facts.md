# Slide facts

Every number the slides or speaker notes may use, with where it comes from.
**Sim** = our offline simulator. **Live** = a real Minecraft 26.1.2 server.
**Seed 999** = 150 generated courses (1,199 jumps), never trained on, but used to compare ideas, so it acts as validation.
**Seed 5151** = 150 new courses (1,200 jumps), scored once after all choices.
"Streak" = jumps landed in a row from each course start, summed over courses (higher is better).

PPO is Flor's part and is left out of our slides.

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

## Final run, live (new, 2026-12-09)
Agent: fitted-Q trees, seed 43. Picked for its validation score (734 on seed 999) before any live run. After a miss it restarts standing on the next block, so every jump is tried once.

| Map | Live | Sim prediction | Source |
|---|---|---|---|
| Map 1 (validation) | 26/28, missed 19 and 21 | 28/28 | `docs/slides/data/live-trees.json` |
| Map 2 (test) | 21/24, missed 9, 15, 20 | the same 3 misses | same |
| Map 3 (test) | 23/28, missed 7, 12, 15, 21, 28 | the same 5 misses | same |

Earlier live run: the Q-table after 1.2M practice runs landed 28/28 on Map 1 in one run, with no resets. A 60k-run table missed jumps 4 and 19, as the sim predicted. Map 3 took five recordings: the first four crashed at the reset to jump 22 because the recorder had not lowered landing 21. That was a setup error, not an agent attempt; jumps 1–21 came out the same in every take.

## Final run, live, 2-jump lookahead (new, 2026-12-09, used on the slides)
Lookahead-2: the 1.2M-run table (step 0.1) ranks the 150 plans; each is checked in the simulator from the live bot's state; it takes the first that lands and leaves some plan that lands the next jump. One take per map, restart on the next block after a miss; video paused while it plans.

| Map | Live | Sim (same protocol) |
|---|---|---|
| Map 1 (validation) | 28/28 | 28/28 |
| Map 2 (test) | 23/24, missed 15 | same |
| Map 3 (test) | 25/28, missed 12, 15, 21 | same |

- Every miss: 0 of 150 plans land it from standing in the sim (Map 3 sim already has landing 21 lowered).
- Planning time live: median 15 ms, longest 31 s. Source: `docs/slides/data/live-lookahead.json`.
- Same protocol in sim, other agents: Q-table 28 / 21 / 22, DQN 28 / 22 / 22 (of 28 / 24 / 28).
- Idea: limited lookahead / rollout (Bertsekas, Tsitsiklis & Wu, 1997).

## How 150 validation courses end (e08, sim)
| Agent | Finished | Wrong choice | Bad set-up | No plan lands | Unknown |
|---|---|---|---|---|---|
| Q-table (1.2M, step 0.1, the lookahead's table) | 39 | 45 | 21 | 29 | 16 |
| DQN | 48 | 36 | 23 | 29 | 14 |
| 2-jump lookahead | 100 | 0 | 2 | 29 | 19 |

## Learners on seed 999 (sim)
| Agent | Streak | Source |
|---|---|---|
| Search over every plan (lower bound) | ≥ 911 | `experiments/e04…/optimality.json` |
| 2-jump lookahead (tries plans in the sim) | 907 | `experiments/e08_decisions/decisions.json` |
| 1-jump lookahead (sim) | 821 | same |
| 2-jump lookahead, plans in random order | 904 (median 34.6 ms vs 9.6 ms in Q-table order; 2–4× across two runs, 14 processes at once) | `experiments/e08_decisions/order.json` |
| 2-jump lookahead, plans in index order | 904 (median 37.3 ms) | same |
| Trees (fitted Q, raw inputs) | 733 (732 / 734, 2 seeds) | e04 |
| DQN (plateau) | ≈ 711 (710 / 712) | `docs/slides/data/parallel-curves.json` |
| Q-table, step 1/visits (plateau, mean of last 3 checks) | ≈ 680 (681 / 678) | same |
| Q-table copying the planner (DAgger), last round | 676 (rounds 668 / 679 / 676) | e08 dagger |

- Learners reach at most about 80% of the search (733 / 911).
- The lookahead is planning, not learning: without the Q-table's order it still gets 904 of 907. The table only sets how fast it finds a plan that works.
- Sample efficiency: DQN passes 640 after about 50k jumps; the table needs about 1M, about 20× more. The table then plateaus about 30 below DQN.

## Where the trees' misses go (seed 999, sim)
1,199 jumps → −223 jumps lost behind a jump no plan can land (on 29 courses) → −65 on courses where the search timed out (unknown) → −178 or more learner mistakes (up to 243 if the unknowns are landable) → 733. About half the gap is out of any learner's reach.

## Why the table stalls (sim)
| Fact | Value | Source |
|---|---|---|
| Perfectly filled table, current rows | lands 1,572 of 1,590 landable states (98.9%) | `decisions.json` → aliasing |
| Cells | about 611k (row, plan) cells, 80,198 ever tried (13%) | same |
| Same 60k practice runs | table 591 → trees on the table's rows 695 (+104) → trees on raw inputs 733 (+38) | report §6.3 |

## Learned lookahead (seed 5151, scored once, sim)
| Agent | Streak |
|---|---|
| Q-table | 734 |
| DQN | 754 |
| Trees | 824 |
| Learned lookahead (hindsight split, no simulator) | 846 |
| 1-jump lookahead (sim) | 920 |
| 2-jump lookahead (sim) | 1,014 |
| Search (lower bound) | ≥ 1,020 |

- The +22 over the trees is inside seed noise. Set-up misses fell from 25 to 20, but choice misses rose from 23 to 28.
- On seed 999: trees control 741 → 777 with the learned lookahead. Trees given next-jump features did worse (696).
- Source: `docs/slides/data/lookahead-learned.json`.

## Speed (one CPU thread, seed 999)
| Agent | Median | p95 |
|---|---|---|
| Q-table | 80 µs | 148 µs |
| Q-table copying the planner | 23 µs | – |
| DQN | 0.51 ms | 0.91 ms |
| Trees | 2.86 ms | 5.1 ms |
| Learned lookahead | 6.3 ms | 13.6 ms |
| 1-jump lookahead | 5 ms | 0.6 s |
| 2-jump lookahead | 11.4 ms | 1.3 s |

One game tick is 50 ms. Pressing buttons every 2 ticks inside a plan loses 27 and gains 1 of 1,114 landable standing jumps (gap 4 flat ×17, gap 6 down 5 ×10).

## Hard courses (sim, one run, about 320 jumps per set)
Built from the 15 jump shapes the table rates lowest.

| Agent | Random courses | Hard courses | Drop |
|---|---|---|---|
| Q-table | 55.9% | 39.4% | −30% |
| DQN | 66.9% | 35.3% | −47% |
| Trees | 68.4% | 42.8% | −37% |

- The table and DQN are about even on hard courses (126 vs 113 jumps).
- The table's scores rank jump difficulty with Spearman ρ = 0.69, against 0.61 for DQN's.

## Transfer (e09)
See `parkour/jumpgym/results/transfer.json` (filled in when the runs finish).
