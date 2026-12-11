# Slide facts

Every number the slides or speaker notes may use, with where it comes from.
**Sim** = our offline simulator. **Live** = a real Minecraft 26.1.2 server.
**Seed 999** = 150 generated courses (1,198 jumps on the balanced mix), never trained on, but used to compare ideas, so it acts as validation.
**Seed 5151** = 150 new courses (1,200 jumps), scored once after all choices.
"Streak" = jumps landed in a row from each course start, summed over courses (higher is better).

The slides compare three learners over the same 150 plans: the Q-table, DQN and PPO (Casey's part, retrained here on our plans and practice courses so it is scored like the other two). All three decide on their own while playing; the simulator is only for practice and scoring. Casey's earlier button-level PPO, trained on each map, is not on the slides (kept below for the record). Agents that use the simulator while playing (lookahead, search) and the fitted-Q trees are not on the slides; their numbers are kept at the end for the record.

## PPO (sim, balanced mix, train seeds 17 and 43, 600k plan steps, e04 settings, 4 envs)
Trained and checked exactly like DQN (`experiments/e11_dqn_plus/dqn_plus.py --variant ppo`). Runs: `parkour-runs/balanced-20261209/ppo-*`, scores in `c/ppo-final.json`.

| Fact | PPO | DQN | Q-table |
|---|---|---|---|
| Validation curve, seed 17 / 43 | 668→700→690→740→735→707→682→690 / 689→675→696→715→679→677→722→712 (25k, 50k, 100k…600k) | | |
| Validation plateau, mean of last 3 checks (17 / 43) | ~698 (693 / 704) | ~685 | ~647 |
| Reaches 640 | by the first check, 25k | ~50k | ~1M |
| Fresh 5151 streak, last copy (17 / 43) | 763 (757 / 769) | 723 (724 / 722) | 657 |
| From standing, validation (of 1,113 landable) | 1,098 / 1,090 (~99%) | 1,111–1,113 (~100%) | 1,091–1,099 (~98%) |
| From standing, fresh (of 1,200) | 1,109 / 1,100 | 1,122–1,123 | 1,106–1,112 |
| Maps 1–3, seed 17, restart after a miss | 26/28 (missed 19, 21) · 22/24 (15, 20) · 24/28 (7, 12, 15, 21) = 72/80 | 28/28 · 21/24 · 22/28 = 71/80 | 27/28 · 21/24 · 22/28 = 70/80 |
| Maps 1–3, seed 43 | 27/28 · 21/24 · 23/28 = 71/80 | | |
| Jumps in a row from the start, seed 17 | 18 · 14 · 6 | 28 · 13 · 8 | 18 · 14 · 6 |

## PPO vs DQN in the literature (checked 2026-12-10)
Task-dependent; no blanket "PPO beats DQN". Closest evidence: on unseen Procgen levels, PPO scored higher than DQN on 9 of 16 games, DQN on 4 (Ehrenberg et al., 2022, https://openreview.net/pdf/6b42d520c198c1e50f85379879306f2fd98a9e7d.pdf); PPO was more consistent across Procgen games, while Rainbow beat it on several (Cobbe et al., 2020, ICML). DQN is often more sample-efficient (Jiang et al., 2023, NeurIPS). Our PPO lead (698 vs 685 validation, 763 vs 723 fresh) is consistent with that, measured on 2 seeds.

## Casey's PPO (button-level, trained on each map; `logs/ppo/` on main, commit d54f324)
Presses buttons (7 + left/right), copies the map demonstrations, then simulator-checked recovery search and per-section helper networks. Every map is trained on, so these are training scores, not tests. Numbers are jumps in a row from the start, greedy (deterministic) actions; sampled actions over 100 runs in brackets.

| | Map 1 | Map 2 | Map 3 |
|---|---|---|---|
| Base network, trained on Map 1 only | 18 (sampled mean 16.4) | 0 (misses jump 1) | 0 (misses jump 1) |
| Base + helpers trained on that map | 28 (17.4) · 5 helpers | 24 (6.5) · 12 helpers | 11, misses 12 (7.6) · 5 helpers |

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

## Practice mix (e12)
Every learner on the slides was retrained after the practice courses were rebalanced (`parkour/jumpgym/jumps.py`, `RISE_SHARE`).
The first mix picked each of the 68 catalogue shapes equally; 49 of them are drops of 2–6 blocks, so same-height jumps were 11% of the 150 validation courses' jumps (133 of 1,199) and same-height 4-gaps 4% (48).
The balanced mix gives same height 40%, ±1 block 20% each, drops of 2–6 blocks 4% each, then any gap; validation now has 474 same-height jumps and 128 same-height 4-gaps (1,198 jumps).
The shares were set as a general picture of parkour, not fitted to any map. Seeds 999 and 5151 now draw balanced courses, so their numbers are not comparable with the first mix. Maps 1–3 did not change.
Source: `experiments/e12_balanced_mix/results.json`; runs in `parkour-runs/balanced-20261209/`.

## Plans (one decision per jump)
| Fact | Value | Source |
|---|---|---|
| Plans | 150 = 5 run-ups × 2 paces × 5 take-off points × 3 air moves; the plan presses the buttons every tick | `parkour/jumpgym/plans.py` |
| Jumps landed, restart after a miss, mean of 3 seeds, sim | Map 1: 87 → 95% (validation); Map 2: 57 → 79%; Map 3: 57 → 76%; misses 10.3 → 5.0 (Map 2), 12.0 → 6.7 (Map 3) | `docs/slides/data/plans-vs-buttons.json` (`experiments/e12_balanced_mix/jumps.py`) |
| Old streak measure (dropped: one late miss cuts every earlier streak) | Map 1: 41 → 63%; Map 2: 12 → 28%; Map 3: 9 → 16% | `c/button-streaks.json`, `c/plans-test-*.log` |
| Training | buttons: 600k runs per seed; plans: 60k runs; kept copy = best Map 1 check (so Map 1 is optimistic) | same |

## Q-table vs DQN (seed 999, sim)
| Agent | Plateau, mean of last 3 checks | Seed 17 / 43 | Source |
|---|---|---|---|
| DQN | 685 | 676 / 694 | `docs/slides/data/parallel-curves.json` |
| Q-table, step 1/visits, 1.2M runs | 647 | 646 / 647 | same |

- Sample efficiency: the 2-seed mean passes 640 after 50k jumps for DQN and 1.67M for the table, about 30× more. The table then plateaus about 40 below DQN.
- Both play greedily: the table takes the highest score in its row (a random plan only if the row is empty), DQN the highest Q-value. Neither searches or simulates while playing.
- From standing they are close: on fresh courses the table lands 1,106–1,112 of 1,200 jumps, DQN 1,122–1,123 (76 fresh jumps no plan can land). The gap is in chains.
- Fresh check (seed 5151, scored once, last copy of each learner, mean of 2 seeds): Q-table 657 (623 / 691), DQN 723 (724 / 722). Picking DQN's best validation copy instead gives 729 (736 / 722), so the pick adds only 6.
- Slides' models: the Q-table after 1.2M runs and DQN seed 17 at 600k steps, both the last copy; nothing is picked for either.
- From standing on validation, of the 1,113 jumps some plan can land: Q-table 1,091–1,099 over its last checks (about 98%), DQN 1,111–1,113 (about 100%).

## Why the table stalls (sim)
| Fact | Value | Source |
|---|---|---|
| Perfectly filled table, current rows | lands 686 of 692 landable states along its own chains (99.1%) | `experiments/e12_balanced_mix/results.json` → aliasing |
| Cells | 5,361 rows × 150 plans = 804k cells; 167k ever tried (21%) | `docs/slides/data/table-cells.json` |

## Wrong choices only (seed 999, sim)
Jumps no plan can land (impossible, or after a bad set-up) are skipped.

| Agent | Right plan picked | Wrong |
|---|---|---|
| Q-table | 94.4% (1,052 / 1,114) | 62 |
| DQN | 95.6% (1,054 / 1,103) | 49 |
| PPO | 95.9% (1,063 / 1,108) | 45 |

- In all 62 table mistakes the right plan had already been tried in that row but scored lower.
- 85 of 1,198 validation jumps (65 of 150 courses) have no plan that lands from standing; 49 of them are same-height 4-gaps.

## Live and test maps
| Map | Q-table (seed 17) | DQN (seed 17) | Where |
|---|---|---|---|
| Map 1 (validation) | 27/28, missed 19 | 28/28 | sim, restart on the next block after a miss |
| Map 2 (test) | 21/24, missed 15, 20, 24 | 21/24, missed 14, 15, 20 | same |
| Map 3 (test) | 22/28, missed 7, 11, 12, 13, 15, 21 | 22/28, missed 9, 11, 12, 15, 21, 26 | same |

- Seed 43: Q-table 27 / 21 / 24, DQN 26 / 19 / 24.
- DQN seed 17's step-300k copy (picked on validation, used before): 27 / 21 / 21.
- Live (first mix, earlier models): the Q-table after 1.2M practice runs landed all 28 Map 1 jumps in one take, video `docs/slides/img/live-final.gif`; DQN `dqn-plans-17` also landed 28/28 (not filmed). The retrained models have not been run live.
- First-mix sim for comparison: Q-table 28 / 21 / 22, DQN 28 / 22 / 22.

## Hard courses (sim, 200 courses = 1,600 jumps per set)
Built from the 15 jump shapes the Q-table (seed 17) rates lowest (1.7k–98k tries each). Baseline: random practice-mix courses of landable shapes only, since the hard pool holds only landable shapes. Last copies; the slide shows DQN and PPO as the mean of seeds 17 and 43 (DQN 84.3% → 41.2%, −51%; PPO 87.1% → 43.1%, −50%).

| Agent | Random landable courses | Hard courses | Change | From standing: random landable → hard |
|---|---|---|---|---|
| Q-table | 76.4% | 36.6% | −52% | 98.1% → 78.1% |
| DQN seed 17 | 85.8% | 40.4% | −53% | 99.9% → 95.7% |
| DQN seed 43 | 82.7% | 42.0% | −49% | 99.7% → 87.8% |
| PPO seed 17 | 87.1% | 49.8% | −43% | 99.2% → 92.4% |
| PPO seed 43 | 87.0% | 36.4% | −58% | 98.5% → 88.4% |

- Against all random courses (which include jumps no plan can land): Q-table 56.6%, DQN 59.6% / 62.0%, PPO 60.3% / 60.6%.
- An earlier 40-course run gave DQN 55% → 52% against all random courses; it was too small and used the unfair baseline.
- About 14 of 150 plans land a hard-course shape, against 63 for a typical shape.
- The table's best score per shape ranks shapes by how many plans land them with Spearman ρ = 0.75; DQN's best Q-value with 0.38 (190 landable shapes in the encyclopedia in `docs/slides/data/hard-maps.json`).

Source: `docs/slides/data/hard-maps.json` (DQN and PPO seed 17) and `hard-maps-seed43.json` (seed 43); the Q-table rows are identical in both.

## New jump shapes (e09 on the balanced mix, sim, train seed 17)
One shape group held out of practice at a time, tested from standing. Landed of landable held-out jumps; random = expected share for a random plan; control = trained with nothing held out.
On the slide: five groups, each a small slice of practice (share of the 15,990 practice jumps, 2,000 courses, seed 17): flat4 9.9%, gap3 13.2%, gap4 9.7%, drop3 4.2%, up1 20.2%. The same-height group (flat, 40.1%) is left off the slide as too big a hole; its numbers stay in the table below. The slide's bar is the mean of the practised (control) and never-practised runs: Q-table 54 / 74 / 70 / 76 / 69, DQN 87 / 100 / 95 / 100 / 97, PPO 80 / 100 / 100 / 100 / 94 (flat4, gap3, gap4, drop3, up1). PPO uses the same recipe as DQN: seed 17, 300k steps, keeps the copy that scores best on the selection set (seed 31). PPO practised / never practised: flat4 86 / 73, gap3 100 / 100, gap4 100 / 100, drop3 100 / 100, up1 97 / 90 (last copy: same except gap4 100 / 92, up1 98 / 90). No PPO run for the same-height group (left off the slide). Every held-out table still got the full 1.2M practice runs (flat4: 3.12M practice jumps vs 3.42M for the control).


| Held-out group | Landable (999) | Q-table | DQN kept / last | Random | Q-table control | 5151: Q-table / DQN |
|---|---|---|---|---|---|---|
| Same height, any gap | 425 | 38% (160) | 95 / 96% | 39% | 97% | 38 / 96% |
| Same height, 4-gaps | 79 | 22% (17) | 73 / 73% | 5% | 86% | 27 / 73% |
| Straight 3-gaps | 147 | 49% (72) | 100 / 95% | 24% | 100% | 58 / 100% |
| Straight 4-gaps | 121 | 40% (48) | 89 / 92% | 12% | 100% | 45 / 91% |
| 3-block drops | 45 | 53% (24) | 100 / 100% | 42% | 98% | 37 / 98% |
| 1-block climbs | 222 | 40% (88) | 94 / 93% | 40% | 98% | 47 / 94% |

- The Q-table is the slides' table: step 1/visits, 1.2M practice runs, seed 17 (`table-count-*`). DQN controls: 100% on every group.
- The older 120k-run base table (first e09) lands 40 / 0 / 48 / 33 / 42 / 44%: within a few points except same-height 4-gaps (0 → 22%) and drops (42 → 53%). Both stay near a random plan.
- The table plays its own row's best plan for 146 of 147 held-out 3-gaps: it reuses rows other jumps filled. It lands held-out same-height 3-gaps 100% (52/52), but 1-block climbs 0% (0/45) and one-block-down 3-gaps 24% (8/33).
- First mix, same group: table 75%. The drop is mostly which 3-gaps are tested: on the first mix 58% of them were drops of 2–6 blocks, which a random plan lands 38–65% of the time; now 88% are at −1, 0 or +1.
- Same-height 4-gaps are DQN's weakest group (73% of 79). They sit at the edge of the plans' reach: 49 of 128 cannot be landed by any plan.

Source: `experiments/e12_balanced_mix/transfer.json`.

## DQN upgrades (e11 on the balanced mix, sim)
Same DQN settings plus Double DQN (van Hasselt et al., 2016) and 3-step returns, 2 seeds each, 600k steps, checked at 25k, 50k and every 100k on seed 999.

| Variant | Validation, mean of last 3 checks (seed 17 / 43) | Fresh 5151, best copy per seed | Maps 1–3 total |
|---|---|---|---|
| Base | 685 (676 / 694) | 729 (736 / 722) | 69 / 69 of 80 |
| Double + 3-step | **721** (717 / 726) | **752** (736 / 767) | 73 / 68 of 80 |

- From standing every copy lands 1,119–1,123 of 1,200 fresh jumps; the gain is in chains.
- First mix: base 714, Double alone 697, 3-step alone 727, both 734 (validation); Double alone did not help, so it was not re-run.

## Not on the slides (kept for the record)
These agents use the simulator while playing or are outside the course comparison. All numbers here are from the first practice mix.

| Agent (seed 999, sim) | Streak | Source |
|---|---|---|
| Search over every plan (lower bound) | ≥ 911 | `experiments/e04…/optimality.json` |
| 2-jump lookahead (checks plans in the sim) | 907; 904 with plans in random order | `experiments/e08_decisions/` |
| Fitted-Q trees | 733 | e04 |

Live 2-jump lookahead: 28/28, 23/24, 25/28; its misses are jumps no plan can land. `docs/slides/data/live-lookahead.json`.
