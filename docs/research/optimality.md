# How close to optimal are we, and what is holding us back?

Research notes for the report, written 2026-12-08.
- All numbers are from the offline simulator. Nothing here was run live. Maps 2–3 were not scored for this work, except once by accident for the aimed-PPO runs (disclosed below).
- Code: `gym/5-deep-rl` (DQN, PPO, fitted Q-iteration, search ceilings, hill-climb harness).
- Every number: `experiments/e04_deep_rl_and_ceiling/optimality.json`. Raw runs: `parkour-runs/jumpgym-{plans,hill,deep,ceiling}-20261208/`.

## The yardstick: fresh practice courses

Map 1 validation is too noisy to rank ideas. PPO's Map 1 streak score went 406 → 368 → 179 in three checks 10,000 steps apart. Every learner below is therefore judged on the same **150 fresh practice courses** (generator seed 999) that no learner trains on.

- **Solo**: each jump tried once from standing (1,199 tries).
- **Chain**: jumps landed in a row from each course's start, summed. The maximum is 1,199, because one course has 7 jumps.

Caveats:
- These courses come from the same generator as the training courses. Every jump type on them also occurs in training.
- We compared ideas on them, so they now act as a second validation set, not a test. A final comparison should use another untouched seed.

## Three kinds of error

When the bot misses, one of three things went wrong:

| Error | Question | How we measure it |
|---|---|---|
| **Action error** | Could *any* of our moves have made it? | Exhaustive search over all 150 plans in the deterministic simulator |
| **Generalisation error** | Did the learner fail to carry what it learned from similar jumps over to this one? | Same plans and same logged jumps, different learners |
| **State-detail error** | Does the learner's view of the situation leave out something that matters? | The same learner seeing the table's rounded row vs the raw measurements |

The textbook name for "the best this action set allows" is *hierarchical optimality* (Dietterich 2000). Sutton, Precup & Singh (1999) point out that the best policy over options can be worse than the true optimum.

The search gives approximately this optimum:
- states within 0.01 blocks are merged;
- on 20 of 150 courses the chain search hit a 3-minute cap, which leaves room for at most 65 more landings.

So the chain ceiling is a lower bound, between 911 and 976.

## Result 1: from standing, the good learners are at the ceiling

| Learner | Solo (of 1,199) | Share of ceiling |
|---|---|---|
| **Search ceiling** (best of 150 plans per jump) | **1,114** | 100% |
| Plan Q-table, copy picked on Map 1 (3 seeds) | 1,050 / 1,097 / 1,091 | 94–98.5% |
| DQN over plans | 1,110 | 99.6% |
| PPO over plans (2 seeds) | 1,104 / 1,100 | 99% |
| Fitted Q-iteration (Extra-Trees, 2 seeds) | **1,114 / 1,114** | **100%** |

The 85 jumps no plan lands are pure **action error**. They come in five shapes (gap / sideways / rise):

| Shape | Unlandable |
|---|---|
| 4 / 1 / flat | 24 of 30 |
| 5 / 0 / down 2 | 19 of 19 |
| 3 / 1 / up 1 | 16 of 18 |
| 5 / 1 / down 2 | 14 of 16 |
| 6 / 1 / down 5 | 12 of 12 |

## Result 2: on chains, the table's weak spot is how it generalises

![Chain landings by learner against the search ceiling](figures/chain-vs-ceiling.svg)

| Learner | Chain (of 1,199) | Share of ≥ 911 |
|---|---|---|
| **Search ceiling** | **≥ 911** | 100% |
| Plan Q-table, copy picked on Map 1 (3 seeds) | 550 / 568 / 621 | 60–68% |
| Plan Q-table after all 60,000 runs (2 seeds) | 606 / 576 | 63–67% |
| DQN over plans (300k plan steps) | 678 | 74% |
| PPO over plans (300k plan steps, 2 seeds) | 714 / 748 | 78–82% |
| Fitted Q-iteration, Extra-Trees (the table's own 60k runs, 2 seeds) | **732 / 734** | **80%** |

### The decisive comparison: same data, different learners

Fitted Q-iteration (Ernst, Geurts & Wehenkel 2005) learns from **exactly the practice jumps the table played** while learning. The landing totals in `data.npz` match the table's training logs. The plans, γ and reward are also the same. Only the learner changes:

| Learner, on the same ~146k logged jumps | Chain (seeds 17 / 43) |
|---|---|
| A *batch* table: the table's rows and borrowing, solved exactly | 445 / 425 |
| The online plan Q-table itself | 606 / 576 |
| Extra-Trees that see **only the table's rounded row** | 704 / 686 |
| Extra-Trees that see the raw measurements | 732 / 734 |

Reading it from the top:
- **Solving the table's cells as a batch does not help.** The batch table has the same rows, borrowing and tried cells as the online table (80,198 of ~611,000), yet it scores ~150 fewer. Its scores are plain averages updated over 30 sweeps. Why it is worse is not isolated; likely causes are maxing over noisy estimates and fixed tie-breaks.
- **Sharing across rows and plans is worth about +105.** The trees, seeing the same rounded rows as the table, carry what one cell learned to nearby rows and similar plans. Their most-used plan features are takeoff distance and run vs walk (`experiments/e04_deep_rl_and_ceiling/tree-importance.json`, impurity-based). This +105 mixes sharing with batch fitting, but batch fitting alone did not help the table, so sharing is the likely source.
- **Finer state detail is worth only about +40.** Raw measurements add little beyond the rows.

So the remaining table gap is mostly **generalisation**, which is the function-approximation lesson of the course. It is not exploration, and only partly the bins.

### Tweaks to the table that did not close it

All runs used 60,000 practice runs. Chain is given as seed 17 / seed 43, plus seed 71 for lcb.

| Tweak | Idea (course concept) | Chain |
|---|---|---|
| Baseline | – | 606 / 576 |
| Visit-count α | Step size 1/n, so averages settle | 621 / 636 |
| ε decay | Less exploring late in training | 587 / 631 |
| Prioritised practice (PLR-style) | Replay the jump shapes it misses most | 592 / 605 |
| All three together | – | 650 / 628 |
| Bootstrap from own row only ("own") | No optimistic borrowing for the next jump | 617 |
| No "keep running in the air" plans ("nogo") | Copy PPO's habit of braking | 605 |
| nogo + own | – | 606 |
| Lower-confidence-bound play ("lcb") | Optimism to explore, pessimism to exploit | 665 / 609 / 612 |
| nogo + lcb | – | 618 |
| Finer gap bins (quarter / tenth block) | State: cut the geometry finer | 573 / 558, 553 / 539 |
| Quarter-block gap + landing distance | State: cut the geometry finer | 494 / 504 |
| Backoff: borrow from 4 ever coarser rows | Sharing: more levels than just the shape row | 597 / 608 |
| Backoff + visit-count α | – | 665 / 620 |

- **Learning tweaks:** none gains more than about 50 on average (60 on one seed, count-43). The tweaks were picked by looking at this same held-out set, with 1–3 seeds each. They were run with the scratch scripts that became `parkour/jumpgym/hill.py` (same training logic).
- **Finer bins:** they make things worse, because they spread the same practice over more cells, so each cell has fewer tries.
- **Backoff:** a ladder of coarser rows did not add the sharing the trees find. The trees also share across *similar plans* (takeoff distance, run vs walk), which no row ladder can.
- **Reproducibility:** the committed `parkour/jumpgym/hill.py` reproduces the scratch baseline exactly (chain 606, solo 1,097, Map 1 233 at 60k runs).
- **The right fix:** share across cells, not cut them finer. Options are adaptive bins (Munos & Moore 2002), tile coding, or simply a tree or network as above.

### What PPO learned that the table did not

On held-out chains, PPO almost never keeps pressing forward in the air. Once over the landing block it either brakes or lets go. The table often keeps running ("go"). From a moving arrival with keep-speed plans, those "go" choices missed 15 of 36 times; PPO's keep-speed-and-brake choice missed 1 of 48.

The reason: a "go" landing is a few ticks faster, so the table scores it a hair higher, and the cost appears only on the next jump. Banning "go" from the table did not help (605), though, which fits the generalisation story above.

## Result 3: buttons alone, the greedy policy never landed a jump

PPO over the seven buttons ran on one seed per variant, for 3 million steps each. Its greedy policy landed **0** Map 1 jumps at every check:
- **Plain.**
- **Potential-based shaping.** Potential = −10 × the distance to the landing centre (Ng, Harada & Russell 1999). This leaves the best policy unchanged but cannot teach *when* to jump.
- **Jump-Start RL guides** (Uchendu et al. 2023). A practice-trained plan table plays the first 0–30 button steps of each practice jump. The learner then does see landings in practice, but it never learned the run-up from standing.

DQN over buttons was stopped at 700,000 steps, also at 0. A landing needs about 20 well-timed presses in a row. Plans succeed because they make the run-up a single decision.

## Final check on untouched courses

After every choice above was made, the main learners were scored **once** on 150 practice courses from a seed never used before (4242; `experiments/e04_deep_rl_and_ceiling/fresh-4242.json`):

| Learner | Chain (seed 17 / 43) | Solo (of 1,200) |
|---|---|---|
| Plan Q-table after 60k runs | 645 / 650 | 1,119 / 1,111 |
| DQN over plans | 723 (seed 17 only) | 1,126 |
| Trees seeing only the table's row | 741 / 748 | 1,125 / 1,106 |
| PPO over plans | 773 / 806 | 1,123 / 1,122 |
| Trees on raw measurements | **815 / 797** | **1,131 / 1,131** |

These courses are slightly easier, but the order and the gaps match:
- sharing across situations is worth about +95;
- raw detail is worth about +60 more.

## Result 4: twenty times more practice, trained in parallel

Question: is the table just short of practice? Its 60,000 runs are only ~146k jumps, half of DQN's 300k.

- **How:** `experiments/e05_parallel_table/parallel.py` runs the same Q-learning on 14 processes. Each round, every worker plays 1,000 runs on its own copy, then the copies are merged: each score becomes the average of the workers' scores, weighted by how many new tries each gave it. It is like 14 students practising separately and pooling notes every few minutes.
- **Speed:** 60k runs in about a minute instead of eight; 1.2M runs (3.5M jumps) in about 21 minutes.
- **No Map 1 picking.** "Plateau" = mean held-out chain of the last three checks, because one check swings by about 40.

| Learner | Jumps of practice | Chain plateau |
|---|---|---|
| Table, plain (2 course setups) | 3.4M | 659 / 659 |
| Table, visit-count step size (2 seeds) | 3.5M | 681 / 678 |
| Finer rows, now with the data to fill them (quarter gap / + landing distance / + backoff) | 1.6–1.7M | 671 / 630 / 663 |
| DQN, no picking (2 seeds; mean of the 200k / 300k / 600k checks) | 0.6M | 710 / 712 |

- **DQN is about 20–40× more sample-efficient.** It gets 640+ chain after 25–50k jumps; the table needs about a million.
- **The table catches up, then stops.** With enough practice it ties the Map-1-picked DQN head to head (solo: both land 1,101 jumps; DQN alone 9, table alone 3; longer chain on 21 vs 22 courses). It levels off 30–50 below DQN trained without picking.
- **Finer rows still do not help,** even with 10× more practice to fill them. So the ceiling is not "too few tries per row" any more.
- **Revised reading of Result 2:** at 146k jumps, most of the table's gap was *slow learning*, because it shares nothing between rows; more practice fixes that. What is left (~30–50 to DQN, ~50 to the trees, ~230 to the search) is what a row-by-row learner cannot express.

## So where are we?

- **From standing:** at the ceiling of our action set with the trees, DQN and PPO. Only new moves will help.
  - First new move tried, on branch `gym/6-aim`: aim at the *near part* of the landing block instead of its centre. It makes 21 of the 85 unlandable jumps landable: gap 3 sideways up 1 (12 of 16) and gap 6 sideways down 5 (9 of 12).
  - PPO over the 300 plans (#39) reached held-out chain 748 / 759, against 714 / 748 (+34 / +11, two seeds, Map 1 picks: not a clear gain yet). Solo totals are about the same; per-jump results were not saved, so whether it uses the new jumps is not known.
  - Disclosure: those two PPO runs also scored Maps 2–3 once, through an old default (Map 2 streaks 123 / 109 of 300, Map 3 97 / 91 of 406; the #36 tables scored 107–129 and 62–89). Nothing was tuned on them.
- **Chains:** a learner that shares across situations (trees, PPO) reaches about 80% of the search ceiling, DQN 74%, the table 60–68%.
  - For the table, about half of its gap was slow learning: 20× more practice (Result 4) lifts it from ~600 to ~680. After that it stops, and finer rows do not help. The rest needs sharing between rows (generalisation).
- **The rest:** the last ~20% is what an all-knowing search finds and no learner does. One way to attack it is to train a learner to imitate the search (DAgger, Ross et al. 2011).

## Honesty notes

- **Map 1 selection.** The tables, DQN and PPO kept the copy with the best Map 1 score, so their Map 1 numbers, including PPO's 406/406, are optimistic. That copy can also be an early one (the tables were picked at 16k, 34k and 60k runs), so both table rows are shown. Fitted Q-iteration used no Map 1 selection.
- **Budgets.** DQN and PPO had 300k plan steps. The tables and trees had the ~146k jumps of 60,000 practice runs. Result 4 gives the table 3.5M jumps and shows DQN's curve without picking.
- **Interrupted runs.** The DQN curves stopped at 600k jumps (the session ended before 1M); the finer-row tables were rerun at 600k runs on 5 workers each.
- **Seeds.** Two seeds is thin for the deep learners and the trees. The button variants had one seed each.
- **Feature importance.** It is impurity-based. Arrival speed matters little partly because most practice decisions are standing starts.
