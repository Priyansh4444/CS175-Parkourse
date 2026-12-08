# How close to optimal are we, and what is holding us back?

Research notes for the report, written 2026-12-08.
- All numbers are from the offline simulator. Nothing here was run live, and Maps 2–3 were not scored.
- Code: `gym/4-jump-plans` (#36) for the plan table and `gym/5-deep-rl` for DQN, PPO and fitted Q-iteration.
- Raw runs: `parkour-runs/jumpgym-{plans,hill,deep,ceiling}-20261208/`.

## The yardstick: fresh practice courses

Map 1 validation is too noisy to rank ideas. PPO's Map 1 streak score went 406 → 368 → 179 in three checks 10,000 steps apart. Every learner below is therefore judged on the same **150 fresh practice courses** (generator seed 999). No learner ever trains on them. Each course has 8 jumps.

- **Solo**: each jump tried once from standing (1,199 tries).
- **Chain**: jumps landed in a row from each course's start, summed (at most 1,200).

These courses come from the same generator as the training courses, so this measures generalisation to new courses of the same kind. It does not measure the maps.

## Three kinds of error

When the bot misses, one of three things went wrong:

| Error | Question | How we measure it |
|---|---|---|
| **Action error** | Could *any* of our moves have made it? | Exhaustive search over all 150 plans in the deterministic simulator |
| **State error** (aliasing) | Does the table lump together situations that need different moves? | Find rows where no single plan fits every visit; compare learners that see raw numbers |
| **Learning error** | The right move existed and the row could tell, but the table picked another | Compare with the search ceiling, and try learning tweaks |

The textbook name for "the best this action set allows" is *hierarchical optimality* (Dietterich 2000). Sutton, Precup & Singh (1999) point out that the best policy over options can be worse than the true optimum. The search ceiling below is exactly that hierarchical optimum, measured.

## Result 1: from standing, learning is at the ceiling

| Learner | Solo (of 1,199) | Share of ceiling |
|---|---|---|
| **Search ceiling** (best of 150 plans per jump) | **1,114** | 100% |
| Plan Q-table, 3 seeds | 1,050–1,105 | 94–99% |
| DQN over plans | 1,110 | 99.6% |
| PPO over plans, 2 seeds | 1,100–1,104 | 99% |
| Fitted Q-iteration (Extra-Trees), 2 seeds | **1,114 / 1,114** | **100%** |

The 85 jumps no plan lands (7%) are pure **action error**. Examples are gap 5 at rise −1 and gap 4 up 1, which human players land with strafe-jumps or by turning mid-air.

## Result 2: chains are where the table falls behind

![Chain landings by learner against the search ceiling](figures/chain-vs-ceiling.svg)

The chain ceiling comes from a depth-first search over every plan at every arrival state, with memo. On 20 of the 150 courses the search hit a 3-minute cap, so its 911 is a **lower bound**.

| Learner | Chain (of 1,200) | Share of ≥ 911 |
|---|---|---|
| **Search ceiling** | **≥ 911** | 100% |
| Plan Q-table (#36), 3 seeds | 550 / 568 / 621 | 60–68% |
| Plan Q-table, best learning tweak (LCB), 3 seeds | 665 / 609 / 612 | 67–73% |
| DQN over plans (seed 17) | 678 | 74% |
| PPO over plans (seeds 17, 43) | 714 / 748 | 78–82% |
| **Fitted Q-iteration, Extra-Trees** (seeds 17, 43) | **732 / 734** | **80%** |

### Learning tweaks change nothing (the table is at a local optimum)

Every change to *how* the table learns stays within the seed-to-seed noise of about ±40. All runs used 60,000 practice runs, and the numbers are the final held-out chain per seed (seed 17 / seed 43, plus seed 71 for lcb). The best combination averages about 640, against 591 for the baseline, which is still far below the trees' 733.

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
| nogo + lcb | – | 618 |
| Finer gap bins (quarter / tenth block) | State: cut the geometry finer | 573 / 558, 553 / 539 |
| Quarter-block gap + landing distance | State: cut the geometry finer | 494 / 504 |
| Lower-confidence-bound play ("lcb") | Optimism to explore, pessimism to exploit | 665 / 609 / 612 |

### The trees prove it is the table's bins

Fitted Q-iteration (Ernst, Geurts & Wehenkel 2005) learns from **the same practice jumps the table explored**, with the same 150 plans, γ and reward. The one difference: the trees read the raw numbers and pick their own cut points. It gains about 120 chain landings over the table and reaches the solo ceiling exactly. So the remaining table gap is **state error**: the hand-made bins lump together situations that need different plans. It is not a lack of exploration, and not the update rule.

The trees' feature importance says *which* numbers matter:
- distance to the landing centre (`ahead`), `rise` and `gap` dominate;
- arrival speed, distance to the edge and room behind barely matter.

So the table loses on jump *geometry*, not arrival details. Its rows cut gap at half-block bins and landing depth at whole blocks. On a turning jump the gap along the line is rarely a whole number.

Cutting the geometry finer by hand made things *worse* (494–573). Finer bins spread the same practice over more rows, so each row learns from fewer tries. This is the bias–variance trade-off of state aggregation. The trees escape it by cutting finely only where the returns differ. Their published name is adaptive or variable-resolution discretisation (Munos & Moore 2002, Uther & Veloso 1998).

### What PPO learned that the table did not

On held-out chains, PPO almost never presses forward in the air. Once over the landing block it either brakes or lets go. The table often keeps running ("go"), and from a moving start those plans miss 15 of 36 times, against 1 miss in 48 for PPO's choice. A "go" landing is a few ticks faster, so the table scores it a hair higher. The cost appears only on the next jump. Shape-row borrowing then makes that next jump look like a fresh standing start, which hides the cost. Yet banning "go" from the table did not help (605), because the bigger problem is the geometry bins above.

## Result 3: primitive buttons hit the sparse-reward wall

PPO over the seven buttons scored **0** Map 1 streak landings at every check:
- plain, for 3 million steps;
- with potential-based shaping, for 2.6 million steps. The potential was minus 10 × the distance to the landing centre (Ng, Harada & Russell 1999), which provably cannot change the best policy.
- with Jump-Start RL guides, for 1.9 million steps. Here a practice-trained plan table plays the first 0–30 button steps of each practice jump (Uchendu et al. 2023).

DQN over buttons was stopped at 700,000 steps, also at 0. A landing needs about 20 well-timed presses in a row, so random exploration almost never sees +100. "Closer is warmer" does not teach *when to jump*. Jump-start guides give the learner landings, but only partway through a jump, never the run-up from standing that validation asks for. Plans succeed because they make the run-up a single decision.

## So where are we?

- **From standing:** at the ceiling of our action set. Another learner will not add anything. Only new moves will: strafe-jumps, mid-air turns, and possibly a finer takeoff grid.
- **Chains:** a learner that picks its own bins (trees, or a network) reaches ~80% of the search ceiling. The plain table reaches 60–70%, and no learning tweak moves it. The fix is a better *state* description for the table, not more training. Hand-made finer bins made it worse, so the next table should split rows only where results disagree, as the trees do.
- **The other ~20%** is shared by every learner. It is the gap between the best learner and an all-knowing search, which knows exactly how each landing will leave the bot. The research suggests imitating the search (DAgger, Ross et al. 2011) to see whether a learner can close it.

## Honesty notes

- The final Q-tables, DQN and PPO each kept the copy with the best Map 1 score. Their Map 1 numbers, including PPO's 406/406, are therefore optimistic. Fitted Q-iteration used no Map 1 selection.
- The chain ceiling's 20 capped courses make it a lower bound, so every share above is an upper bound on the true share.
- Two seeds is thin for the deep learners. Results are within about ±40 between seeds.
