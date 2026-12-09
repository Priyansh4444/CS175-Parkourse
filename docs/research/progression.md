# Parkourse: how the project got from button-mashing to jump plans

Research notes for the CS 175 report and presentation.
Sources: every PR in `Priyansh4444/CS175-Parkourse` (#1–#36, open and closed, read with `gh pr view` / `gh pr diff`), the repo `README.md`, and `parkour/jumpgym/README.md` §1–8 (branch `gym/4-jump-plans`).
Compiled 2026-12-08. Anything I worked out myself rather than read is marked **(inferred)**.

All numbers are from the offline simulator (prismarine-physics on blocks built from the map CSVs) unless marked **live** (a real headless Minecraft server).

---

## The problem in one paragraph (for a beginner)

A bot stands on a block in Minecraft and must jump to the next block, then the next, along a course. Maps 1, 2 and 3 have 28, 24 and 28 jumps (80 in total). The bot has seven buttons: `idle`, `walk`, `run`, `walk_jump`, `run_jump`, `back`, `sneak` (#10). In most stages a button is held for two game ticks, after which the bot reads its position, velocity and whether it is on the ground (#1). The reward has been the same since teammate Xachuen's PR #7: **+100 for landing, −100 for falling, −1 per step**, with a 50-step limit. The difficulty is that a jump is decided by tiny details: a block-and-a-half of run-up, sprint speed, and taking off in the last fraction of a block before the edge.

---

## Stage 0: Plumbing (#1, #2, #3, #7, #10, #17)

| PR | What |
|---|---|
| [#1](https://github.com/Priyansh4444/CS175-Parkourse/pull/1) | Two-tick input interface with seven actions, returning position, velocity and ground contact |
| [#2](https://github.com/Priyansh4444/CS175-Parkourse/pull/2) | Run a local Minecraft 26.1.2 server headless and attach a viewer |
| [#3](https://github.com/Priyansh4444/CS175-Parkourse/pull/3) | Load all three course worlds |
| [#7](https://github.com/Priyansh4444/CS175-Parkourse/pull/7) (Xachuen) | Reward and episode-ending rules: +100 land, −100 fall (1 block below the target), −1 per step, timeout at 50 steps. Has an unused `PROGRESS_WEIGHT = 0` shaping term |
| [#10](https://github.com/Priyansh4444/CS175-Parkourse/pull/10) | Tabular Q-learning core: state = target-relative x/y/z offsets in **half-block** bins + velocities in 0.1 b/t bins + on-ground; epsilon-greedy; terminal states skip the future value |
| [#17](https://github.com/Priyansh4444/CS175-Parkourse/pull/17) | Stricter Python lint |

**Course concepts.** *Sparse reward*: the only real signal is ±100 at the end of a jump. The progress-shaping term was written but left at 0. *State representation*: the first state is "where is the target relative to me, how fast am I going", chopped into bins.

---

## Stage 1: Headless map runs and demonstrations (#11–#15)

**What was tried.**
- [#11](https://github.com/Priyansh4444/CS175-Parkourse/pull/11): a training command on the **first jump** of each real map, resetting to the map's start each time. "I ran 48 attempts on the original Map 1 and short runs on Maps 2 and 3."
- [#12](https://github.com/Priyansh4444/CS175-Parkourse/pull/12): an optional `yaw` on each step, so code can turn the bot toward the next landing.
- [#13](https://github.com/Priyansh4444/CS175-Parkourse/pull/13), [#14](https://github.com/Priyansh4444/CS175-Parkourse/pull/14), [#15](https://github.com/Priyansh4444/CS175-Parkourse/pull/15): `parkour.full_course` runs a **whole map** headless from a **recorded successful run** (a demonstration CSV of states, actions and headings). The "policy" is a lookup keyed by (platform, step). If the bot's frame drifts more than 0.08 blocks or 0.03 b/t from the recording, it raises an error (read from the #13 diff).

**Why.** We needed proof that the pipeline (server, protocol, headings, landing detection) can finish a full course, and a reference run to compare learners against.

**Why it seemed reasonable.** Minecraft physics is deterministic. Replaying the same inputs from the same start gives the same run, so a recording proves the course is completable with these seven buttons.

**What happened.**
- #13: all 28 Map 1 jumps in one headless run from a single reset.
- #14: all 24 Map 2 jumps.
- #15: all 28 Map 3 jumps, but only after **lowering landing 21 by one block** on a temporary copy. The README says it is "a five-block gap, past the estimated reach of a normal jump". #15 was checked with unit tests only; "I did not rerun the live server."

**Why it was superseded.** It is not learning. The README says plainly: "This run measures completion on the demonstrated course." The policy memorises one trajectory and crashes as soon as the bot leaves it. Later, #21 also found that the Nov 29 "10/10 checkpoints … started every map from one guided landing, so they weren't unguided either."

**Course concepts.** This is the extreme case of *overfitting*: a perfect score on the one trajectory it saw, and zero *generalization*. It also shows *partial observability* being ignored, because the policy is indexed by time step, not by what the bot sees.

---

## Stage 2: Unguided tabular Q-learning on each map's first jump (#20, #21, #22)

**What was tried.**
- [#20](https://github.com/Priyansh4444/CS175-Parkourse/pull/20) (closed, same day): a TypeScript `sim/` that **enumerated ~1,485 jump routines** (heading offset, back-steps, approach ticks, air ticks) and kept the best per takeoff-position bin. It reported 99/100 landings on a hard jump, 90/90 generated 8-jump courses, and 168/168 live single jumps. Closed without a comment. **(inferred)** Reason: it was a search over routines, not RL, and #21 (merged the same day) did the course-required Q-learning in the Python stack. Its "routine" idea comes back in #24 and #36.
- [#21](https://github.com/Priyansh4444/CS175-Parkourse/pull/21) (merged): Q-learning **from an empty table with no demonstrations**, on an offline simulator that matched live outcomes on 120/120 episodes. Key changes:
  - exploratory actions are **held for 1–4 steps** so random play builds sprint speed
  - landing episodes are **replayed backward twice** so the +100 reaches the run-up
  - bins refined to **quarter blocks** and 0.05 b/t, because "with half-block bins, Map 3's back-up and run-up fall into the same state"
  - training stops when 3 greedy checks in a row land
- [#22](https://github.com/Priyansh4444/CS175-Parkourse/pull/22) (merged): **one shared table** for the first jumps of all three maps.

**Why.** Stage 1 was memorisation. The course asks for an agent that learns from reward alone.

**Why it seemed reasonable.** One jump from a fixed start is a small, deterministic MDP, so tabular Q-learning should solve it if exploration ever reaches the reward.

**What happened (#21, seed 17).**

| | Map 1 | Map 2 | Map 3 |
|---|---:|---:|---:|
| Random actions (2,000 attempts) | 4.5% | 0.4% | 0.05% |
| Old defaults (ε 0.65→0.10, 40 episodes), live | 5/40 | 0/40 | 0/40 |
| Episodes until the table passed | 15 | 574 | 3,358 |
| Saved table, live | 40/40 | 40/40 | 40/40 |

Across 8 seeds, Map 3 needed 1,357–5,430 episodes. #22's shared table landed 40/40 on each map, sim and live, after 3,947 episodes (README).

**Why it was superseded.** It only covers the **first jump from one fixed start and heading**. In #24's test, the frozen per-step table landed only **40/100, 5/100 and 3/100** from slightly shifted starts (±0.2 blocks). It had learned one path, not a skill.

**Course concepts.**
- *Exploration vs exploitation / epsilon-greedy*: random landing rates of 0.4% and 0.05% show why plain ε-greedy is nearly hopeless here. Holding a random action for several steps is a practical fix: a form of temporally extended exploration **(inferred framing)**.
- *Sparse reward and credit assignment*: backward replay of the trace pushes the +100 back through the run-up. This is the same idea as eligibility traces or experience replay **(inferred link)**.
- *State representation and aliasing*: half-block bins merged "backing up" and "running up" into one state. Two situations that need different buttons looked identical.
- *Overfitting*: 40/40 from the nominal start, but 3/100 from a start shifted by up to 0.2 blocks.

---

## Stage 3: Grounded routines, one decision per jump (#23, #24, #25; all closed)

**What was tried.**
- [#23](https://github.com/Priyansh4444/CS175-Parkourse/pull/23): when the frozen table is predicted to miss from a shifted start, fall back to a **simulator-planned routine**. Result: 100/100 per map in sim and 50/50 live.
- [#24](https://github.com/Priyansh4444/CS175-Parkourse/pull/24): learn **one whole routine per jump**, chosen while on the ground and then played open-loop. A routine is back up 0–8 ticks, run 0–14 ticks, sprint-jump, then 2–16 air ticks: 600 routines in all. Each routine is scored by its measured return from 100 shifted training starts. This makes it a **contextual bandit**.
- [#25](https://github.com/Priyansh4444/CS175-Parkourse/pull/25): packaged two learners. One is a model-free grounded Q-table (binned state → best routine). The other is a model-based **trajectory table** (stored routine paths → pick the one that lands). It also added held-out-split tests and the first "encyclopedia" of 65 jump types × 30 starts.

**Why.** The per-step table broke when the start moved by a fraction of a block. Choosing once, on the ground, removes about 20 noisy decisions per jump.

**Why it seemed reasonable.** Human players commit to a jump before they leave the ground. A short list of routines is far easier to explore than every button sequence.

**What happened.**

| | Map 1 | Map 2 | Map 3 |
|---|---:|---:|---:|
| Frozen per-step Q-table, 100 held-out shifted starts (#24) | 40 | 5 | 3 |
| Grounded routine, 100 held-out shifted starts (#24) | 100 | 100 | 100 |
| Grounded routine, live (51 starts) (#24) | 51 | 51 | 51 |
| Trajectory table, never saw the maps (#25) | 100 | 98 | 99 |

Encyclopedia (#25, held out): trajectory table **1,004/1,052 (95.4%)** of reachable starts, against **269/1,052 (25.6%)** for the grounded Q-table trained on generated jumps.

**Why it failed or was superseded.**
- #23 was closed with this comment: "the packaged version presents learned-only controllers. The simulator-planned recovery stays as an upper bound in the write-up, not as a shipped controller." In other words, it was planning, not learning.
- #24 lists its own limits: "**Not RL exploration**: every routine is tried from every training start … closer to a learned lookup of simulator outcomes than to trial-and-error RL." Also, "the geometry key must match exactly, so this doesn't generalize to new jump shapes."
- #25 was closed with no comment. **(inferred)** It still covered only first jumps and had no chaining. Its strongest learner was the model-based lookup, not Q-learning. On held-out jump types the grounded Q-table reached only 25.6%. And teammate PR #26 (merged the next day) took the main branch in the per-jump, chained direction.

**Course concepts.**
- *Temporal abstraction (options / macro-actions)*: a routine is a hand-built option, one decision covering a whole jump. This is the first appearance of the idea that wins in #36.
- *Credit assignment*: one decision per episode makes it a bandit, so there is no credit to spread.
- *Generalization*: an exact geometry key cannot transfer to unseen shapes.
- *Train/validation/test discipline*: #25's `test_splits.py` "caught Map 1's first jump in the training grid", which was a real leak.

---

## Stage 4: Teammate's per-jump tables, chained into a course (#26, merged, author Xachuen)

**What was tried.** [#26](https://github.com/Priyansh4444/CS175-Parkourse/pull/26) trains **one Q-table per jump** from the platform CSVs. The course is then run by handing control to the next jump's table on the landing tick, carrying the bot's real position and speed. A failed or missing jump resets onto the next takeoff platform. "Mixed" training also practises from recorded arrivals at 90%, 100% and 110% of the observed speed.

**Why.** It was the first attempt at full courses with learned (not recorded) control.

**Why it seemed reasonable.** Stage 2 showed that a table can master one fixed jump. So: one table per jump, then stitch them together.

**What happened.**
- **Standalone tables** (README, seed 17): learned 28/28, 23/24 and 25/28 jumps. Every failure is "a gap of 6 to 6.5 blocks center to center with a drop, attempted from a standstill: Map 2 jump 15 and Map 3 jumps 12, 15, and 21."
- **Chained standalone tables**: 15/28, 13/24 and 14/28 landed, with longest chains of only **2, 3 and 1**. "The bot lands near the edge of the platform while still moving, and the next table only trained from a standing start in the middle, so it has no values for that state."
- **Mixed tables**: 59/80 per evaluation seed (vs 49–53 before). Speed-perturbed starts: 330/568 (vs 187/568). Live: 19/28, 16/24 and 16/28.

**Why it was superseded.** "Each table is specific to one familiar jump geometry." It needs resets to get through a course, and it cannot handle a jump it has not trained on.

**Course concepts.**
- *Distribution shift and partial observability*: the state at the start of a jump depends on how the previous jump ended, which the table never saw in training.
- *Curriculum*: mixed starts add practice states drawn from real arrivals.
- *Overfitting*: 80 separate tables means zero sharing between jumps.

---

## Stage 5: One tile-coded table for every jump (#27–#32, stacked)

A six-PR stack that "ports the research's best shared Q-table controller into `main`". It was based on `main` after #26.

| PR | Change | Measured effect (seed 17, sim) |
|---|---|---|
| [#27](https://github.com/Priyansh4444/CS175-Parkourse/pull/27) **open** | **Re-aim** the heading at the target every grounded step (sideways slide plus no strafe button had left the bot aimed past the target) | Neutral on #26's per-jump tables. On the shared table, Map 3 jump 2 went from 0/20 to 20/20 and route landings from 65 to 110, with no retraining: "the shared table's biggest single fix" |
| [#28](https://github.com/Priyansh4444/CS175-Parkourse/pull/28) **open** | **Jump frame**: measure the state along the heading (distance to the target edge, to the takeoff edge, height, forward/vertical/sideways speed, side margin), so rotated or mirrored jumps look identical. **Split by shape**: 55 train, 16 validation and 9 held-out jumps, with no shape in two sets | Infrastructure only |
| [#29](https://github.com/Priyansh4444/CS175-Parkourse/pull/29) **open** | **One tile-coded Q-table** for all 80 jumps: three overlapping coarse grids, α 0.16, γ 0.97, 24,000 episodes, ε 0.85→0.08 | Validation 61/192, held-out 42/108, **80** route landings (of 960) |
| [#30](https://github.com/Priyansh4444/CS175-Parkourse/pull/30) **open** | **Chained practice**: carry each landing into the next training jump, plus a coarse clipped "backbone" tile | Validation 92/192, held-out 78/108, route **80 → 239**. Research arms: chained 316 vs isolated starts 160 mean route landings |
| [#31](https://github.com/Priyansh4444/CS175-Parkourse/pull/31) **open** | **Fallback lookup**: fill unseen rows from the nearest learned neighbour instead of zeros (zeros meant a random button) | Validation 158/192, held-out 101/108, route **239 → 419**; Map 1 all 28 in a row. Research: 268 → 316 over 10 tables, p = 0.004 (uncorrected) |
| [#32](https://github.com/Priyansh4444/CS175-Parkourse/pull/32) **closed** | **Average** 5 replicate tables | Sim 357, **live 347** route landings; 34/36 live routes ended on the same jump as sim. Closed: "+22 route landings, not significant … costs 5× the training" |

**Why.** #26 could not share anything between jumps. One table that describes every jump the same way should transfer.

**Why it seemed reasonable.** Jumps really are similar after rotation. Tile coding is the textbook way to get generalization out of a table: nearby states share weights.

**Why it was superseded.**
- It **trains on the map jumps themselves**, so its "held-out" set is only 9 jumps from the same maps.
- It needs extra machinery (tiles, backbone tile, nearest-neighbour fill, averaging) to cover states the table never visited.
- Known ceilings from #32: Map 3 jumps 12, 15 and 21 need a back-up while facing away from the target, which the forward buttons cannot do. Map 2 jump 15 is landable but training never found it. Map 2 breaks on jump 2 from the spawn.
- The jumpgym rewrite (#33) restarted from `main`, "independent of #27–#31". I verified that none of #27's commits is an ancestor of `gym/4-jump-plans`, and that `parkour/jumpgym/` does not import `general`, `tiles` or `courses.direction`.

**Course concepts.**
- *Function approximation (tile coding)*: overlapping grids share values between nearby states.
- *State representation*: the egocentric jump frame makes rotated and mirrored jumps equivalent.
- *Train/validation/test split by shape* is a direct answer to *overfitting*.
- *Curriculum*: chained practice is the clearest single gain.
- *Partial observability*: a missing heading feature caused the re-aim bug.
- The averaging result is a lesson in variance and statistical significance.

---

## Stage 6: jumpgym, a per-tick table trained only on practice courses (#33, #34, #35)

**What was tried.**
- [#33](https://github.com/Priyansh4444/CS175-Parkourse/pull/33) builds the environment:
  - Every jump is **three numbers: gap, side and rise**. Every direction folds into a 0–45° wedge.
  - Practice courses are generated from a catalog bounded by the Minecraft Parkour Wiki and by measured simulator reach (widest clearable gap per rise: +1→3, 0→4, −1→4, −2→5, −3→5, −4→5, −5→6, −6→6).
  - `ParkourEnv` is a Gymnasium environment whose observation is measured along the takeoff→landing line.
- [#34](https://github.com/Priyansh4444/CS175-Parkourse/pull/34) trains **one plain Q-table** (no tiles, no fill-in):
  - Rows are built from physics: edge distance in 0.25-block boxes, speed in 0.05 b/t boxes.
  - α 0.2, γ 0.95, ε 0.5→0.05 with random buttons held 1–4 steps, and 2 backward replays.
  - 600,000 practice runs (~55 min/seed). **Training never touches a map.**
  - Map 1 = validation (picks the saved copy). Maps 2–3 = test.
- [#35](https://github.com/Priyansh4444/CS175-Parkourse/pull/35) reports results for seeds 17, 43 and 71.

**Why.** Stage 5 trained on the very maps it was scored on. A course project should show a clean train/validation/test split and real transfer to layouts the agent has never seen.

**Why it seemed reasonable.** The three-number description covers every map jump (all 80 are straight, side 0). If the row is physically meaningful, a table filled on random practice courses should already have values for every map moment.

**What happened (seeds 17 / 43 / 71).**

| | Map 1 (val) | Map 2 (test) | Map 3 (test) |
|---|---|---|---|
| Solo, from standing | 25 / 24 / 27 of 28 | 15 / 16 / 20 of 24 | 16 / 17 / 23 of 28 |
| Route from start | 18 / 20 / 18 | 0 / 6 / 0 | 0 / 0 / 0 |
| Streaks from every start | 145 / 137 / 192 of 406 | 29 / 48 / 80 of 300 | 25 / 39 / 53 of 406 |
| "Sprint, jump near the edge" baseline (streaks) | 16 | 10 | 8 |
| Unseen rows | 0% | 0% | 0% |

- It transfers: 31–43 of the 52 test jumps land alone.
- It is far above the scripted baseline.
- It reaches **0% unseen rows**, so the tiles and fill-in from Stage 5 are not needed.

**Why it failed or was superseded.**
- **Validation plateaued at about 24 of 55 after ~100k runs**, and a 9-setting sweep "all ended near the same score".
- 5 of 6 test routes scored 0, because both test maps open with the hardest standing jump of their type.
- In per-route landings it scored **216–312 of 960**, below the old tiled stack's **292–419**. #35 calls this "a rough comparison", since the code and start rules differ.
- The diagnosis in README §7: rows were not the problem, **the choice was**.
  - About 20 button choices share one ±100.
  - One row such as "0.75 blocks from the edge, slow" occurs on both a 2-gap and a 4-gap run-up.
  - Every failed Map 1 chain started from a moving landing.
  - A 2-tick decision step can skip the last-moment takeoff a long jump needs.

**Honesty notes from the README:** the Map 1 copy is the best of 600 noisy checks, so it is optimistic. A pilot sweep had scored Maps 2–3 before the final numbers.

**Course concepts.**
- *Generalization with a proper train/validation/test split*.
- *State representation* designed from physics.
- *Aliasing*: the same row on different gap lengths.
- *Credit assignment over ~20 steps* with *discount* γ = 0.95.
- *Epsilon-greedy with held random actions*.
- *Curriculum* via a generated catalog.
- A *validation-selection bias* caveat on the Map 1 numbers.

---

## Stage 7: Jump plans and the jump encyclopedia (#36)

**What was tried.** [#36](https://github.com/Priyansh4444/CS175-Parkourse/pull/36) replaces "one button every 2 ticks" with **one plan per jump**.

- A plan is four choices a parkour player would recognise (`plans.py`):
  - **run-up**: keep the landing speed, or stop, back up to 0 / 0.8 / 1.6 blocks from the edge (or as far as the block allows), and stop again
  - **pace**: sprint or walk
  - **takeoff**: jump at once, or at 0.5 / 0 / −0.25 / −0.5 blocks from the edge
  - **air**: keep going, let go, or brake once over the landing block
- 5 × 2 × 5 × 3 = **150 plans**. They act every tick and read only what the bot measures, never which map or jump it is on.
- `PlanEnv` makes one gym step equal one whole jump.
- The Q-table makes one choice per jump with α 0.1, γ 0.9, and ε 0.1 after trying every untried plan once. It has a **shape row** fallback: an untried plan borrows the score of the jump's shape (gap, rise, block lengths).
- Arrival replay was tried and dropped (pilot validation 374 with it, 381 without).

**Why.** The §7 diagnosis says the per-tick table had too many choices per reward, ambiguous rows, and a step too coarse to time a takeoff. "Stopping first … turns any landing, fast or slow, into the same standing start. So the long-standing weak spot, chaining after a moving landing, becomes the solved problem of a standing jump."

**Why it seemed reasonable.** This is how human parkour players think about a jump: stop, back up, sprint, jump at the edge. It cuts the decision problem from ~20 choices per jump down to one, while keeping learning in charge of *which* plan suits *which* jump.

**What happened (seeds 17 / 43 / 71; per-tick #35 in brackets).**

| | Map 1 (val) | Map 2 (test) | Map 3 (test) |
|---|---|---|---|
| Solo | 28/28/28 of 28 (25/24/27) | 23/23/23 of 24 (15/16/20) | 23/23/25 of 28 (16/17/23) |
| Route | 28/28/28 (18/20/18) | 13/13/6 (0/6/0) | 1/11/6 (0/0/0) |
| Streaks | 302/368/330 of 406 (145/137/192) | 107/129/123 of 300 (29/48/80) | 62/89/76 of 406 (25/39/53) |
| Streaks, share of max | 82% (39%) | 40% (17%) | 19% (10%) |

- Solo test jumps: **46–48 of 52**, up from 31–43. "49 is the practical best", because of Map 3's three gap-5-at-rise-−1 jumps.
- Shape-row borrowing took the pilot's best Map 1 validation from **166 to 374** of 406.
- Speed: 60,000 practice runs take ~7 min per seed, against ~55 min for 600,000 per-tick runs.
- **(inferred)** On the same "route landings out of 960" yardstick as Stage 5 (route × 12 starts, since the simulator is deterministic): plans score **480–624**, against 292–419 for the tiled stack, which trained on the maps, and 216–312 for the per-tick table. This is my own arithmetic on the README numbers, and the start rules differ, so treat it as rough.

**The encyclopedia (README §8).**
- For every straight jump from standing on a 1×1 block, the simulator tried all 150 plans.
- *Beliefs match physics*: on 36 of 37 landable types, all three seeds' favourite plans really land.
- *Hard means few plans work*: gap 4 flat (9 plans), gap 6 down 5 (9), gap 3 up 1 (15). The table's score is lowest there (~300–450, against ~850 for easy jumps).
- *Learning speed follows the odds*:

  | Jump | Plans that land | Favourite first lands after | Tries of that shape by then |
  |---|---|---|---|
  | gap 1 down 1 | 105 | 250 runs | 2 |
  | gap 4 flat | 9 | 2,000 runs | 62 |
  | gap 3 up 1 | 15 | 4,000 runs | 100 |

  "With 9 good plans out of 150, random guesses need about 17 tries on average."
- The **maps lean on hard jumps**: gap 4 flat is 17 of the 80 map jumps, but practice picks it only about 1 time in 68.
- Gap 5 down 1, gap 5 down 2 and gap 4 up 1 are inside the wiki's limits, but no plan lands them: "the bot cannot strafe or turn mid-air like a skilled player".

**What is still weak.**
- Chaining on the test maps: at 90% per jump, 10 in a row succeed only about a third of the time.
- Map 3 has the most drops and turns, and it scores lowest.
- Map 1 shaped the design. Traces of its misses led to stop-first, the back-edge overhang, the landing-lip rule and 1-tick timing. The independent review found no map-specific code, but the influence is disclosed.
- Nothing was run live.
- Suggested next step: practise shapes in proportion to how often their favourite plan still misses. This is a curriculum driven by uncertainty.

**Course concepts.**
- *Temporal abstraction / options*: a plan is a macro-action, which turns the per-jump problem into a contextual bandit inside a multi-jump MDP. γ = 0.9 now discounts *jumps*, not ticks.
- *Credit assignment*: the ±100 lands directly on the one choice that caused it.
- *Exploration*: optimistic "try every untried plan once" before ε = 0.1. The encyclopedia shows how exploration cost scales with how rare good actions are.
- *Generalization*: shape-row borrowing is a coarse level of a two-level state abstraction, a hand-made relative of tile coding **(inferred link)**.
- *Curriculum*: the proposed miss-weighted practice.
- *Partial observability fixed by design*: stopping first erases the arrival speed the table cannot reason about.

---

## Stage 8: How close to optimal? Search ceilings, deep RL and trees (`gym/5-deep-rl`)

Full write-up: [optimality.md](optimality.md). Numbers: `experiments/e04_deep_rl_and_ceiling/optimality.json`.

**What was tried.**
- An exhaustive search over the 150 plans in the deterministic simulator gives approximately the best any plan sequence can do. This is the *hierarchical optimum* (Dietterich 2000).
- Misses are sorted into three kinds:
  - **action** errors: no plan works;
  - **generalisation** errors: the learner fails to carry lessons over to similar jumps;
  - **state-detail** errors: its view of the jump leaves something out.
- Parallel training gave the table 20× more practice: it rose from ~600 to ~680 chain, then levelled off below DQN (~710), which got there with a sixth of the practice.
- Fourteen variants of the table were tried: learning rules, banning "go", lower-confidence-bound play, finer bins, a ladder of borrowing levels, and combinations.
- Four other learners were trained over the same 150 plans and practice courses: DQN, PPO, fitted Q-iteration with Extra-Trees, and a batch table.
- PPO was trained over the 7 raw buttons, plain, with potential-based shaping, and with Jump-Start guides.

**Why it seemed reasonable.** The user asked for confidence that the table is at an optimum before more hill-climbing. Search gives a hard reference line. Swapping only the learner while keeping the plans and logged data fixed shows which part is weak.

**What happened** (150 fresh practice courses, never trained on; maximum 1,199):

| | Solo | Chain |
|---|---|---|
| Search ceiling | 1,114 | ≥ 911 |
| Plan Q-table (Map 1 pick / after all 60k runs) | 1,050–1,097 | 550–621 / 606, 576 |
| Batch table on the same jumps | 1,001–1,026 | 445 / 425 |
| DQN / PPO over plans | 1,100–1,110 | 678 / 714, 748 |
| Trees seeing only the table's row | 1,102–1,110 | 704 / 686 |
| Trees on raw measurements | **1,114** | **732 / 734** |
| PPO over buttons (3 variants, 1 seed each) | greedy: 0 Map 1 landings | |

**Why the table "fails" here.**
- **From standing**, the trees, DQN and PPO are at 99–100% of the ceiling, the tables at 94–98.5%. The 85 unlandable jumps are action errors that need new moves.
- **On chains**, learning tweaks to the table gain at most ~50 on average, and finer bins make it worse. Given the *same* logged jumps:
  - trees that see only the table's rounded row get ~105 more than the table;
  - raw measurements add ~40 more;
  - a batch table (same rows and tried cells, plain averages) gets ~150 fewer, for reasons not isolated.

  The table's weakness is that every row-and-plan cell (~611,000 of them, only 80,198 ever tried) learns alone. That is generalisation, not exploration, and only partly the bins.
- **Raw buttons**: the greedy policy never landed a Map 1 jump. This is Stage 2's sparse-reward lesson again: a function approximator doesn't fix it, and abstraction (plans) does.

**What a new move can do** (branch `gym/6-aim`). Aiming at the near part of the landing block, not its centre, makes 21 of the 85 unlandable jumps landable.

**Course concepts.**
- **Function approximation and generalisation:** sharing across similar states and actions is the whole chain gap.
- **State aggregation:** finer bins mean less data per cell. That is the bias–variance trade-off; Abel et al. 2016 bound the loss from merging states.
- **Exploration vs exploitation:** optimism to explore (try every plan once), pessimism to exploit (LCB). LCB helped on one seed, not reliably.
- **Sparse rewards and shaping:** Ng 1999's shaping is policy-invariant, but it cannot teach timing.
- **Credit assignment:** options put the ±100 on one choice.

---

## Concept index (where each course idea shows up)

| Concept | Where |
|---|---|
| Exploration vs exploitation | #21 (random 0.05% on Map 3); #24 notes it is "not RL exploration"; #36 tries every plan once, then ε |
| Epsilon-greedy | #10, #21 (held random actions, ε 0.65→0.10), #29 (0.85→0.08), #34 (0.5→0.05), #36 (0.1) |
| Sparse rewards and credit assignment | #7 reward; #21/#29/#34 backward replay; #36 one choice per ±100 |
| Discount factor | γ 0.97 (#29), 0.95 (#34), 0.9 over jumps (#36); §8 reads a score as discounted landings (≈1,000 for a sure plan on a long course) |
| State representation | #10 bins → #21 quarter blocks → #28 jump frame → #33 three numbers + line-of-jump observation → #36 jump-level row |
| Aliasing / partial observability | #21 (back-up = run-up at half-block bins); #26 (arrival speed unseen); #27 (heading); §7 (same row on 2-gap and 4-gap) |
| Function approximation (tile coding) | #29, #30 backbone tile, #31 neighbour fill; made unnecessary by #34 (0% unseen) |
| Generalization / overfitting, train/val/test | #13–15 replay; #24 shifted starts 40/5/3; #25 split tests; #28 shape split; #33–#36 practice-only training, Map 1 val, Maps 2–3 test |
| Temporal abstraction | #20/#24 routines; #36 jump plans |
| Curriculum | #26 mixed starts; #30 chained practice; #33 generated catalog; §8 proposed miss-weighted practice |

---

## 1. Stale PRs: every open PR

| PR | Title (short) | Status | Contributes to final? | Reason | Recommendation |
|---|---|---|---|---|---|
| [#27](https://github.com/Priyansh4444/CS175-Parkourse/pull/27) | re-aim heading every grounded decision | open, base `main` | **Superseded** | jumpgym measures everything along the takeoff→landing line and plans look at the landing block, so it does not use `courses.direction`. #27 was neutral on `main`'s per-jump tables | **Close** (keep branch; cite the 65→110 result in the write-up) |
| [#28](https://github.com/Priyansh4444/CS175-Parkourse/pull/28) | jump frame + split by shape | open | **Superseded** | #33's 3-number shapes and practice-only training replace the jump frame and the 55/16/9 map-jump split | **Close** |
| [#29](https://github.com/Priyansh4444/CS175-Parkourse/pull/29) | one tile-coded Q-table | open | **Superseded** | #34's plain table reaches 0% unseen rows without tiles; #36 beats it on routes **(inferred, rough)** | **Close** (keep as a tile-coding baseline in the report) |
| [#30](https://github.com/Priyansh4444/CS175-Parkourse/pull/30) | chained practice + backbone tile | open | **Superseded** | Practice runs in #34/#36 already chain through generated courses; the backbone tile is tiling machinery that is no longer needed | **Close** |
| [#31](https://github.com/Priyansh4444/CS175-Parkourse/pull/31) | fallback to nearest neighbours | open | **Superseded** | #34 has no unseen rows; #36's shape-row borrowing is the simpler replacement | **Close** |
| [#33](https://github.com/Priyansh4444/CS175-Parkourse/pull/33) | jumpgym 1/3: 3-number jumps, Gymnasium env | open, base `main` | **Final approach** | Environment, catalog and observation used by #34–#36 | **Keep**: merge first |
| [#34](https://github.com/Priyansh4444/CS175-Parkourse/pull/34) | jumpgym 2/3: per-tick Q-table, train/val/test | open | **Final approach** (as the baseline) | Training/eval harness and the per-tick comparison row | **Keep**: merge second |
| [#35](https://github.com/Priyansh4444/CS175-Parkourse/pull/35) | jumpgym 3/3: per-tick results | open | **Final approach** (as the baseline) | Results, figures and the diagnosis that motivates plans | **Keep**: merge third |
| [#36](https://github.com/Priyansh4444/CS175-Parkourse/pull/36) | jumpgym 4/4: jump plans + encyclopedia | open | **Final approach** | Best results; README §7–8 | **Keep**: merge last. Note: #33–#35 titles say "x/3" but this one says "4/4" (cosmetic). Not run live |

Verified: `git log main..gym/4-jump-plans` contains only jumpgym commits, #27's branch is not an ancestor of it, and `parkour/jumpgym/*.py` has no reference to `general`, `tiles` or `courses.direction`. Closed PRs #20, #23, #24, #25 and #32 are already closed. #23 and #32 carry closing comments explaining why; #20, #24 and #25 do not.

---

## 2. Draft thesis paragraph (~320 words)

> Our first agents learned parkour the way a toddler mashes buttons. A tabular Q-learner pressed one of seven buttons every two game ticks, waiting for a single +100 or −100 at the end of a jump. It could memorise a single jump from a fixed start: 40/40 live landings on each map's first jump. But it collapsed to 3–40 landings out of 100 once the start shifted by a fraction of a block. Tile coding, nearest-neighbour fill-in and chained practice pushed one shared table to 347 live route landings, but only by training on the very maps it was scored on. The breakthrough came from copying how human parkour players think: stop, back up, sprint, and jump at the edge. Packaging those habits as 150 "jump plans" turned each jump into a single decision. That fixed credit assignment, because the reward lands on the choice that earned it. It removed state aliasing, because stopping first erases the messy arrival speed. And it made exploration tractable, because 9 good plans out of 150 is a findable target. Trained only on generated practice courses, with Map 1 for validation and Maps 2–3 held out (seen in an earlier pilot, and scored once by accident in #39), the plan learner lands 46–48 of 52 unseen test jumps and roughly doubles test-map streaks over the per-tick table. Temporal abstraction, not a bigger table, made the problem learnable. An exhaustive search over the plans then showed where the rest of the error lives. From standing, the trees, DQN and PPO land 99–100% of the jumps the plans can land, so only new moves help there. Aiming at the near edge of the landing block, a human habit, already unlocks 21 of the 85 unlandable jumps. On chains of jumps, tweaks to how the table learns stayed within about 50 landings. On the very same logged practice jumps, trees that see only the table's rounded rows gained about 105 landings, and raw measurements about 40 more. The table's limit is that each situation learns alone: generalisation, not exploration. Deep RL on raw buttons, even with reward shaping and guided starts, never landed a Map 1 jump. Function approximation does not cure sparse reward; abstraction does.

---

## 3. Slide outline (10 slides)

1. **The task: Parkourse.** A Minecraft bot, seven buttons, three maps (80 jumps). Reward +100 land / −100 fall / −1 step. Show a jump trace. *Why hard*: sparse reward, sub-block timing.
2. **Attempt 1: replay a demonstration (#13–15).** All 28/24/28 jumps headless, but it crashes off-trajectory (and needed Map 3's landing 21 lowered). Lesson: completion ≠ learning (overfitting in its purest form).
3. **Attempt 2: tabular Q-learning, one jump (#21–22).** Random play lands 0.05% on Map 3. Held random actions plus backward replay give 40/40 live. Aliasing: half-block bins merged back-up and run-up. Concepts: ε-greedy, credit assignment.
4. **The overfitting wall (#23–26).** Shifted starts: 40/5/3 of 100. Per-jump tables chain only 2, 3 and 1 jumps in a row. Grounded routines reach 100/100 but are lookup, not RL. Concepts: generalization, partial observability (arrival speed).
5. **Attempt 3: one shared tile-coded table (#27–32).** Bar chart of route landings 65 → 110 (re-aim) → 80 base → 239 (chained) → 419 (fallback) → 357/347 live (averaged). Concepts: function approximation, curriculum. Catch: trained on the test maps.
6. **Attempt 4: jumpgym, a clean split (#33–35).** Every jump is three numbers. Train only on generated courses; Map 1 validation; Maps 2–3 test. Solo 31–43/52 test jumps, 0% unseen rows, but validation plateaus and test routes mostly score 0.
7. **Diagnosis: the choice, not the row.** ~20 choices share one ±100. The same row appears on 2-gap and 4-gap run-ups. Chains break after moving landings. A 2-tick step cannot hit the last-moment takeoff.
8. **Attempt 5: jump plans (#36).** Stop → back up → sprint/walk → jump at the edge → air control: 150 plans, one choice per jump, shape-row borrowing. Results table: streaks 39→82% / 17→40% / 10→19%; solo test 46–48/52. Concepts: options and temporal abstraction.
9. **The jump encyclopedia, and what's next.** Heatmap of plans-that-land per (gap, rise). Hard jumps have few good plans and take longer to learn (9/150 → ~2,000 runs). The maps over-use gap 4 flat (17/80). Next: miss-weighted curriculum, live runs, strafing. Takeaway: human intuition → abstraction → learnable.

10. **How close to optimal? (Stage 8).** Search ceiling vs learners (figure `chain-vs-ceiling.svg`): solo 1,114/1,114 for trees, ~99% for DQN/PPO, 94–98.5% for tables. Chains: table 60–68%, PPO/trees ~80% of the ceiling. Same-data comparison (2-seed means): batch table 435 → table 591 → trees on rows 695 → trees on raw 733. Three error kinds: action / generalisation / state detail. Raw-button PPO stays at 0, even with shaping and Jump-Start. Aim-near unlocks 21 of 85 impossible jumps. Takeaway: plans fixed credit assignment; what's left is generalisation plus new moves.

(Optional 11th backup slide: honesty notes. Map 1 shaped the design, validation-selection bias, Maps 2–3 seen in an earlier pilot and scored once by accident for the aimed-PPO runs (#39), nothing in #33–#36 run live.)
