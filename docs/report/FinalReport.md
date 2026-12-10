<div class="titleblock" markdown="1">

# Parkourse: Teaching a Bot Minecraft Parkour with a Q‑table

<p class="meta"><b>Final Project Report for CS 175</b> &nbsp;·&nbsp; <b>Project Number:</b> <span class="fill">[FILL IN: project number]</span></p>

<p class="meta"><b>Student names, IDs and emails:</b>
<span class="fill">[FILL IN: Name 1, Student ID 1, UCI email 1]</span> &nbsp;
<span class="fill">[FILL IN: Name 2, Student ID 2, UCI email 2]</span> &nbsp;
<span class="fill">[FILL IN: Name 3, Student ID 3, UCI email 3, if any]</span></p>

</div>

## 1. Introduction and Problem Statement

A Minecraft parkour course is a line of floating blocks that the player must jump along without falling. The physics is exact, but a long jump only works if the player takes off within a fraction of a block of the edge at full sprint. **Parkourse** is a bot that learns to play such courses from reward alone. It reads nine numbers about its situation, such as its distance to the edge and its speed. It presses one of seven buttons: idle, walk, run, walk-and-jump, run-and-jump, back or sneak. It gets +100 per landing, −100 for a fall and −1 per two game ticks (a tick is 1/20 s). **The problem:** using only randomly generated practice courses, learn a policy that lands as many jumps *in a row* as possible on courses it has never seen. These are three hand-built Minecraft maps (80 jumps; Map 1 for validation, Maps 2–3 for test) and freshly generated courses.

**Main results** (from our offline simulator unless marked live). (1) Replacing a button every two ticks with **150 "jump plans"**, one decision per jump, roughly doubled test-map streaks (Map 2: 17% → 40% of the maximum; Map 3: 10% → 19%). It lands 46–48 of 52 test jumps from standing (49 is the most any plan can). (2) On 150 held-out generated courses, the plan Q-table lands 576–606 jumps in a row (summed over courses). With 20× more practice, trained on 14 processes, it reaches 678–681. DQN and fitted-Q trees over the same plans reach 710–734. An exhaustive search shows that at least 911 are possible, and a simulator-based two-jump lookahead reaches 907. A fresh seed, scored once, keeps the order. (3) **Live**, the table trained for 1.2M practice runs landed all 28 jumps of Map 1 in one run, and in the final run the two-jump lookahead landed **76 of 80 jumps on all three maps**, missing only four jumps that none of the 150 plans can land. The lesson: choosing the right *actions* mattered more than choosing the learner.

## 2. Related Work

Our core learner is tabular **Q-learning** (Watkins & Dayan, 1992), which learns a score Q(s, a) for every state–action pair from trial and error. Our function-approximation baseline is **DQN** (Mnih et al., 2015), a neural network trained from a replay buffer against a slowly updated target. **Fitted Q iteration** (Ernst, Geurts & Wehenkel, 2005) repeatedly fits extremely randomised trees to Bellman targets computed from a fixed batch of logged transitions. Our jump plans are hand-made **options** (Sutton, Precup & Singh, 1999): temporally extended actions that run their own small policy until they stop. Q-learning then runs over a semi-Markov decision process with one decision per jump. How long an action should last is a known question: Atari DQN repeats each action for 4 frames (Mnih et al., 2015), the best frame skip differs between games (Braylan et al., 2015), and **TempoRL** (Biedenkapp et al., 2021) learns when to act. We used **DAgger** (Ross, Gordon & Bagnell, 2011), which labels the states a student visits with an expert's choices, to copy a planner, and potential-based shaping (Ng, Harada & Russell, 1999) and Jump-Start RL (Uchendu et al., 2023) for the button baselines.

In Minecraft, **MineRL** (Guss et al., 2019) released over 60 million state–action pairs of human play, and **VPT** (Baker et al., 2022) pretrained a keyboard-and-mouse policy on internet video labelled by an inverse-dynamics model, then fine-tuned it with RL. Both work from pixels at a scale far from ours; we found no RL work on Minecraft parkour. Mineflayer bots use hand-written movement, and the Minecraft Parkour Wiki (mcpk.wiki) documents the jump physics we used to bound practice jumps. Our lookahead planners are a simple form of **limited lookahead / rollout** (Bertsekas, Tsitsiklis & Wu, 1997): use a model to test a base policy's choices a step or two ahead, act, then plan again. We propose no new algorithm. We compare standard methods systematically on our own simulator and action abstraction, against an exhaustive-search ceiling.

## 3. Data Sets

There is no external dataset: all data is the agent's own play (Table 1), one transition per practice jump.

**Simulator.** Mineflayer, our bot library on the live server, predicts the bot's motion with its own physics engine, *prismarine-physics*. Our offline simulator (`src/offline.ts`) runs that engine against course blocks read from a CSV file and speaks the same JSON-lines protocol as the live bot (`src/minecraft.ts`). It is deterministic. It matched live outcomes on 120 of 120 early episodes and predicted the exact live misses in Section 6.5.

**Maps.** Three hand-built worlds with 28, 24 and 28 jumps, all straight, with some 90° turns. Three Map 3 jumps (5-block gap, 1-block drop) are beyond every plan.

**Practice courses.** A jump is three integers: **gap** (blocks of air ahead), **side** (blocks of air sideways) and **rise** (landing minus takeoff height). Rotations and mirror images are the same jump. The catalog holds every shape the bot can clear at each rise (measured in the simulator, within the Parkour Wiki's longest-jump limits): gap up to 3 at rise +1, 4 at 0 and −1, 5 at −2 to −4, and 6 at −5 and −6. With side 0 or 1, that gives **68 shapes**. A course is a 1×1 start block plus up to 8 random catalog jumps, each straight or turning 90°, with landing blocks of 1×1 (60%), 2×1 or 1×2 (Appendix Fig. A2). Each learner trains on 2,000 courses from its own seed (17, 43 or 71).

**Held-out yardstick.** Map 1 is too noisy to rank ideas (one plan-table run scored 368 at one check and 120 two thousand runs later), so every learner is also scored on **150 generated courses from seed 999** (1,199 jumps). No learner trains on them, but we compared ideas on them, so they are a **validation** set. Final claims use **fresh seeds scored once** (Table 1).

<p class="tcap"><b>Table 1.</b> Data splits. Sources: <code>parkour/jumpgym/README.md</code>, <code>experiments/README.md</code>; jump counts recomputed with <code>parkour/jumpgym/jumps.py</code>.</p>

| Data | Size | Role |
|---|---|---|
| Generated practice courses (seeds 17, 43, 71) | 2,000 courses per seed, ≤ 8 jumps each | Training: the only place any learner is updated |
| Map 1 | 28 jumps | Validation: picks saved copies; shaped the plan design |
| Maps 2 and 3 | 24 + 28 jumps | Test: scored once per design stage |
| Held-out courses, seed 999 | 150 courses, 1,199 jumps | Validation yardstick for comparing learners |
| Fresh courses, seeds 4242 / 5151 | 150 courses, 1,200 jumps each | Final check, scored once |

**Jump-shape distribution** (Figure 1). The maps are mostly flat (40 of 80 jumps) and lean on the **4-block flat gap (17 of 80)**, one of the hardest landable shapes: only 9 of the 150 plans land it from standing. Practice samples all 68 shapes equally, so this shape is about 1 in 68 practice jumps (18 of 1,199 on seed 999). Sideways jumps are 537 of the 1,199 held-out jumps but never occur on the maps.

<figure><img src="figures/shapes.svg" style="width:56%"><figcaption><b>Figure 1.</b> Jump shapes (gap × rise) on the maps (left) and the 150 held-out courses (right; side 0 and 1 combined). Orange: gap 4 flat. Source: computed from <code>parkour/maps/map*-platforms.csv</code> and the seed-999 generator.</figcaption></figure>

## 4. Technical Approach

<figure><img src="figures/pipeline.svg" style="width:76%"><figcaption><b>Figure 2.</b> System block diagram. Learners train only in the offline simulator. Saved greedy policies are scored in the simulator and on a live server through the same protocol. Planners call the simulator at decision time.</figcaption></figure>

**4.1 The MDP.** The **state** is nine numbers measured along the line from the takeoff block to the landing block, so a jump looks the same in any direction: on ground, gap, rise, distance to the takeoff edge, distance to the landing centre, forward, vertical and sideways speed, and room behind the bot. The **actions** are the seven buttons (the bot turns to face the next block automatically). The **reward** is as in Section 1; a fall ends the run, and a jump times out after 100 ticks.

**4.2 First design: a button every two ticks.** Our first Q-tables pressed one button every two ticks. Random play landed Map 3's first jump only 0.05% of the time, so we **held random buttons for 1–4 steps** and **replayed finished jumps backwards** to carry the ±100 to the run-up. These tables memorised paths or trained on the maps they were scored on (Appendix A). A clean restart used one table trained only on practice courses (600,000 runs, about 55 minutes per seed). It had learned scores for every state it met on the maps, yet validation stalled after about 100,000 runs. The *choice* was the problem, not the row. About 20 presses share one ±100, the same row occurs before both 2-block and 4-block gaps, and a 2-tick step can miss the last moment to take off.

**4.3 Jump plans.** A plan is a fixed routine that a parkour player would recognise, made of four choices (drawn in Appendix Fig. A1). The **run-up** either keeps the landing speed, or stops, backs up to 0, 0.8 or 1.6 blocks from the edge (or as far as possible) and stops again (5 options). The **pace** is sprint or walk (2). The **takeoff** is at once, or when the bot's centre is 0.5, 0, −0.25 or −0.5 blocks from the edge, where negative means past it (5). In the **air** above the landing block, the bot keeps pressing forward, lets go, or brakes (3). That gives 5 × 2 × 5 × 3 = **150 plans**. A plan presses buttons **every tick** and reads only the nine numbers, never the map or jump. One `PlanEnv` step plays a whole plan: **one decision per jump**, and the ±100 lands on it. Stopping first turns any arrival into a standing start.

**4.4 The plan Q-table.** A **row** is the situation at the start of a jump, rounded to 8 integers: on ground, gap (half blocks), rise, landing-block length, takeoff-block length, distance to the edge (half blocks), speed (0.1 blocks/tick) and moving sideways. Each row holds 150 scores. Its first five numbers form a **shape row** that ignores how the bot arrived, and an untried plan borrows the shape row's score. After each jump, both the row and its shape row get the Q-learning update, with γ = 0.9 discounting *jumps*:

<p class="eq">Q(r, p) ← Q(r, p) + α [ R + γ · max<sub>p′</sub> Q(r′, p′) − Q(r, p) ]</p>

Here R is the plan's total reward and r′ the next jump's row. The default step size is α = 0.1. The **visit-count variant** uses α = max(1/n, 0.05), where n counts updates of that cell, so each score becomes a running average of real outcomes. Training first tries every untried plan in a row, then explores at random 10% of the time. Testing is greedy. A normal run is 60,000 practice runs (about 146,000 jumps, 7–8 minutes on one core).

**4.5 Parallel training.** Q-learning is *off-policy*, so 14 processes can each play 1,000 runs per round on their own copy, merged by averaging each cell weighted by new visits. 1.2M runs (about 3.5M jumps) take about 21 minutes.

**4.6 Other learners over the same plans.** **DQN** (Stable-Baselines3; 256×256 MLP on the raw nine numbers; γ = 0.9; 300k plan steps; learning rate 10⁻³, 100k buffer). **Fitted Q iteration** (12 iterations; 30 Extra-Trees, at least 5 samples per leaf) learns from *exactly* the ~146k jumps the table logged while training. It sees either the raw numbers or only the table's rounded row, and a **batch table** solves the table's rows on the same data. Keeping the data fixed and swapping only the learner isolates how much comes from sharing across similar situations. <span class="pending">[PPO: Flor's section — method and results go here and in 6.3]</span>

**4.7 Planning, a search ceiling and DAgger.** Because the simulator is deterministic, we can also *search*. The **search ceiling** is a depth-first search over all 150 plans at every arrival, merging states within 0.01 blocks and capped at 3 minutes per course. It approximates the best any agent restricted to these plans can do. **Lookahead-1** takes the first plan, in the table's order, that lands in the simulator. **Lookahead-2** also requires that some plan can then land the *next* jump. Both are planners, not learners. **DAgger** distils lookahead-2 into a table student (one plan per row) and an Extra-Trees student. The tree student drives on fresh training courses, the planner labels the states it visits, and both students are retrained on all labels (3 rounds, 10,652 labelled states).

## 5. Software

**(a) Code we wrote** (Python ≥ 3.11 and TypeScript, in the project repository; line counts from `wc -l`):

<p class="tcap"><b>Table 2.</b> Major components we wrote.</p>

| Component | Main files (lines) | Input → output |
|---|---|---|
| Bot and simulator bridge | `src/minecraft.ts`, `offline.ts`, `controls.ts` (~450, + 104 test) | JSON-lines reset/step requests → per-tick position, velocity and ground contact, from a live server or offline physics |
| Server tooling | `scripts/headless`, `headful`, `smoke.py` (340) | World folder → disposable headless server, viewer client, end-to-end smoke test in CI |
| Early learners | `parkour/*.py` (~1,860 incl. tests) | Map CSVs → per-jump tables, chained runs, demo replay |
| jumpgym | `parkour/jumpgym/`: `jumps.py`, `env.py`, `plans.py`, `plan_learn.py`, `hill.py`, `deep_train.py`, `fqi.py`, `ceiling.py`, … (~2,900 incl. tests) | Seed → practice courses; Gymnasium env and `PlanEnv`; saved table (JSON), SB3 models, trees; search ceilings |
| Experiments | `experiments/e01`–`e08` (~1,850) | Saved policies → scores, miss taxonomy, DAgger, hard courses; JSON and figures |

**(b) Code written by others** (versions from `package.json`, `pyproject.toml` and lock files):

<p class="tcap"><b>Table 3.</b> Third-party software.</p>

| Software | Used for |
|---|---|
| Minecraft Java Edition 26.1.2 server (Mojang) | The live game and our three course worlds |
| Mineflayer 4.39.0 (PrismarineJS) with prismarine-physics 1.11.1, prismarine-block, minecraft-data, vec3; Node.js ≥ 22.18, TypeScript 5.9 | Live bot client; its physics engine is our offline simulator |
| Gymnasium 1.4; Stable-Baselines3 2.9.2; PyTorch 2.15 (CPU) | Environment API; DQN |
| scikit-learn 1.9.1, NumPy 2.5, matplotlib | Extra-Trees (FQI, DAgger), arrays, figures |
| Prism Launcher; uv, ruff, pyright, Biome | Watching the bot; packaging, lint and type checks |
| Minescript (Fabric mod) | First prototype only (single-player world); not used in the final system |

## 6. Experiments and Evaluation

**6.1 Setup and metrics.** Learners train only on practice courses, then are frozen and scored greedily. On the **maps** we report **solo** (each jump once, from standing), **route** (jumps landed in a row from the map's start) and **streaks** (jumps in a row from every start block, summed; maximum 406 / 300 / 406). On **generated courses** we report **chain** (jumps in a row from each course start, summed over 150 courses; maximum 1,199) and solo. The simulator is deterministic, so we repeat *training seeds* (17, 43, 71 for tables; mostly 17 and 43 otherwise). Baselines: random play, a scripted "sprint, jump near the edge" rule, and the search ceiling. **Every number in Tables 4–6 and Figure 3 is from the simulator.** Live runs are reported separately (6.5).

**6.2 Result 1: one decision per jump beats a button every two ticks.** Map 1 values are optimistic, because each table is its best of many Map 1 checks.

<p class="tcap"><b>Table 4.</b> Maps, simulator: button table (600k runs) vs plan table (60k runs); scripted rule = "sprint, jump near the edge". Sources: <code>experiments/e01_button_table/{eval-seed*,streaks}.json</code>, <code>experiments/e02_jump_plans/plans-eval-seed*.json</code>.</p>

| Seeds 17 / 43 / 71 | Map 1 (validation) | Map 2 (test) | Map 3 (test) |
|---|---|---|---|
| Solo, of 28 / 24 / 28: buttons → plans | 25/24/27 → 28/28/28 | 15/16/20 → 23/23/23 | 16/17/23 → 23/23/25 |
| Route from start: buttons → plans | 18/20/18 → 28/28/28 | 0/6/0 → 13/13/6 | 0/0/0 → 1/11/6 |
| Streaks, of 406 / 300 / 406: scripted rule | 16 | 10 | 8 |
| Streaks: buttons (mean share of max) | 145/137/192 (39%) | 29/48/80 (17%) | 25/39/53 (10%) |
| Streaks: plans (mean share of max) | 302/368/330 (82%) | 107/129/123 (40%) | 62/89/76 (19%) |

Solo test landings rose from 31–43 to 46–48 of 52 (49 is the practical best), test streaks roughly doubled, and training takes 7 minutes instead of 55. Chaining is still weak: at about 90% per jump, ten in a row succeed only about a third of the time.

**6.3 Result 2: learners against the search ceiling** (Table 5; chart in Appendix Fig. A4). Not in the table: Map-1-picked plan tables chain 550 / 568 / 621, the batch table 445 / 425, DAgger students 668–679 (table) and 650–682 (trees). *From standing*, the trees land all 1,114 jumps that some plan can land, DQN about 99%, and the tables 94–98.5%. The other 85 jumps need new moves, not more training. *On chains*, the same-data comparison is the decisive one. Trees seeing only the table's rounded rows gain about 105 over the table, and raw measurements add about 40 more. So the table's weakness is that each of its ~611,000 cells learns alone (80,198 ever tried), not coarse rows. On fresh seed 4242 all scores rise (easier courses), but the order and gaps hold.

**6.4 Result 3: practice, misses and speed.** **Sample efficiency** (Figure 3): DQN passes 640 after about 50k jumps and the table after about a million (about 20× fewer for DQN). With about 3.5M jumps the plain table plateaus at 659 and the 1/visits table at 681/678. That ties the Map-1-picked DQN but stays 30–50 below DQN without picking (710/712). Finer rows and fourteen learning tweaks gained at most about 50 (Appendix C).

<p class="tcap"><b>Table 5.</b> Held-out generated courses, simulator. Seed 999 = validation; seed 4242 = fresh, scored once after all choices. "/" separates training seeds. Sources: <code>experiments/e04_deep_rl_and_ceiling/{optimality,fresh-4242}.json</code>, <code>experiments/e08_decisions/decisions.json</code>.</p>

| Agent (all over the 150 plans) | Solo, 999 (of 1,199) | Chain, 999 (of 1,199) | Chain, 4242 (of 1,200) |
|---|---|---|---|
| Search ceiling | 1,114 | ≥ 911 | – |
| Plan Q-table, after all 60k runs | 1,097 / 1,097 | 606 / 576 | 645 / 650 |
| Plan Q-table, 1.2M runs, α = 1/visits (plateau) | 1,104 / 1,108 | 681 / 678 | – |
| DQN (Map 1 pick) | 1,110 | 678 | 723 |
| Trees (FQI) seeing only the table's row | 1,110 / 1,102 | 704 / 686 | 741 / 748 |
| Trees (FQI) on raw measurements | **1,114 / 1,114** | **732 / 734** | **815 / 797** |
| Lookahead-1 / Lookahead-2 (planners) | – | 821 / 907 | – |

<figure><img src="figures/curve.svg" style="width:58%"><figcaption><b>Figure 3.</b> Held-out chain (seed 999) against practice jumps; no Map 1 picking. Source: <code>docs/slides/data/parallel-curves.json</code> (= <code>optimality.json</code> → <code>parallel</code>).</figcaption></figure>

**Where misses come from** (Table 6). We stopped each agent at its first miss on each course and tried all 150 plans from that exact state. **Choice**: some plan would have landed. **Set-up**: none could, but the search got further, so an earlier landing left the bot badly placed. **Unavoidable**: the search failed there too. **Unknown**: the search timed out.

<p class="tcap"><b>Table 6.</b> How the 150 held-out runs end (seed 999), and median time per decision on one CPU thread. Source: <code>experiments/e08_decisions/decisions.json</code>.</p>

| Agent | Chain | Finished | Choice | Set-up | Unavoidable | Unknown | Time / decision |
|---|---|---|---|---|---|---|---|
| Q-table (1.2M runs, α = 0.1) | 638 | 39 | 45 | 21 | 29 | 16 | 80 µs |
| DQN | 678 | 48 | 36 | 23 | 29 | 14 | 0.51 ms |
| Trees (raw) | 732 | 57 | 24 | 24 | 29 | 16 | 2.9 ms |
| Lookahead-1 (planner) | 821 | 81 | 0 | 24 | 29 | 16 | 5 ms (p95 0.6 s) |
| Lookahead-2 (planner) | 907 | 100 | 0 | 2 | 29 | 19 | 11 ms (p95 1.3 s) |

Of the trees' 466 lost jumps, 223 sit behind a jump no plan can land (on 29 courses), at most 65 are on courses where the search timed out, and 178 or more (up to 243) are learner mistakes: about half the gap is out of any learner's reach. Lookahead-1 removes every choice mistake, and lookahead-2 nearly every set-up mistake. All learners decide within one 50 ms tick, so **speed is not the bottleneck; accuracy is**. DAgger raised the table from 638 to 668–679, but no further: a lookup on the current row cannot see the next jump.

**6.5 Live Minecraft server.** We ran saved plan tables on a real headless Minecraft 26.1.2 server, filmed from a second client (Appendix Fig. A5). The table trained for 1.2M runs (α = 0.1) **landed all 28 Map 1 jumps in one run from the start, with no resets**. A 60k-run table missed jumps 4 and 19, as the simulator predicted. **Final run on all three maps.** Our strongest learner, the fitted-Q trees (seed 43, chosen by its validation score of 734 before any live run), played every map live, restarting on the next block after a miss so that each jump is tried once. It landed 26/28 on Map 1 (the simulator said 28/28), **21/24 on Map 2 and 23/28 on Map 3, missing exactly the jumps the simulator predicted** (Map 2: 9, 15, 20; Map 3: 7, 12, 15, 21, 28). Map 3's landing 21 was lowered one block, the documented change in `parkour/full_course.py` (the original 5-block gap is past normal reach). Source: `docs/slides/data/live-trees.json`; video `docs/slides/video/final-run-live.mp4`. **Final run with the two-jump lookahead.** The same protocol with lookahead-2 (plans ranked by the 1.2M-run table, each checked in the simulator from the live bot's state) landed **28/28 on Map 1, 23/24 on Map 2 and 25/28 on Map 3 (76/80)**, one take per map. The simulator predicted exactly these misses (Map 2: 15; Map 3: 12, 15, 21), and from standing none of the 150 plans lands any of them. Planning took a median of 15 ms (longest 31 s, on a jump no plan lands); the recording pauses while it plans. Source: `docs/slides/data/live-lookahead.json`; video `docs/slides/video/final-run-lookahead-live.mp4`; recorder `docs/slides/video/record_la.py`.

**6.6 Geometry transfer (e09): what is learned, and what carries over.** *When a group of jump shapes is never practised, which learners still land it?* (`parkour/jumpgym/results/transfer.py`). We hold out one group at a time: **gap3**, straight 3-block gaps (between practised gaps of 2 and 4); **drop3**, every 3-block drop (between practised drops of 2 and 4); and **up1**, every 1-block climb (the highest rise, so beyond anything practised). Practice never starts on, or reaches, a held-out shape. Each learner is compared with a control trained on everything with the same budget (one training seed each). Table 7 gives the share of *landable* held-out jumps that the learner's one greedy plan lands from standing, on the 150 validation courses (seed 999).

<p class="tcap"><b>Table 7.</b> Never-practised shapes, % of landable jumps landed from standing (simulator, seed 999). Control = trained with nothing held out. Random = expected rate of a uniformly random plan. Source: <code>docs/slides/data/transfer.json</code>.</p>

| Held-out group (jumps, landable) | Random | Q-table | Q-table + backoff | Trees, rows | Trees, raw | DQN (kept / last copy) | Controls |
|---|---|---|---|---|---|---|---|
| gap3 (145, 145) | 39 | 75 | 83 | 81 | 89 | 100 / 100 | 98–100 |
| drop3 (179, 179) | 44 | 48 | 43 | 100 | 93 | 100 / 100 | 98–100 |
| up1 (88, 72) | 29 | 35 | 19 | 69 | 64 | 97 / 72 | 99–100 |

**What is learned vs what transfers.** Every learner masters what it practised (98–100%). The **Q-table learns a lookup of situations it has visited**: on a new shape it does well only when that shape falls into a row some practised shape already filled (gap3: 75%), and is otherwise close to a random plan (drop3 48% vs 44%; up1 35% vs 29%). Borrowing from coarser rows ("backoff") does not fix this and can hurt (up1: 19%), because a coarse row averages very different jumps. **The trees and DQN learn a function of the measurements**, so new shapes *between* practised ones transfer almost fully (trees 89–100%, DQN 100%). Shapes *beyond* the practised range are hardest for everyone: trees 64–69% on 1-block climbs, DQN 97% for the copy kept by its selection check but 72% for its last copy, so that number is fragile. Chains drop most for the table (603 → 411 with drops held out) and least for DQN (698 → 680–707). On fresh seed 5151 (150 new courses, scored once) the pattern holds: table 71% / 47% / 36% on gaps / drops / climbs, trees 86–100% between practised shapes and 66–71% on climbs, DQN 100% / 100% / 95% (74% last copy); controls 98–100%.

**6.7 Learned lookahead (e10).** *Can learning replace the simulator lookahead that removes set-up misses?* (`parkour/jumpgym/results/lookahead_learned.py`, `lookahead_hindsight.py`). The simulator is never called at decision time. (i) FQI trees given the next jump's geometry as extra input did worse (696 vs 741 for the same trees without it, seed 999). (ii) A learned lookahead: a gradient-boosted classifier predicts whether a plan lands, Extra-Trees predict where the bot ends up, and each plan is scored by its landing chance plus a learned value of that predicted state ("hindsight split"). On seed 999 it lifted the same-data trees from 741 to 777. On the fresh seed 5151, scored once (Table 8), it reached 846 against 824 for the trees: **+22, inside our seed-to-seed noise**. Set-up misses fell from 25 to 20 but wrong-choice misses rose from 23 to 28. It decides in 6.3 ms (p95 13.6 ms), inside one tick, while the simulator planners reach 920 and 1,014.

<p class="tcap"><b>Table 8.</b> Fresh seed 5151 (150 courses, 1,200 jumps), simulator, scored once. Source: <code>docs/slides/data/lookahead-learned.json</code>.</p>

| Q-table | DQN | Trees | Learned lookahead | Lookahead-1 (sim) | Lookahead-2 (sim) | Search |
|---|---|---|---|---|---|---|
| 734 | 754 | 824 | 846 | 920 | 1,014 | ≥ 1,020 |

**6.8 Leakage and honesty.** *Map 1 shaped the design*: its miss traces led to the stop-first plans and 1-tick timing, and the saved tables and DQN are Map 1 picks. No code refers to a map, jump or position. *Maps 2–3 were not fully untouched*: a 9-setting pilot sweep for the button table scored them (no setting was adopted), and two exploratory 300-plan runs scored them once by accident (Map 2 streaks 123 / 109, Map 3 97 / 91). Nothing was tuned on these. *Seed 999 is validation*; 4242 was scored once, after all choices. The ceiling is a lower bound (≤ 65 more); deep learners have 2 seeds.

## 7. Discussion and Conclusion

**Insights.** The biggest gain came from changing *what the agent decides*, not *how*. One decision per jump fixed credit assignment, because the ±100 lands on the choice that caused it. It reduced aliasing, because stopping first erases the arrival speed. And it made exploration tractable: 9 good plans in 150 can be found, while about 20 correctly timed presses in a row cannot. Over plans, DQN and the trees land about 99–100% of landable standing jumps; the hard part is chaining them. Then the function-approximation lesson appeared: a table learns each cell alone, so DQN needs about 20× fewer samples and trees on the *same* data gain about 105 landings by sharing.

**Surprises.** *Finer state bins made the table worse*, even with 10× more data, because more cells means fewer tries per cell (the bias–variance trade-off of state aggregation). *A batch-solved table* scored about 150 below the online one. *Hard shapes hurt every learner*: on 40 courses built from the table's lowest-scored shapes, streaks fell 30–47% against random courses, and the table and DQN were about even (126 vs 113 of 320).

**Limitations.** Most numbers are simulated. The simulator matched the live server wherever checked, including every test-map miss of the final live run, but each live result is a single run. The hand-designed plans cannot strafe or turn in mid-air (85 held-out jumps are out of reach), the maps are all straight, seeds are few, and Map 1 influenced the design.

**Future directions.** (1) A *learned lookahead* (e10) for planner-level play live; (2) *more moves*: near-edge aiming already unlocks 21 of 85 impossible jumps, then strafing and option discovery; (3) *practice weighted by miss rate*, as in prioritised level replay.

## References

- Baker, B., Akkaya, I., Zhokhov, P., Huizinga, J., Tang, J., Ecoffet, A., Houghton, B., Sampedro, R. & Clune, J. (2022). Video PreTraining (VPT): Learning to act by watching unlabeled online videos. *NeurIPS 35*.
- Bertsekas, D. P., Tsitsiklis, J. N. & Wu, C. (1997). Rollout algorithms for combinatorial optimization. *Journal of Heuristics 3*(3), 245–262.
- Biedenkapp, A., Rajan, R., Hutter, F. & Lindauer, M. (2021). TempoRL: Learning when to act. *ICML*, PMLR 139.
- Braylan, A., Hollenbeck, M., Meyerson, E. & Miikkulainen, R. (2015). Frame skip is a powerful parameter for learning to play Atari. *AAAI-15 Workshop on Learning for General Competency in Video Games*.
- Ernst, D., Geurts, P. & Wehenkel, L. (2005). Tree-based batch mode reinforcement learning. *JMLR 6*, 503–556.
- Guss, W. H., Houghton, B., Topin, N., Wang, P., Codel, C., Veloso, M. & Salakhutdinov, R. (2019). MineRL: A large-scale dataset of Minecraft demonstrations. *IJCAI*.
- Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature 518*, 529–533.
- Ng, A. Y., Harada, D. & Russell, S. (1999). Policy invariance under reward transformations: Theory and application to reward shaping. *ICML*.
- Ross, S., Gordon, G. & Bagnell, D. (2011). A reduction of imitation learning and structured prediction to no-regret online learning. *AISTATS*, PMLR 15, 627–635.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A. & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
- Sutton, R. S., Precup, D. & Singh, S. (1999). Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning. *Artificial Intelligence 112*(1–2), 181–211.
- Uchendu, I., Xiao, T., Lu, Y., et al. (2023). Jump-start reinforcement learning. *ICML*, PMLR 202.
- Watkins, C. J. C. H. & Dayan, P. (1992). Q-learning. *Machine Learning 8*(3–4), 279–292.

<div class="appendix" markdown="1">

## Appendix

### A. How the project got here

<p class="tcap"><b>Table A1.</b> Earlier designs, in order. "Live" = real Minecraft server; all else simulator. Source: <code>docs/research/progression.md</code> (PRs #1–#36).</p>

| Stage | What | Key result | Why replaced |
|---|---|---|---|
| Demonstration replay (#13–15) | Replay a recorded run, keyed by (platform, step) | All 28 / 24 / 28 jumps headless (Map 3 needed landing 21 lowered) | Not learning; fails off the recorded path |
| Per-tick Q-table, first jump (#21–22) | Held random buttons, backward replay | Live 40/40 on each map's first jump (shared table: 3,947 episodes) | 40 / 5 / 3 of 100 from starts shifted ≤ 0.2 blocks |
| Grounded routines (#23–25) | One of 600 routines per jump (a contextual bandit) | 100/100 shifted starts; live 51/51 | A lookup of simulator outcomes, not RL; first jumps only |
| Per-jump tables, chained (#26) | One table per map jump, hand-off on landing | Standalone 76 of 80 jumps; longest chains 2, 3, 1 | Never saw moving arrivals; no sharing |
| One tile-coded table (#27–32) | Tiles, chained practice, neighbour fill-in, averaging | 239 → 419 route landings (sim); 347 live | Trained on the maps it was scored on |
| jumpgym per-tick table (#33–35) | Practice-only training, clean split | Table 4 "button table" rows | Validation plateau (Section 4.2) |
| Jump plans (#36) and later | 150 plans; deep RL, trees, search, DAgger | Tables 4–6 | Final approach |

### B. Plans, practice courses and the jump encyclopedia

<figure><img src="figures/plans.svg" style="width:68%"><figcaption><b>Figure A1.</b> One plan plays one whole jump. Source: <code>experiments/e02_jump_plans/plans.svg</code>.</figcaption></figure>

<figure><img src="figures/practice.svg" style="width:80%"><figcaption><b>Figure A2.</b> Three generated practice courses (top view; blue = start). Source: <code>parkour/jumpgym/figures/practice.svg</code>.</figcaption></figure>

<figure><img src="figures/encyclopedia.svg" style="width:70%"><figcaption><b>Figure A3.</b> For every straight jump from standing on a 1×1 block: how many of the 150 plans land it (big number); the plan table's best score and how many of 3 seeds' favourite plans land (small); map jumps with that shape (orange tag). Source: <code>experiments/e03_encyclopedia/encyclopedia.svg</code>.</figcaption></figure>

<p class="tcap"><b>Table B1.</b> How long a jump type takes to learn (one table, seed 17). Source: <code>parkour/jumpgym/README.md</code> §8; <code>experiments/e03_encyclopedia/learn-speed.json</code>.</p>

| Jump | Plans that land | Favourite first lands after | Tries of that shape by then |
|---|---|---|---|
| gap 1 down 1 | 105 | 250 runs | 2 |
| gap 4 down 1 | 30 | 500 runs | 13 |
| gap 4 flat | 9 | 2,000 runs | 62 |
| gap 6 down 5 | 9 | 2,000 runs | 53 |
| gap 3 up 1 | 15 | 4,000 runs | 100 |

### C. Tweaks to the plan table

<p class="tcap"><b>Table C1.</b> 60k runs, held-out chain (seed 999), seed 17 / 43 (/ 71). Source: <code>experiments/e04_deep_rl_and_ceiling/optimality.json</code> → <code>hill</code>; parallel rows → <code>parallel</code>.</p>

| Tweak | Chain | Tweak | Chain |
|---|---|---|---|
| Baseline (α = 0.1) | 606 / 576 | Lower-confidence-bound play | 665 / 609 / 612 |
| Visit-count α = max(1/n, 0.05) | 621 / 636 | No "keep running in the air" plans | 605 |
| ε decay | 587 / 631 | Bootstrap from own row only | 617 |
| Prioritised practice of missed shapes | 592 / 605 | Finer gap bins (¼ / 1⁄10 block) | 573 / 558, 553 / 539 |
| All three above | 650 / 628 | ¼-block gap + landing distance | 494 / 504 |
| Backoff ladder of 4 coarser rows | 597 / 608 | Backoff + visit-count α | 665 / 620 |
| Parallel, 600k runs: ¼-block gap / + landing distance / + backoff (plateau) | 671 / 630 / 663 | Parallel 1.2M runs, α = 0.1, two course setups (plateau) | 659 / 659 |

### D. Further checks

<p class="tcap"><b>Table D1.</b> Courses built from the table's own scores (40 courses per pool; chain). Source: <code>experiments/e06_hard_maps/hard-maps.json</code>.</p>

| Courses | Q-table (1.2M runs) | DQN | Trees |
|---|---|---|---|---|
| Easy: the 15 highest-scored shapes (318 jumps) | 233 | 288 | 290 |
| Random practice shapes (320 jumps) | 179 | 214 | 219 |
| Hard: the 15 lowest-scored landable shapes (320 jumps) | 126 | 113 | 137 |

- **Is a perfect table enough?** Of 1,706 states sampled along the table's and the planner's runs, 1,590 are landable. A perfectly filled table with the current rows would land 1,572 (98.9%). Finer rows win back 8–15 but need 17–36% more rows. Source: `decisions.json` → `aliasing`.
- **Two-tick buttons inside a plan** lose 27 of 1,114 landable standing jumps (17 gap-4-flat, 10 gap-6-down-5) and gain 1. Keep: one decision per jump, buttons every tick. Source: `decisions.json` → `two_tick_execution`.
- **Aiming near** (300 plans): 21 of the 85 unlandable held-out jumps become landable (gap 3 sideways up 1: 12 of 16; gap 6 sideways down 5: 9 of 12). Source: `experiments/e07_aim_near/`.
- **Readable difficulty:** over 190 landable jump types, the table's best score ranks difficulty (the number of plans that land) with Spearman 0.69, against 0.61 for DQN's max Q-value. Source: `docs/research/presentation.md`; `experiments/e06_hard_maps/`.

### E. Learners against the ceiling, and the live run

<figure><img src="figures/chain.svg" style="width:82%"><figcaption><b>Figure A4.</b> Held-out chain by agent. Blue: learned; gray: planners using the simulator. Sources: as Table 5.</figcaption></figure>

<figure><img src="figures/live-final.png" style="width:60%"><figcaption><b>Figure A5.</b> The plan Q-table (1.2M practice runs, no neural network) on a live Minecraft server, Map 1, jump 10 of 28; it landed all 28. Source: <code>docs/slides/img/live-final.png</code>.</figcaption></figure>

</div>
