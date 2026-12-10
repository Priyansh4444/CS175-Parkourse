# Final presentation: script and likely questions

Deck: the Slides artifact "Parkourse: Teaching a Bot Parkour" (22 slides: 17 main, 5 backup). The speaker notes in the deck are the full script below.
Numbers are from the offline simulator unless marked live. Sources: [progression.md](progression.md), [optimality.md](optimality.md), `experiments/e04_deep_rl_and_ceiling/optimality.json` and `experiments/e06_hard_maps/hard_maps.py`, and the live recordings in `parkour-runs/live-plans-20261208/`.

## How long it runs

The full script is about 2,050 words, roughly 13–14 minutes at a normal pace. We don't know the exact slot yet (18 teams presented on 12/11), so here are two cuts.

**5-minute cut (about 750 words).** Slides 1, 3, 6, 7, 8, 10, 12, 14, 16. Say only the short lines below.

1. *Cover.* "We taught a Minecraft bot parkour with a plain Q-table, no neural network. Here's what failed, what fixed it, and how it compares with DQN."
3. *Attempt 1.* "Our first Q-table picked one of seven buttons every two ticks. Random play lands 0.05% of the time, so we held random buttons longer and replayed successes backward, and it landed 40 of 40 live. Then we moved the start 0.2 blocks and it landed 40, 5 and 3 out of 100. It memorised a path. Patching it with per-jump tables and tile coding didn't change that."
6. *Diagnosis.* "After we moved to a clean split, training only on generated courses, the table had a value for every situation. The problem was the choices: twenty button presses share one reward, the same row shows up before different jumps, and a two-tick step misses the takeoff."
7. *Plans.* "So the table now picks one of 150 jump plans, the way a player thinks: how to run up, sprint or walk, where to take off, what to do in the air. One decision per jump puts the reward on the choice that caused it. These are options, a temporal abstraction."
8. *Result.* "On maps it never trained on, streaks went from 17 to 40% and from 10 to 19%. It lands 46 to 48 of 52 test jumps from a standstill; 49 is the most any plan can."
10. *Table vs DQN.* "DQN needs 20 to 40 times less practice. With 20 times more practice, trained in parallel, the table catches up and then levels off 30 to 50 below DQN. A table shares nothing between rows, which is lecture 9."
12. *Encyclopedia.* "But you can read the table. The cells it scores low are exactly the jumps where only 9 to 15 of 150 plans work, and every number comes with its count of real tries. We used that to build hard courses, and every learner's run length drops by about half on them."
14. *Live.* "Here it is on a real Minecraft server: all 28 jumps of Map 1 in one run. The weaker 60k table misses jumps 4 and 19, exactly where the simulator said it would. Map 1 is our validation map, so this is a demo."
16. *Lessons.* "The biggest gain came from changing what the agent decides, not from a bigger learner. The state has to carry what matters, sparse reward is a credit-assignment problem, and you only report what you held out. Thanks!"

**8-minute cut.** Add slides 2, 9, 11 and 15 to the 5-minute cut.

## Full script (speaker notes, slide by slide)

### 1. Teaching a bot parkour with a Q-table

Hi, we're team Parkourse. Our agent plays Minecraft parkour: it has to jump from block to block across a whole course without falling.

The background is our bot on a real Minecraft server, and the thing controlling it is a plain Q-table. No neural network.

In the next few minutes we'll show the first ideas we tried and why they failed, the one change that fixed most of it, how the table compares with DQN and PPO, why a table is easy to read, and what we learned.

### 2. The task: land 80 jumps across three Minecraft courses

Here's the problem as an MDP, like in lectures 1 and 2.

The state is where the next block is relative to us, how fast we're going, and whether we're on the ground. The actions are seven buttons, pressed every two game ticks. The reward is plus 100 for landing, minus 100 for falling, and minus 1 per step.

That reward is sparse. You can press twenty buttons on a run-up and only find out at the very end whether they were any good.

The three courses have 80 jumps, and the hard ones need a takeoff within about a quarter of a block of the edge.

### 3. Attempt 1: a Q-table that picks a button every 2 ticks

Our first agent was the textbook Q-learner from lecture 7: a table over binned position and speed, choosing one of the seven buttons every two ticks.

The first problem was exploration. Random button-mashing lands Map 3's first jump 0.05 percent of the time, so epsilon-greedy almost never sees a reward.

Two fixes got it working. We held each random button for 1 to 4 steps so the bot actually builds speed, and we replayed every success backward so the +100 reaches the run-up. That's the same idea as eligibility traces. After that it landed 40 out of 40 on the live server.

But when we moved the start by just 0.2 blocks, it landed 40, 5 and 3 out of 100. It had memorised one path.

### 4. Attempts 2–3: patching the table made it bigger, not smarter

Next we tried to scale it up, and the patches kept piling on.

My teammate trained one table per jump and handed control from one to the next. Alone they learned 76 of the 80 jumps. Chained, the longest run without falling was 2, 3 and 1 jumps. Each table had only practised from a standstill, so landing with speed was a state it had never seen. The state left out something that mattered, so it wasn't Markov: lecture 2.

Then we built one shared table with tile coding from lecture 9, chained practice, nearest-neighbour fill-in and averaging. That got 347 route landings live. But it trained on the very maps we scored it on, so we couldn't honestly call it learning a skill.

### 5. We reset: practise on made-up courses, test on the real maps

So we started over with a clean experiment.

Every jump is now just three numbers: the gap, the sideways offset and the rise. We generate random practice courses from those, inside what Minecraft physics allows, and the agent only ever trains on those. Map 1 is validation, where we pick settings. Maps 2 and 3 are the test, scored once at the end.

The same button-level table now landed 31 to 43 of the 52 test jumps from a standstill, on maps it had never seen. So it does transfer.

But 5 of 6 test runs still fell on the very first jump, and validation stopped improving after about 100 thousand practice runs, whatever settings we tried.

### 6. The rows were fine. The choices were the problem.

When we looked at why it stalled, the table had a value for every situation: zero unseen rows. The rows weren't the problem. The choices were.

First, credit assignment from lecture 8. A run-up is about twenty button presses sharing one plus or minus 100, so the table can't tell which press caused the fall.

Second, aliasing. The same row, say "three quarters of a block from the edge, moving slowly", appears before a two-block gap and a four-block gap, which need different buttons.

Third, timing. With one decision every two ticks, the bot can step past the last moment it should have jumped.

### 7. Jump plans: decide once per jump, the way a player does

The fix was to stop choosing buttons and start choosing plans, the way a parkour player thinks.

A plan is four choices: how to run up (keep your speed, or stop and back up a set distance), whether to sprint or walk, where to take off relative to the edge, and what to do in the air. That's 5 times 2 times 5 times 3, so 150 plans.

Now the table makes one decision per jump, and the plus or minus 100 lands directly on that decision. In the course's terms, a plan is an option, a temporally extended action, and gamma now discounts jumps instead of ticks.

The plans never know which map or jump they're on. They're a vocabulary. Which plan to use for which jump is still learned from reward.

### 8. One choice per jump doubled our streaks on unseen maps

Here's what that one change did, on the simulator, with three training seeds and no training on any real map.

The bars are streaks: from every block on the map, how many jumps in a row the bot lands, as a share of the maximum. Map 1 went from 39 to 82 percent. On the two test maps, which the agent never saw, it went from 17 to 40 and from 10 to 19 percent.

From a standstill it lands 46 to 48 of the 52 test jumps. The most any plan can do is 49, because three jumps on Map 3 can't be landed by any plan.

And it trains in about 7 minutes instead of 55.

### 9. We searched all 150 plans to find the best possible score

How good is "good"? Because the simulator is deterministic, we can search all 150 plans for every jump and get roughly the best score any plan sequence can reach. That's the black bar: at least 911.

Then the learners, all choosing from the same 150 plans. Decision trees, PPO and DQN land around 710 to 730. Our Q-table gets 591 with our normal 60 thousand practice runs, and 680 when we gave it twenty times more practice.

From a standing start, everyone gets 94 to 100 percent of the search. The real gap is in long chains, where small errors add up.

### 10. DQN learns 20–40× faster. The table catches up, then stops.

So is the table just short of practice? We tested that. Q-learning is off-policy, so we trained 14 copies of the table in parallel and merged them every round, weighting each number by how many tries it came from. That gave the table twenty times more practice: 3.5 million jumps in about 21 minutes.

Blue is DQN. It gets above 640 after only 50 thousand jumps. Orange is the table: it needs about a million jumps to get there, so DQN is 20 to 40 times more sample-efficient.

With enough practice the table catches up with a Map-1-picked DQN head to head, but it levels off 30 to 50 below DQN, and finer bins don't help. That's lecture 9 in one picture: a table doesn't share anything between rows, so every row has to be learned on its own.

### 11. A bigger network doesn't fix a bad action space

We also asked: would a neural network have saved our very first design? We trained PPO from lecture 13 on the seven raw buttons. Plain, with potential-based reward shaping, and with Jump-Start guide policies. The greedy policy landed zero Map 1 jumps in all three.

Give the exact same PPO the 150 plans and it lands 99 percent of what the search can from a standstill.

So the sparse-reward problem from our first attempt isn't fixed by a bigger function approximator. It's fixed by choosing the right actions. Abstraction mattered more than the learner.

### 12. The table is an encyclopedia you can read

Here's why we still like the table: you can read it.

Each cell is the table's best score for one jump shape: across is the gap, down is the drop. Almost everything sits around 670. Three cells stand out: gap 4 flat, gap 6 down 5, and gap 3 up 1.

We checked those against physics by trying all 150 plans in the simulator. Only 9 plans land gap 4 flat, 9 land gap 6 down 5, and 15 land gap 3 up 1, against 24 to 105 for the easy jumps. And gap 4 flat is 17 of the 80 jumps on the real maps, which explains why the maps are hard.

Every number is an average of real tries with a count behind it. This one, 693, comes from 14,381 tries. If a jump fails, we can point at the exact cell and the exact plan.

### 13. Hard courses, built from the table's lowest numbers

Because we can read the table, we can turn it into a level designer. We took the 15 jump shapes with the lowest scores that are still landable, chained 8 of them with random turns, and built 40 hard courses. We did the same with the 15 highest shapes, and with random practice shapes.

The low numbers are real. From easy to hard courses, every learner's run length drops by 46 to 61 percent. Interestingly, on the hard courses the table even edges out DQN, 126 to 113. DQN's lead comes from the easier chains.

We assumed this would be hard with DQN, and that's only half true. DQN's own Q-values pick out 12 of the 15 hardest shapes too, just as the table does. What the table adds is the reason: which plan it would use, how many tries the number is built on, and how often it landed. A network just gives you a number.

### 14. The same table, on a real Minecraft server

Everything so far was in our simulator. So here is the table on a real Minecraft server, filmed from a second client.

On the left is the table trained with 1.2 million practice runs. It lands all 28 jumps of Map 1 in one go, with no resets. There's no neural network here: every jump is one lookup in the table.

On the right is the table after only 60 thousand runs. It misses jump 4 and jump 19. Those are exactly the two jumps the simulator said it would miss, which is why we trust the simulator numbers on the earlier slides.

One honest note: Map 1 is our validation map, so treat this as a demo, not a test score.

### 15. Where the remaining misses come from

So what's left? We split the misses into three kinds by swapping one part at a time and keeping the logged jumps fixed.

First, action errors. 85 held-out jumps can't be landed by any of the 150 plans, so no learner can fix them. A new move fixes some: aiming at the near edge of the landing block instead of its centre makes 21 of them landable.

Second, generalisation, the biggest one. Decision trees trained on the same rows and the same jumps as the table score about 105 more. The table learns each of about 611 thousand cells on its own, while the trees share across similar rows.

Third, state detail. Giving the trees the raw measurements adds about 40 more. But finer bins made the table worse, because each cell gets less data. That's the bias-variance trade-off.

### 16. What we learned

To wrap up, here's what we learned, matched to the lectures.

Pick the actions before you pick the learner. The plan abstraction did more than any algorithm change.

A sparse reward is really a credit-assignment problem. One decision per jump fixed most of it.

The state has to carry what matters. Leaving out arrival speed broke our chains.

A table learns every row alone, so a neural network needs 20 to 40 times less practice.

Exploring is expensive when good moves are rare: random play lands 0.05 percent of Map 3 tries, and jumps where only 9 of 150 plans work took over 2,000 practice runs to learn.

And only report what you held out. Our very first agent looked perfect until we moved the start by 0.2 blocks.

### 17. What we'd do with more time

If we had more time, three things.

First, close the last gap. The exhaustive search scores about 180 more than our best learner. We'd train a learner to imitate the search, which is what DAgger does.

Second, new moves. Aiming at the near edge of the block already makes 21 of the 85 impossible jumps landable, and real players also strafe and turn in mid-air.

Third, smarter practice. Gap 4 flat is 17 of the 80 jumps on the maps, but only 1 in 68 of our practice jumps. We'd practise more of whatever the table still misses.

Thanks! We're happy to take questions.

### 18. Backup slides

Backup slides. Jump here only if someone asks one of these questions.

### 19. Questions about the method

Backup. Is 150 plans hard-coding? No: the plans are a vocabulary of moves a player would name, and they never see which map or jump they're on. The table learns which plan to use where. Without plans, even PPO lands nothing.

Is the parallel version still Q-learning? Yes. Q-learning is off-policy, so updates from any worker's experience are valid. We merge by averaging each cell, weighted by new tries.

Why gamma 0.9? Each step is a whole jump now, so 0.9 to the 10th is about 0.35. The scale: a plan that always lands on a long course is worth about 1,000.

### 20. Questions about the results

Backup. Is the live run a fair test? No, and we say so on the slide. Map 1 is validation. The real test numbers are Maps 2 and 3, scored once, and the held-out generated courses.

Can you trust the simulator? It runs the same physics code the bot uses on the live server. It matched 120 out of 120 live episodes early on, and today it predicted exactly which two jumps the 60 thousand run table would miss live.

Why is Map 3 hardest? Most drops and turns, plus three gap-5 jumps with a 1-block drop that none of our plans can land. That caps standing test jumps at 49 of 52.

### 21. Questions about the table vs DQN

Backup. Can a table beat DQN? Not per sample. DQN gets there with 20 to 40 times less practice. With 20 times more practice the table ties the DQN we picked on Map 1, head to head, and on the hard courses it scores 126 to DQN's 113. Its real advantages are that you can read it, it's stable, and it trains in minutes on a laptop.

Isn't DQN interpretable too? Partly. Its Q-values rank jump difficulty nearly as well as the table does. But every table number is an average of real tries with a count, so you know how much to trust it. A network's number has no count behind it.

Why do finer bins hurt? More cells, fewer tries per cell. Even with ten times more data, they didn't win.

### 22. What to keep in mind about these numbers

If anyone asks about caveats, these are the ones we know about. Everything is simulator unless marked live. Map 1 is validation and influenced the design, although no code knows which map or jump it's on. Saved Map 1 copies were picked as the best of many checks, so those numbers are optimistic. Maps 2 and 3 were seen in an early pilot, and two PPO runs on the aim branch scored them once by accident; nothing was tuned on that. Seeds are thin for the deep learners. And the DQN curves stop at 600 thousand jumps.

## Likely questions, with answers

The deck's backup slides (19–22) cover the first nine. The rest are here for the Q&A.
We have not yet watched the recording of the earlier presentation day, so questions taken from it still need to be added.

**Method**

- **Isn't a list of 150 plans just hard-coding?** The plans are a vocabulary (stop, back up, sprint or walk, jump at an edge offset, air control). They never see which map or jump they're on, and no controller special-cases a jump ID, map ID or absolute position. Which plan suits which jump is learned from reward. Without plans, PPO over raw buttons landed 0 of 28 Map 1 jumps.
- **Is parallel training still Q-learning?** Yes. Q-learning is off-policy, so any worker's experience gives valid updates. Fourteen workers each keep a local table. After every round, the cells they touched are averaged, weighted by new visits, and the visit counts add up.
- **Why γ = 0.9?** One step is a whole jump, so γ discounts jumps. A jump 10 ahead still counts 0.9¹⁰ ≈ 35%. A plan that always lands on a long course is worth about 100 / (1 − 0.9) = 1,000.
- **What's in a row of the plan table?** Whether the bot is on the ground; the gap (in half blocks); the rise; the landing block's depth; the takeoff block's length; the distance to the edge; speed; and side. An untried plan borrows the score of the jump's shape row, the first five features.
- **Why Q-learning and not SARSA?** We score the greedy policy, and ε is only 0.1, so learning the greedy values off-policy fits. A fall costs a reset, not a real cliff, so SARSA's cautious online path isn't worth its cost here. We didn't run SARSA.
- **What about maximisation bias (lecture 7)?** Each cell is an average of many real tries (thousands for common shapes), so noise is small where it matters. We tried a lower-confidence-bound pick to counter optimism. It helped on one seed, not reliably.

**Results**

- **Is the live Map 1 run a fair test?** No, it's a demo. Map 1 is validation: we chose saved tables on it, and its misses shaped the plans. Test numbers are Maps 2–3, scored once, plus generated courses we never trained on (validation seed 999, a fresh seed for final claims).
- **Can you trust the simulator?** It uses prismarine-physics, the physics the bot itself runs live. It matched 120 of 120 live episodes (#21), and it predicted exactly which two jumps (4 and 19) the 60k table missed live.
- **Why does Map 3 score lowest?** It has the most drops and turns, plus three gap-5, down-1 jumps that no plan lands. That caps standing test jumps at 49 of 52.
- **How does it compare with a simple script?** "Sprint and jump near the edge" gets streaks of 16 / 10 / 8. The plan table gets 302–368 / 107–129 / 62–89.
- **Why train in a simulator and not on the server?** Speed and resets. 60k practice runs take about 8 minutes on one core (1 minute on 14) and 1.2M runs take 21 minutes. Live play runs at 20 ticks a second.

**Table vs deep RL**

- **Can a Q-table ever beat DQN?** Not per sample: DQN reaches 640+ chain after 25–50k jumps, while the table needs about a million. With 20× the practice the table ties a Map-1-picked DQN head to head. It edges DQN on hard courses built from its own low scores (126 vs 113 of 320). Without picking, it levels off 30–50 below DQN. Its real wins are that you can read it, it's stable, and it's simple.
- **Isn't DQN interpretable too?** Partly. DQN's max Q-value ranks jump difficulty almost as well as the table's best score (Spearman 0.61 vs 0.69 against the number of plans that land, on 190 landable jump types). Both pick 12 of the 15 hardest shapes. But each table cell is an average of real tries with a visit count, and you can read which plan it uses and why. A network value has no count, and it isn't tied to any particular tries.
- **Why do finer bins make the table worse?** More cells means fewer tries per cell: bias versus variance (state aggregation). Even with 10× more practice, finer rows never beat the plain table.
- **What limits the table, then?** Generalisation. Decision trees trained on the table's own rows and logged jumps score about 105 more chain. Raw measurements add about 40 more. About 85 held-out jumps can't be landed by any plan (action errors). Aiming at the near edge makes 21 of them landable.
- **Why did PPO over buttons fail, even with shaping?** Shaping (Ng et al. 1999) keeps the optimal policy the same, but it can't teach sub-block timing when random play almost never lands. Jump-Start guides didn't fix it either. This is the sparse-reward exploration problem from attempt 1, and abstraction (plans) fixed it where a bigger function approximator didn't.

**Honesty**

- Map 1 shaped the design: stop-first plans, the back-edge overhang, the landing-lip rule and 1-tick timing. An independent review found no map-specific code.
- Saved Map 1 tables are the best of many checks, so Map 1 numbers are optimistic.
- Maps 2–3 were seen in an early pilot. Two aimed-PPO runs (#39) scored them once by accident. Nothing was tuned on them.
- Deep learners and trees have 2 seeds each; raw-button PPO has 1 seed per variant. The DQN curves stop at 600k jumps.
- The hard-course comparison uses the 1.2M-run table against the Map-1-picked DQN (seed 17), PPO (seed 43) and trees. It's one set of 40 courses per pool (fixed seeds), so treat differences of about 10 as noise.
