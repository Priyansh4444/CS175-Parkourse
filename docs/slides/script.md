# Parkourse: talk script

16 slides, 1127 spoken words, about 8.0 minutes at 140 words per minute. The appendix is not narrated.

## [0:00] Parkourse

- Hi everyone, we're presenting Parkourse, our Minecraft parkour bot for CS 175.
- Today we'll focus on what worked, what failed, and how far our learners generalize on real and simulated courses.

## [0:15] Three parkour maps, gaps up to 5 blocks

- Our bot jumps block to block across three Minecraft parkour maps, with gaps up to five blocks wide.
- Map 1 has 28 jumps and serves as validation, while Maps 2 and 3 are unseen test maps with 24 and 28 jumps.
- It gets plus 100 for a landing, minus 100 for a fall, and our main score is streak: jumps landed in a row.

## [0:40] 150 jump plans replace ~20 button presses

- Our biggest breakthrough wasn't a fancier model; it was changing what the agent decides.
- At first, a Q-table pressed one of seven buttons every two game ticks, so roughly twenty presses shared a single plus or minus 100 reward.
- When the bot fell, it couldn't tell which press broke the jump. So we switched to one decision per jump: pick one of 150 jump plans.
- Each plan combines run-up, pace, take-off point, and air move, then presses buttons every tick. Now the reward lands directly on the choice that caused it.

## [1:20] Jump plans about double streaks on unseen maps

- Jump plans about double streaks on the unseen test maps: Map 2 rises from 17% to 40%, and Map 3 from 10% to 19%.
- On validation Map 1, streak jumps from 39% to 82%, and training drops from 55 minutes per seed down to just 7 minutes.
- Before plans, our button-pressing table looked great at 40 out of 40 from its usual start, both live and in sim.
- Shift the start by 0.2 blocks and it fell to 40, 5, and 3 of 100. With plans, standing jumps hit 46 to 48 of 52.

## [2:00] Live runs match every simulated test miss

- To show this isn't cherry-picked, we locked in our strongest learner, fitted-Q trees, using validation scores before touching the live Minecraft server.
- We ran one live pass per map, restarting on the next block after any miss so every jump gets tried once.
- It lands 26 of 28 on Map 1, 21 of 24 on unseen Map 2, and 23 of 28 on unseen Map 3.
- Map 1 is our one sim-to-live gap: it missed 19 and 21, which the sim landed.
- On both unseen test maps it misses exactly the jumps our simulator predicted: 9, 15 and 20 on Map 2, and all five on Map 3.

## [2:45] DQN learns ~20× faster and ends ~30 higher

- Next, we score every learner in sim on 150 held-out validation courses, 1,199 jumps that no agent trains on.
- DQN, a small neural network, crosses a 640 streak after about 50,000 practice jumps, while the Q-table needs about one million—roughly 20 times more.
- Even after a million jumps, the table levels off around 680, about 30 jumps behind DQN's 711 across two seeds.

## [3:15] Our learners reach at most ~80% of search

- On the same 150 validation courses, a search over every plan reaches a streak of at least 911 out of 1,199 jumps.
- Our strongest learner, fitted-Q trees, scores 733, ahead of DQN at 711, the Q-table at 680, and DAgger at 676.
- That puts our learners at roughly 80% of search, while simulator-backed 1-jump and 2-jump lookahead reach 821 and 907.

## [3:40] About half the trees' misses need new moves

- To see why fitted-Q trees stop at 733 out of 1,199 jumps, we broke down all 466 missed jumps.
- 223 of those misses sit behind a jump that none of our 150 plans can land, across 29 courses. No learner can fix those without new moves.
- Another 65 sit on courses where our search timed out, so we mark them unknown.
- That leaves 178 to 243 real learner mistakes—meaning roughly half of our entire gap is an action-set limit, not a learning failure.

## [4:15] Only 13% of table cells tried; sharing adds +104

- We first thought the Q-table stalled because its state buckets were too coarse, so we checked the upper bound of those exact rows.
- If every cell held the right plan, the table's rows would land 98.9% of landable states—1,572 out of 1,590. The buckets aren't the bottleneck.
- The real bottleneck is coverage: only 13% of its roughly 611,000 cells were ever tried, leaving most of the table blank.
- On the same 60,000 runs, the table scores 591; trees on the table's own rows score 695, and trees on the raw inputs 733.

## [4:55] DQN and trees handle new shapes; the table slips

- Live maps were one test of generalising. Next, we hold out whole jump shapes from practice and test them from standing.
- Between practised shapes, 3-block gaps and drops, trees land 89% and 93% and DQN 100%; the Q-table drops to 75% and 48%.
- On 1-block climbs, never practised, the table hits 35% against random's 29%. Trees hit 64%; DQN's kept copy 97%, its last copy only 72%.
- So the table memorises situations, while trees and DQN learn a function. A fresh 150-course check, seed 5151, shows the same pattern.

## [5:35] Hard courses cut every learner's streak 30–47%

- Next, we built hard courses from the 15 jump shapes the Q-table scores lowest, about 320 jumps per set.
- Every learner drops sharply: the Q-table falls 30%, trees fall 37%, and DQN falls 47%, from 67% down to 35%.
- The table's scores also rank jump difficulty, 0.69 Spearman versus 0.61 for DQN, so a readable table tells you which jumps are hard.

## [6:00] Learned lookahead adds +22, inside seed noise

- Since simulator lookahead scored so high, we tried learning a lookahead model without the simulator on a new set of 150 courses.
- It reaches 846 versus 824 for fitted-Q trees, while simulator lookahead hits 920 and 1,014 against a search lower bound of 1,020.
- That plus 22 is about the 18-point gap between two training seeds of the trees, so we treat it as noise.
- Set-up misses fell from 25 to 20, but wrong-choice misses rose from 23 to 28.

## [6:35] Every learner decides within 14 ms; a tick is 50 ms

- In live Minecraft, one game tick is 50 milliseconds, and every learned agent stays well under that, even its slowest 5%.
- Medians run from 80 microseconds for the Q-table to 6.3 milliseconds for learned lookahead, while the simulator planners' slowest 5% take 0.6 and 1.3 seconds.
- Running plans every single tick matters: buttons every two ticks would lose 27 landable jumps and gain only 1.

## [7:00] Changing actions beat every table tweak we tried

- Looking back, we spent weeks tuning the button-pressing table before changing what it decides; jump plans beat any of our 14 table tweaks, which gained at most about 50.
- We also got a hypothesis backwards: we expected finer state bins to help the table, but they hurt even with 10 times more data.
- Map 1 was too noisy—one table run swung from 368 to 120 in 2,000 runs—so we'd build the 150-course yardstick on day one.
- If we had another week, we'd expand the move set: aiming at a block's near edge already makes 21 of 85 unlandable jumps landable.

## [7:45] Jump plans ~doubled test streaks; new moves are next

- To wrap up: jump plans about doubled test streaks, our live runs matched every simulated test miss, and trees decide in under 3 milliseconds.
- Our clearest next step is adding near-edge moves to the plan library and running repeated live trials. Thanks for watching.

## [8:05] How we measured

- Appendix, not narrated: how we measured, for questions.

