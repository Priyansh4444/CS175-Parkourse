# Parkourse: talk script

16 slides, 1174 spoken words, about 8.4 minutes at 140 words per minute. The appendix is not narrated.

## [0:00] Parkourse

- Hi everyone, we're presenting Parkourse, our Minecraft parkour bot for CS 175.
- We'll compare three agents, a Q-table, a DQN and a lookahead planner, and end with a live run of the best one.

## [0:15] Three parkour maps, gaps up to 5 blocks

- Our bot jumps block to block across three Minecraft parkour maps, with gaps up to five blocks wide.
- Map 1 has 28 jumps and is our validation map. Maps 2 and 3 are test maps the agents never train on.
- It gets plus 100 for a landing and minus 100 for a fall. Our score is the streak: jumps landed in a row.

## [0:40] 150 jump plans replace ~20 button presses

- Our biggest change wasn't a fancier model; it was what the agent decides.
- At first a Q-table pressed a button every two ticks, so about twenty presses shared one reward, and after a fall it couldn't tell which press was wrong.
- Now it makes one decision per jump: one of 150 plans, a run-up, pace, take-off point and air move. The reward lands on the choice that caused it.

## [1:10] Jump plans about double streaks on unseen maps

- With the same Q-table, jump plans about double streaks on the unseen maps: Map 2 goes from 17% to 40%, Map 3 from 10% to 19%.
- The button table looked perfect from its usual start, 40 of 40. Move the start by 0.2 blocks and it lands 3 of 100 on Map 3. It had memorised one path.

## [1:35] DQN learns ~20× faster and ends ~30 higher

- To compare agents fairly we score them on 150 generated courses, 1,199 jumps, that no agent trains on.
- DQN, a small neural network over the same 150 plans, passes a streak of 640 after about 50 thousand practice jumps. The Q-table needs about a million, 20 times more.
- And the table levels off around 680, about 30 below DQN's 711.

## [2:00] The table tried only 13% of its cells

- Why does the table learn slowly? Not because its rows are too coarse: a table with the best plan in every row would be right 98.9% of the time.
- It's coverage. Even after 1.2 million practice runs, only 13% of its 611 thousand cells were ever tried.
- A table learns every cell separately; a network shares what it learns across similar jumps, which fits DQN needing 20 times less practice.

## [2:30] A lookahead nearly reaches the best possible streak

- How good could any agent be with these 150 plans? A search over every plan reaches a streak of at least 911.
- The Q-table gets 75% of that and DQN 78%. Our third agent, a 2-jump lookahead, gets 907, within 4 of the search.
- On a fresh set of 150 courses, scored once, the order is the same: 734, 754 and 1,014.

## [3:00] The Q-table ranks plans; the simulator checks them

- Our best agent only plans. Before each jump it tries the Q-table's top plans in our simulator and keeps the first that lands without a dead end.
- It still needs a representation, two in fact: the Q-table's row for this jump sets which plans to try first, and the player's exact position and speed start each test.
- In course terms it's model-based planning: a 2-step search in a known model, ordered by Q-values, called rollout (Bertsekas, 1997). The Dyna-Q lecture warns that a wrong model misleads planning; ours matched the live game on every jump.

## [3:40] On landable jumps, both learners pick right ~95%

- Here we drop every jump no plan can land, impossible jumps and bad set-ups, and count only wrong choices.
- On jumps some plan can land, the Q-table picks a landing plan 95.2% of the time and DQN 95.1%. The lookahead is always right, because it checks.
- Could the table learn the right choice? Yes: a table with the best plan in each row would be right 98.9% of the time. In all 53 of its mistakes, the right plan had already been tried in that row; it just scored lower, often by under 10 points.
- Why: one row lumps slightly different positions together, and each score also counts the jumps after this one, so it's a noisy average.

## [4:30] Live: 76 of 80 jumps; no plan can land the other 4

- Here's our final run: the 2-jump lookahead on a real Minecraft server, one take per map, restarting on the next block after a miss.
- It lands all 28 jumps on Map 1, 23 of 24 on test Map 2 and 25 of 28 on test Map 3: 76 of 80. In the simulator, the same protocol gives the Q-table 71 and DQN 72.
- Every miss was predicted by the simulator, and none of our 150 plans can land those four jumps. So the next gain needs new moves, not a better learner.

## [5:10] DQN handles new jump shapes; the table slips

- Next we held whole jump shapes out of practice and tested them.
- On 3-block gaps and drops, which sit between practised shapes, DQN lands 100%. The table lands 75% and 48%.
- On 1-block climbs, beyond anything practised, the table lands 35%, close to a random plan's 29%. DQN's best copy lands 97%.
- The table memorises situations; the network learns a function. The lookahead lands any jump some plan can land, because it checks first.

## [5:40] Hard courses cut the learners 30–47%; lookahead gains

- We built hard courses from the 15 jump shapes the Q-table scores lowest. We could read those straight out of the table.
- The Q-table drops 30% and DQN 47%. The lookahead goes up, 79% to 90%: it only uses the table to order its tries and then checks each plan, so a low table score doesn't hurt it. Random courses also contain impossible jumps; these don't.
- To stress the lookahead, we also built courses from the shapes the fewest plans land, 6 to 15 of 150. The learners fall to 30% and 23%; the lookahead still gets 83%.
- On interpretability: each table row is a named situation, gap, rise and side, and each cell is one plan's expected reward with a visit count. So you can read which jumps it finds hard and how much evidence it has; its best score ranks difficulty with a Spearman of 0.69.
- DQN spreads that knowledge over thousands of shared weights. We can query its Q-values, which rank difficulty a bit worse at 0.61, but there is no cell or visit count to point to. Explaining one of its choices needs probing or attribution tools, which we didn't get to.

## [7:05] Learners decide in under 1 ms; lookahead can take 1 s

- A game tick is 50 milliseconds. The Q-table decides in 80 microseconds and DQN in half a millisecond.
- The lookahead's median is 11 milliseconds, but its slowest 5% take over a second. That's fine when the bot can stand still between jumps, as in our live run, but not mid-run.
- And plans must act every tick: pressing buttons every second tick would lose 26 jumps.

## [7:35] Our biggest gains came from actions and the simulator

- Looking back: we spent weeks tuning a button-pressing table before changing what it decides. Jump plans beat all 14 of our table tweaks.
- We had a simulator from the start. Using it at decision time took the same table from 638 to 907; switching to DQN added 31.
- And Map 1 was too noisy to rank ideas, so we'd build the 150-course yardstick on day one.

## [8:00] Jump plans plus a lookahead: 76 of 80 jumps live

- To wrap up: jump plans doubled our streaks, DQN learns 20 times faster than the table, and checking plans in the simulator gets within 4 of the best possible.
- Live, that lookahead landed 76 of 80 jumps. The 4 it missed need new moves, which is our next step. Thanks for watching.

## [8:25] How we measured

- Appendix, not narrated: how we measured, for questions.

