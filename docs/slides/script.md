# Parkourse: talk script

16 slides, 1189 spoken words, about 8.5 minutes at 140 words per minute. The appendix is not narrated.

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

- How good could any agent be with these 150 plans? We tried every sequence of plans in the simulator, an exhaustive search, and the best streak is at least 911.
- The Q-table gets 75% of that and DQN 78%. The lookahead's 907 isn't a fair race: it checks in the simulator, so it's a two-jump version of that same search.
- On a fresh set of 150 courses, scored once, the order is the same: 734, 754 and 1,014.

## [3:05] The lookahead checks the answer; it doesn't learn it

- Our third agent doesn't learn; it plans. Before each jump it plays plans in our copy of the game's physics, starting from the player's exact position and speed, and keeps one that lands and leaves a way on.
- So it's close to an answer key. In random order it still scores 904 against 907; the Q-table only makes it faster.
- In course terms that's planning with a known model, not learning. Search just means trying moves in the model before making one. The catch: it only works because our simulator matched the live game.

## [3:45] On landable jumps, both learners pick right ~95%

- Here we drop every jump no plan can land, impossible jumps and bad set-ups, and count only wrong choices.
- On jumps some plan can land, the Q-table picks a landing plan 95.2% of the time and DQN 95.1%. The lookahead is always right, because it checks.
- Could the table learn the right choice? Yes: a table with the best plan in each row would be right 98.9% of the time. In all 53 of its mistakes, the right plan had already been tried in that row; it just scored lower, often by under 10 points.
- Why: one row lumps slightly different positions together, and each score also counts the jumps after this one, so it's a noisy average.

## [4:35] Live: 76 of 80 jumps; no plan can land the other 4

- Here's our final run: the 2-jump lookahead on a real Minecraft server, one take per map, restarting on the next block after a miss.
- It lands all 28 jumps on Map 1, 23 of 24 on test Map 2 and 25 of 28 on test Map 3: 76 of 80. In the simulator, the same protocol gives the Q-table 71 and DQN 72.
- Every miss was predicted by the simulator, and none of our 150 plans can land those four jumps. So the next gain needs new moves, not a better learner.

## [5:15] DQN handles new jump shapes; the table slips

- Next we held whole jump shapes out of practice and tested them.
- On 3-block gaps and drops, which sit between practised shapes, DQN lands 100%. The table lands 75% and 48%.
- On 1-block climbs, beyond anything practised, the table lands 35%, close to a random plan's 29%. DQN's best copy lands 97%.
- The table memorises situations; the network learns a function. The lookahead lands any jump some plan can land, because it checks first.

## [5:45] The Q-table names the hard jumps; courses get harder

- We read the 15 lowest-scoring jump shapes, gap, rise and side offset, straight from the Q-table and built courses only from them.
- They're harder in general, not just for one agent. Only about 14 of our 150 jump plans land them, versus about 63 on a typical jump. Fewer ways to succeed means less room for error, for a bot or, we think, a person, though we didn't test people. Both learners' streaks drop: the Q-table by 30%, DQN by 47%.
- The table makes this easy. Each row is a named situation, and each cell holds one plan's average reward and its visit count. Those 15 low scores rest on 6,500 to 30,000 tries each, so we know they're hard, not just untried. We can also list exactly what it never tried: 87% of its cells.
- DQN keeps that knowledge in shared weights, so one update moves its values for many situations at once. Its values pick an almost equally hard set, but with no visit counts a low value could mean hard or never seen. Deep RL has to estimate counts, and saliency maps for deep agents are exploratory, not explanatory (Atrey et al., 2020).

## [7:10] Learners decide in under 1 ms; lookahead can take 1 s

- A game tick is 50 milliseconds. The Q-table decides in 80 microseconds and DQN in half a millisecond.
- The lookahead's median is 11 milliseconds, but its slowest 5% take over a second. That's fine when the bot can stand still between jumps, as in our live run, but not mid-run.
- And plans must act every tick: pressing buttons every second tick would lose 26 jumps.

## [7:40] Our biggest gains came from actions and the simulator

- Looking back: we spent weeks tuning a button-pressing table before changing what it decides. Jump plans beat all 14 of our table tweaks.
- We had a simulator from the start. Using it at decision time took the same table from 638 to 907; switching to DQN added 31.
- And Map 1 was too noisy to rank ideas, so we'd build the 150-course yardstick on day one.

## [8:05] Jump plans plus a lookahead: 76 of 80 jumps live

- To wrap up: jump plans doubled our streaks, DQN learns 20 times faster than the table, and checking plans in the simulator gets within 4 of the best possible.
- Live, that lookahead landed 76 of 80 jumps. The 4 it missed need new moves, which is our next step. Thanks for watching.

## [8:30] How we measured

- Appendix, not narrated: how we measured, for questions.

