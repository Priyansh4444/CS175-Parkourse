# Parkourse: talk script

14 slides, 1059 spoken words, about 7.6 minutes at 140 words per minute. The appendix is not narrated.

## [0:00] Parkourse

- Hi everyone, we're presenting Parkourse, our Minecraft parkour bot for CS 175.
- We'll compare two learners from the course, a Q-table and a DQN, and show them playing live on a real Minecraft server.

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

## [2:30] On landable jumps, both learners pick right ~95%

- Here we drop every jump no plan can land, impossible jumps and bad set-ups, and count only wrong choices.
- On jumps some plan can land, the Q-table picks a landing plan 95.2% of the time and DQN 95.1%.
- Could the table learn the right choice? Yes: a table with the best plan in each row would be right 98.9% of the time. In all 53 of its mistakes, the right plan had already been tried in that row; it just scored lower, often by under 10 points.
- Why: one row lumps slightly different positions together, and each score also counts the jumps after this one, so it's a noisy average.

## [3:20] Live on Map 1, both learners land all 28 jumps

- Here's the Q-table on a real Minecraft server, in one take: all 28 jumps of Map 1. DQN also landed all 28 live, matching the simulator for both.
- On the two test maps they never trained on, in the simulator with a restart after each miss, DQN lands 22 of 24 and 22 of 28, the table 21 and 22.

## [3:45] DQN handles new jump shapes; the table slips

- Next we held whole jump shapes out of practice and tested them.
- On 3-block gaps and drops, which sit between practised shapes, DQN lands 100%. The table lands 75% and 48%.
- On 1-block climbs, beyond anything practised, the table lands 35%, close to a random plan's 29%. DQN's best copy lands 97%.
- The table memorises situations; the network learns a function.

## [4:10] The Q-table names the hard jumps; courses get harder

- We read the 15 lowest-scoring jump shapes, gap, rise and side offset, straight from the Q-table and built courses only from them.
- They're harder in general, not just for one agent. Only about 14 of our 150 jump plans land them, versus about 63 on a typical jump. Fewer ways to succeed means less room for error, for a bot or, we think, a person, though we didn't test people. Both learners' streaks drop: the Q-table by 30%, DQN by 47%.
- The table makes this easy. Each row is a named situation, and each cell holds one plan's average reward and its visit count. Those 15 low scores rest on 6,500 to 30,000 tries each, so we know they're hard, not just untried. We can also list exactly what it never tried: 87% of its cells.
- DQN keeps that knowledge in shared weights, so one update moves its values for many situations at once. Its values pick an almost equally hard set, but with no visit counts a low value could mean hard or never seen. Deep RL has to estimate counts, and saliency maps for deep agents are exploratory, not explanatory (Atrey et al., 2020).

## [5:35] The results hold on unseen maps, live and fresh courses

- Three questions we expect. Does it work on maps it never saw? Yes: DQN never trained on Maps 2 and 3 and still lands 22 of 24 and 22 of 28, and on 150 brand-new courses it still beats the table.
- Is the live run cherry-picked? No: one take per map, every jump shown. Both learners landed all 28 jumps of Map 1 live, as the simulator predicted.
- Why does it still miss? 29 of our 150 test courses hit a jump none of our 150 plans can land. That needs new moves, not a better learner.

## [6:15] What worked: better actions, then a network that shares

- What worked: we spent weeks tuning a button-pressing table before changing what it decides. Jump plans beat all 14 of our table tweaks.
- What didn't: the table can't share. It learns each cell on its own, so it tried only 13% of them. DQN shares what it learns across similar jumps and needed 20 times less practice.
- And Map 1 was too noisy to rank ideas, so we'd build the 150-course yardstick on day one.

## [6:50] Jump plans made both learners work, live

- To wrap up: deciding one jump plan at a time doubled our streaks on unseen maps, and DQN learned 20 times faster than the table.
- Both learners pick a landing plan about 95% of the time, and both landed every jump of Map 1 live.
- We also upgraded DQN with two textbook fixes, Double DQN and 3-step returns. Picked on validation and scored once on 150 fresh courses, it goes from 754 to 809, because a bad set-up for the next jump now counts against the plan that caused it. The jumps it still misses need new moves, which is our next step. Thanks for watching.

## [7:35] How we measured

- Appendix, not narrated: how we measured, for questions.

