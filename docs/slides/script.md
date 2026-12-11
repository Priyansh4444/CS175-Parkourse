# Parkourse: talk script

12 narrated slides, 703 spoken words, about 5.0 minutes at 140 words per minute. The appendix, 2 hidden slide and 3 backup slides after it are not narrated.

## [0:00] Parkourse

- Hi, we're presenting Parkourse, a Minecraft parkour bot. We compare three learners, a Q-table, DQN and PPO, and show them playing live.

## [0:10] Three parkour maps, gaps up to 5 blocks

- The bot jumps block to block across three parkour maps, with gaps up to five blocks.
- Map 1 is for validation; Maps 2 and 3 are test maps it never trains on. Plus 100 for a landing, minus 100 for a fall, and our score is the streak: jumps landed in a row.

## [0:30] 150 jump plans replace ~20 button presses

- Our biggest change was what the agent decides.
- At first a Q-table pressed a button every two ticks, so twenty presses shared one reward and it couldn't tell which one failed.
- Now it picks one of 150 jump plans per jump: run-up, pace, take-off point and air move. The reward lands on the choice that caused it.

## [0:55] One row per jump situation, one score per plan

- Here's what the Q-table really holds. Each row is one jump situation, eight numbers measured at take-off, with a score for each of the 150 plans.
- After each jump, the score moves toward the reward plus 0.9 times the next row's best score. Playing, it takes the top plan.

## [1:20] Jump plans about double streaks on unseen maps

- Same Q-table, now with plans: streaks roughly double on the unseen maps, Map 2 from 12 to 28 percent, Map 3 from 9 to 16.
- The button table had memorised one path: move its start by a fifth of a block and it lands 3 of 100.

## [1:40] DQN and PPO learn ~30× faster and end ~40–50 higher

- To compare learners fairly we score them on 150 generated courses no agent trains on.
- DQN and PPO, two small neural networks over the same plans, need about 30 times less practice than the table and level off 40 to 50 higher. PPO is Casey's part, retrained on our plans and practice courses so it is scored exactly like the other two.
- Why: the table learns each cell alone and tried only 21% of them; the networks share what they learn across similar jumps.

## [2:15] On landable jumps, both learners pick right 94–96%

- Now only the choices: we skip jumps no plan can land.
- On landable jumps the table picks a landing plan 94% of the time, DQN 96%.
- In all 62 of the table's mistakes, the right plan had been tried in that row but scored lower.

## [2:35] Live on Map 1, both learners land all 28 jumps

- Here's our first Q-table on a real Minecraft server, in one take: all 28 jumps of Map 1. Our first DQN also landed all 28 live.
- After we rebalanced practice toward same-height jumps and retrained, the simulator gives the table 27 of 28, 21 of 24 and 22 of 28 on the three maps, DQN 28 of 28, 21 of 24 and 22 of 28, and PPO 26 of 28, 22 of 24 and 24 of 28.

## [3:05] DQN fills in jumps it never practised; the table guesses

- Does it generalize? We held one kind of jump out of practice at a time, then tested it. The faded bar is the table when it did practise them: 86 to 100%.
- Same height first: DQN never practised a flat jump, yet lands 95% of them, filling in from jumps one block up or down. The table lands 38%, about a random plan; on same-height 4-block gaps it lands 22%, DQN 73%.
- On new gaps, drops and climbs, DQN stays at 89 to 100%; the table at 40 to 53%. The table only reuses rows other jumps filled; the network fills in between.

## [3:50] The results hold on unseen maps, live and fresh courses

- Three questions we expect. Does it work on maps it never saw? Yes, and on 150 brand-new courses PPO leads with 763, DQN 723, the table 657.
- Is the live run cherry-picked? No: one take per map, every jump shown.
- Why does it still miss? 65 of 150 courses have a jump none of our plans can land, mostly long same-height gaps. Of every other jump, the table lands 98% from standing, PPO 99% and DQN all of them; the table loses ground in chains.

## [4:25] What worked: better actions, then a network that shares

- What worked: changing what the agent decides beat all 14 of our table tweaks, and DQN's sharing cut practice 30 times.
- What didn't: weeks of tuning the button table. And we'd build the 150-course yardstick on day one, because Map 1 alone was too noisy to rank ideas.

## [4:45] Jump plans made both learners work, live

- To wrap up: jump plans doubled our streaks, DQN learned 30 times faster, and both landed every jump of Map 1 live.
- Next: new moves for the jumps no plan can land. Thanks!

## [hidden] Double DQN + 3-step returns: 729 → 752 on fresh courses

- Hidden slide, not narrated: our DQN upgrade, for questions.

## [hidden] Rebalanced practice: lower raw scores, same ranking

- Hidden slide, not narrated: how the numbers moved when we rebalanced practice, for questions.

## [5:00] How we measured

- Appendix, not narrated: how we measured, for questions.

## [backup] The table tried only 21% of its cells

- Backup, not narrated. A table with the best plan in every row would be right 99.1% of the time, so its rows are fine; the problem is coverage: after 1.2 million practice runs only 21% of its 804 thousand cells were ever tried.

## [backup] The Q-table names the hard jumps; both streaks halve

- Backup, not narrated. The 15 lowest-scoring shapes in the Q-table make harder courses for both learners: only about 14 of 150 plans land them, versus 63 on a typical jump.
- Against random courses of landable jumps (200 courses each), the Q-table's streak falls from 76% to 37% of jumps and DQN's from 86% to 40%; DQN's other seed from 83% to 42%. From standing, DQN misses 4 to 12% of hard jumps against under 1% of random ones.
- Each low score rests on 1,700 to 98,000 tries, so it means hard, not untried. DQN has no visit counts, so a low value could mean hard or never seen (Bellemare et al., 2016; Atrey et al., 2020).

## [backup] PPO memorises a map it trains on; plans carry over

- Backup, not narrated. Casey's PPO presses buttons and learned from demonstrations. Trained on Map 1 it lands 18 jumps in a row there, but misses the first jump of Maps 2 and 3. With helper networks trained on each map it clears Maps 1 and 2. Our three learners never see a map and still land 6 to 28 in a row.

