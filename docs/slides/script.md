# Parkourse: talk script

12 narrated slides, 670 spoken words, about 4.8 minutes at 140 words per minute. The appendix, 1 hidden slide and 1 backup slides after it are not narrated.

## [0:00] Parkourse

- Hi, we're presenting Parkourse, a Minecraft parkour bot. We compare three learners, a Q-table, DQN and PPO, and show them playing live.

## [0:10] Three parkour maps, gaps up to 5 blocks

- The bot jumps block to block across three parkour maps, with gaps up to five blocks. Here's a lightly trained table live: it misses jumps 4 and 19.
- Map 1 is for validation; Maps 2 and 3 are test maps it never trains on. Plus 100 for a landing, minus 100 for a fall, and our score is the streak: jumps landed in a row.

## [0:35] 150 jump plans replace ~20 button presses

- Our biggest change was what the agent decides.
- At first a Q-table pressed a button every two ticks, so twenty presses shared one reward and it couldn't tell which one failed.
- Now it picks one of 150 jump plans per jump: run-up, pace, take-off point and air move. The reward lands on the choice that caused it.

## [1:00] One row per jump situation, one score per plan

- Here's what the Q-table really holds. Each row is one jump situation, eight numbers measured at take-off, with a score for each of the 150 plans.
- After each jump, the score moves toward the reward plus 0.9 times the next row's best score. Playing, it takes the top plan.

## [1:25] Jump plans about double streaks on unseen maps

- Same Q-table, now with plans: streaks roughly double on the unseen maps, Map 2 from 12 to 28 percent, Map 3 from 9 to 16.
- The button table had memorised one path: move its start by a fifth of a block and it lands 3 of 100.

## [1:45] PPO and DQN learn ~30× faster; PPO ends highest

- To compare learners fairly we score them on 150 generated courses no agent trains on.
- PPO and DQN, two small neural networks over the same plans, need about 30 times less practice than the table and level off higher. On 150 brand-new courses PPO leads with 763, DQN 723, the table 657, which fits Procgen studies where PPO often beat DQN on unseen layouts.
- Why: the table learns each cell alone and tried only 21% of them; the networks share what they learn across similar jumps.

## [2:20] On landable jumps, all three learners pick right 94–96%

- Now only the choices: we skip jumps no plan can land.
- On landable jumps the table picks a landing plan 94% of the time, DQN 96%, PPO 96%.
- In all 62 of the table's mistakes, the right plan had been tried in that row but scored lower.

## [2:40] Live on Map 1, both learners land all 28 jumps

- Here's our first Q-table on a real Minecraft server, in one take: all 28 jumps of Map 1. Our first DQN also landed all 28 live.
- After we rebalanced practice and retrained, the simulator gives all three 21 or 22 of 24 on Map 2 and 22 to 24 of 28 on Map 3.

## [3:05] Practised or not, PPO and DQN land 80–100%; table 54–76%

- Does it generalize? We left one small kind of jump out of practice at a time, 4 to 20% of practice jumps, with full practice on everything else.
- Each bar averages a run that practised those jumps and one that never did: PPO and DQN land 80 to 100%, the table 54 to 76%.
- The table only reuses rows other jumps filled; the networks fill in between.

## [3:30] The Q-table names the hard jumps; every streak halves

- Because every table score is an average of real tries with a count, we can read the table. Its 15 lowest-scoring jump types make courses that halve every learner's streak: the table from 76 to 37%, DQN 84 to 41%, PPO 87 to 43%.
- Only 14 of 150 plans land those jumps, against 63 normally, so the table found jumps that are hard for everyone. A network has no counts, so a low value could mean hard or never seen.

## [4:05] What worked: better actions, then a network that shares

- What worked: changing what the agent decides beat all 14 of our table tweaks, and the networks' sharing cut practice 30 times.
- What didn't: weeks of tuning the button table. And we'd build the 150-course yardstick on day one, because Map 1 alone was too noisy to rank ideas.

## [4:25] Jump plans made every learner work; PPO scored best

- To wrap up: jump plans doubled our streaks, the networks learned 30 times faster with PPO scoring best on new courses, and our first models landed every jump of Map 1 live.
- Next: new moves for the jumps no plan can land, mostly long same-height gaps. Thanks!

## [hidden] Double DQN + 3-step returns: 729 → 752 on fresh courses

- Hidden slide, not narrated: our DQN upgrade, for questions.

## [4:45] How we measured

- Appendix, not narrated: how we measured, for questions.

## [backup] The table tried only 21% of its cells

- Backup, not narrated. A table with the best plan in every row would be right 99.1% of the time, so its rows are fine; the problem is coverage: after 1.2 million practice runs only 21% of its 804 thousand cells were ever tried.

