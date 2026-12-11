# Parkourse: talk script

12 narrated slides, 663 spoken words, about 4.7 minutes at 140 words per minute. The appendix, 1 hidden slide and 1 backup slides after it are not narrated.

## [0:00] Parkourse

- Hi, we're Parkourse: a bot that learns Minecraft parkour. We pit three learners against each other, a Q-table, DQN and PPO, and show them jumping live.

## [0:10] Three parkour maps, gaps up to 5 blocks

- The bot jumps block to block across three maps, with gaps up to five blocks. This is a lightly trained Q-table live. As you can see, it misses jumps 4 and 19.
- We use Map 1 for validation and Maps 2 and 3 as test maps it never trains on. These are its rewards: plus 100 per landing, minus 100 per fall. Our score is the streak: jumps landed in a row.

## [0:40] 150 jump plans replace ~20 button presses

- Our biggest win was changing what the agent decides.
- Our first Q-table pressed a button every two ticks: twenty presses shared one reward, so it couldn't tell which one failed.
- Now it picks one of 150 jump plans per jump: run-up, pace, take-off point and air move. Each reward lands on the plan that earned it.

## [1:05] One row per jump situation, one score per plan

- This is the Q-table. Each row is one jump situation, eight numbers measured at take-off, with a score for each of the 150 plans.
- After each jump, the score moves toward the reward plus 0.9 times the next row's best. To play, it takes the top plan.

## [1:25] Jump plans about double streaks on unseen maps

- Same Q-table, now with plans: streaks double on the unseen test maps. Map 2 goes from 12 to 28 percent, Map 3 from 9 to 16.
- The button table had memorised one path: shift its start by a fifth of a block and it lands 3 of 100.

## [1:45] PPO and DQN learn ~30× faster; PPO ends highest

- We score every learner on 150 generated courses none of them trains on.
- PPO and DQN, two small neural networks over the same plans, learn 30 times faster than the table and finish higher. On 150 brand-new courses PPO leads with 763, DQN 723, the table 657, matching Procgen studies where PPO wins most unseen levels.
- Why: the table learns each cell alone and tried only 21% of them; the networks share across similar jumps.

## [2:20] On landable jumps, all three learners pick right 94–96%

- Now just the choices, on jumps some plan can land.
- The table picks a landing plan 94% of the time, DQN 96%, PPO 96%: all three choose well.
- In all 62 of the table's misses, the right plan was already in that row; it just scored lower.

## [2:40] Live on Map 1, both learners land all 28 jumps

- This is our first Q-table on a real Minecraft server, in one take: all 28 jumps of Map 1. Our first DQN landed all 28 live too.
- After rebalancing practice and retraining, all three land 21 or 22 of 24 on Map 2 and 22 to 24 of 28 on Map 3 in the simulator.

## [3:05] Practised or not, PPO and DQN land 80–100%; table 54–76%

- Does it generalize? Yes. We left one small kind of jump out of practice at a time, 4 to 20% of practice.
- Each bar averages a practised run and a never-practised run. PPO and DQN land 80 to 100%, the table 54 to 76%, and all three clear the random plan, the red dashes.
- The table reuses rows other jumps filled; the networks fill in the gaps between.

## [3:30] The Q-table names the hard jumps; every streak halves

- Every table score is an average of real tries with a count, so we can read the table. Its 15 lowest-scoring jump types build courses that halve every streak: the table 76 to 37%, DQN 84 to 41%, PPO 87 to 43%.
- Only 14 of 150 plans land those jumps, against 63 normally: the table found the jumps that are hard for everyone. A network keeps no counts, so it can't tell hard from unseen.

## [4:05] What worked: better actions, then a network that shares

- What worked: changing what the agent decides beat all 14 of our table tweaks, and the networks' sharing cut practice 30 times.
- What didn't: weeks tuning the button table. Next time we'd build the 150-course yardstick on day one; Map 1 alone was too noisy to rank ideas.

## [4:25] Jump plans made every learner work; PPO scored best

- To wrap up: jump plans doubled our streaks, the networks learned 30 times faster with PPO best on new courses, and our first models landed every jump of Map 1 live.
- Next: new moves for the jumps no plan can land, mostly long same-height gaps. Thanks!

## [hidden] Double DQN + 3-step returns: 729 → 752 on fresh courses

- Hidden slide, not narrated: our DQN upgrade, for questions.

## [4:45] How we measured

- Appendix, not narrated: how we measured, for questions.

## [backup] The table tried only 21% of its cells

- Backup, not narrated. A table with the best plan in every row would be right 99.1% of the time, so its rows are fine; the problem is coverage: after 1.2 million practice runs only 21% of its 804 thousand cells were ever tried.

