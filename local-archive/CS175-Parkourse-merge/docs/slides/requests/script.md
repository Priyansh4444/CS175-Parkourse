# Parkourse: talk script

13 narrated slides, 692 spoken words, about 4.9 minutes at 140 words per minute. The appendix, 1 hidden slide and 1 backup slides after it are not narrated.

## [0:00] Parkourse

- Hi, we're team Parkourse, and we built a bot that learns Minecraft parkour. You'll see the one change that made it work, three learners compared, a Q-table, DQN and PPO, and our bot clearing a map live.

## [0:15] Three parkour maps, gaps up to 5 blocks

- The bot jumps block to block across three maps, with gaps up to five blocks. This is a lightly trained Q-table, live. As you can see, it still misses a couple of jumps.
- Map 1 is for validation; Maps 2 and 3 are test maps it never trains on. The rewards: plus 100 for a landing, minus 100 for a fall. Our score is the streak: jumps landed in a row.

## [0:45] 150 jump plans replace ~20 button presses

- Our biggest win came from changing what the agent decides.
- Our first Q-table pressed a button every two ticks. Twenty presses shared one reward, so it couldn't tell which one failed.
- Now it picks one of 150 jump plans per jump based on the encyclopedia of jumps: run-up, pace, take-off point and air move. The reward lands on the plan that earned it. We will see why in the next few slides.

## [1:15] One row per jump situation, one score per plan

- Each row of the Q-table is one jump situation, eight numbers similar to before (velocity on both axes, jump, heigh differences, distance, onground) measured at take-off, with a score for each of the 150 plans.
- After every jump, the score moves toward the reward plus 0.9 times the next row's best. To play, it takes the top plan.
- These rows are based on the Q-Table, 

## [1:45] Jump plans about halve misses on unseen maps

- Same Q-table, new plans, a tenth of the practice: misses on the test maps drop by about half. Map 2 goes from 57 to 79 percent of jumps landed, Map 3 from 57 to 76.
- The button table had memorised one path. Nudge its start a fifth of a block, and it lands just 3 tries in 100.

## [2:10] PPO and DQN learn ~30× faster; PPO ends highest

- Now the three learners. We tested them on 150 courses they never practised on.
- PPO and DQN are small neural networks that pick from the same 150 plans. They reach the table's level with about 30 times less practice, then climb higher. At their best, PPO reaches about 730, DQN about 700, and the table about 650.
- Why? The table learns each cell on its own, and it only ever tried about a fifth of them. The networks share what they learn between similar jumps.

## [2:45] Graded one pick at a time, all three are right 94–96%

- We then froze each learner and graded every pick against an answer key: which of the 150 plans would land.
- Unlike the last slide, one miss doesn't end anything; each pick counts on its own.
- Pick by pick, all three are right about 95 percent of the time. The gap in streaks comes from misses adding up.

*Reader context (not read aloud)*

> Answer key: made beforehand by trying all 150 plans from each spot in the simulator. The learners never see it; they pick as they normally do and don't learn during the test.
>
> Jumps no plan can land (85 of 1,198) are skipped, since there is no right answer to grade.
>

## [3:10] Live on Map 1, our Q-table lands all 28 jumps

- Remember those missed jumps? Here is our trained Q-table on a real Minecraft server, in one take: all 28 jumps of Map 1, no misses.

*Reader context (not read aloud)*

> Why only the Q-table: this live run used the Q-table we trained first, on our earlier practice mix. Our first DQN also landed all 28 jumps live, but that run was not filmed, so the slide shows only what you can see.
>
> Trained vs retrained: later we changed the practice courses to a more balanced mix of jumps and retrained all three learners on it. Those final models were scored only in the simulator, not live. On the same maps they land 26 to 28 of 28 on Map 1, 21 or 22 of 24 on Map 2 and 22 to 24 of 28 on Map 3, restarting after a miss. Maps 2 and 3 were never trained on.
>

## [3:20] Practised or not, PPO and DQN land 80–100%; table 54–76%

- Does it generalize? Yes. We left one kind of jump out of practice at a time, 4 to 20 percent of practice.
- Each bar averages a practised run and a never-practised run. PPO and DQN land 80 to 100 percent, the table 54 to 76, and all three beat the random plan, the red dashes.
- The table reuses rows other jumps filled. The networks fill the gaps between.

## [3:50] The Q-table names the hard jumps; every streak halves

- One bonus of a table: you can read it. We built courses from the 15 jump types it rates worst, and every streak halved: the table 76 to 37 percent, DQN 84 to 41, PPO 87 to 43.
- These jumps really are hard: only about 14 of 150 plans land them, against 63 on a typical jump. A network can't point to them like this.

*Reader context (not read aloud)*

> 'Rates worst' means the jump types whose best score in the table is lowest, the ones the table expects to go worst. It does not mean least practised: each of these 15 types was tried between 1.7 thousand and 98 thousand times.
>
> '14 of 150 plans': in our jump encyclopedia every jump type is tried with all 150 plans. A typical jump that some plan can land has about 63 plans that work; the table's 15 worst-rated types have only about 14. So the table's low scores point at jumps that are hard for any learner, not just for the table.
>
> Streak here is the share of jumps landed in a row, over 200 courses of 8 jumps for each set (normal and hard).
>

## [4:20] What worked: better actions, then a network that shares

- What worked: changing what the agent decides beat all 14 of our table tweaks, and networks that share cut practice 30 times.
- What didn't: weeks tuning the button table. Next time, we'd build the 150-course yardstick on day one. Map 1 alone was too noisy.

## [4:40] Jump plans made every learner work; PPO scored best

- Three takeaways. Jump plans halved our misses. The networks learned 30 times faster, with PPO best on brand-new courses. And our bot landed every jump of Map 1 live.
- Next: new moves for the long same-height gaps no plan can land.

## [4:55] Thank you

- Thanks for watching!

## [hidden] Double DQN + 3-step returns: 729 → 752 on fresh courses

- Hidden slide, not narrated: our DQN upgrade, for questions.

## [4:55] How we measured

- Appendix, not narrated: how we measured, for questions.

## [backup] The table tried only 21% of its cells

- Backup, not narrated. A table with the best plan in every row would be right 99.1% of the time, so its rows are fine; the problem is coverage: after 1.2 million practice runs only 21% of its 804 thousand cells were ever tried.

