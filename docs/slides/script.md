# Parkourse: talk script

16 slides, 862 spoken words, about 6.2 minutes at 140 words per minute. The appendix is not narrated.

## [0:00] Parkourse

- Hi, we're Team Parkourse. We taught a bot to do Minecraft parkour: run, jump, land, repeat.
- Its brain is a Q-table, the plain lookup-table kind. We'll skip most of the how and just show you what it can do, and where it falls short.

## [0:20] Land every jump in a row without falling

- Here's the task. Three maps, 80 jumps between them, with gaps up to five blocks.
- Landing a jump is plus 100, falling is minus 100. Our score is simple: how many jumps it lands in a row. One fall ends the streak, so one bad jump costs everything after it.
- This clip is an early version, so you'll see it miss.

## [0:45] Decide once per jump, not every two ticks

- [NEON]

## [0:45] One choice per jump about doubled our streaks

- Our first table pressed a button every two ticks. It memorised its path: perfect from its usual start, but move the start a fifth of a block and Map 3 drops to 3 out of 100.
- So we let it pick one whole jump plan per jump instead.
- Streaks roughly doubled, and that holds on Maps 2 and 3, which it never trained on. From standing, it lands 46 to 48 of the 52 test jumps, and no plan can land more than 49.

## [1:20] Live, the simulator called every test-map miss

- And here it is live, on a real Minecraft server. It lands all 28 jumps of Map 1 in one run, no retries.
- Every jump is just one table lookup. Map 1 is our validation map, so think of this as a demo.
- The early table from the last clip missed exactly the jumps our simulator predicted, so we trust the simulator numbers.

## [1:50] DQN learns 20–40× faster; the table stalls ~30 lower

- From here on we score on 150 made-up courses the agents never train on, about 1,200 jumps.
- We raced the table against DQN, a neural network. DQN hits 640 after about 50 thousand jumps; the table needs about a million.
- That's 20 to 40 times more practice, and then the table levels off about 30 points below. The network shares what it learns between similar jumps; each table row learns on its own.

## [2:20] Best learner: at most ~80% of the best possible

- How good could anything get with our 150 plans? We searched every plan from every state and got at least 911.
- Our best learner is the trees, a fitted Q method, at 733. That's at most about 80 percent.
- Only the planners get close, and they cheat a bit: they test each plan in the simulator before jumping. Even a table trained to copy the planner only gets 676.

## [2:50] Of 466 misses, 223 can't be landed by any plan

- So where do the trees' 466 missed jumps go? 223 can't be landed by any of our plans, so those need new moves.
- For 65, the search ran out of time, so we just don't know.
- That leaves at least 178 that really are the learner's fault, and up to 243 if those unknowns turn out to be landable. So about half of what's missing isn't a learning problem at all.

## [3:20] A perfect table would land 98.9%; only 13% got filled

- Why does the table stall? It's not the rows. If every cell held the right plan, it would land 98.9 percent.
- The problem is filling it: only 13 percent of its 611 thousand cells were ever tried.
- On the same practice data, trees that share between rows add 104, and raw inputs add 38 more. So the fix is more sharing, not finer rows.

## [3:45] What carries over to new jump shapes

- This one's still running, so for now it's a placeholder.
- The question is transfer: when the table meets a jump shape it never practised, what still works and what doesn't? Think of it as a generalisation test for the table itself.
- We'll show which parts of what it learned carry over to new geometry, and where it breaks down. The chart and numbers go in once the runs finish.

## [4:15] Learned lookahead helps a little; the simulator wins

- Next we tried to learn the lookahead instead of simulating it. One model guesses if a plan lands, another guesses if the next jump is still possible from there.
- On fresh courses it beats the trees by 22, mostly from fewer set-up misses. That's about the size of our seed noise, so call it a little.
- It never calls the simulator while playing. The planners still win, because the simulator checks the exact state.

## [4:50] Every learner decides inside one 50 ms tick

- Speed matters too, since a game tick is 50 milliseconds. Every learner decides well inside one tick, so they can play live with no lag.
- The planners usually do too, but their slowest decisions take over half a second.
- And once a plan is picked, it presses buttons every tick. Every two ticks would lose 27 of the 1,114 landable jumps.

## [5:15] Courses from the table's worst jumps halve every run

- Because the table is readable, we can ask it which jumps are hard.
- We built courses out of its lowest-scoring jumps, and every learner's run dropped by about half.
- On those hard courses the table actually beats DQN, 39 to 35 percent. So the table's low scores point at jumps that are hard for everyone, not just for the table.

## [5:40] What we would tell ourselves at the start

- [NEON]

## [5:40] One plan per jump made the Q-table work

- To wrap up: one plan per jump roughly doubled streaks on unseen maps, and live it lands all of Map 1.
- Our best learner gets at most about 80 percent of the best possible, and the table's real problem is that only 13 percent of it ever gets filled.
- Next, we'd share between rows and add moves for the jumps no plan can land. Thanks for watching!

## [6:10] How we measured

- Appendix, not narrated: how we measured, for questions.

