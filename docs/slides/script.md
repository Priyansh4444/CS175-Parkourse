# Parkourse: talk script

17 slides, 1369 spoken words, about 9.8 minutes at 140 words per minute.

## [0:00] Parkourse

- Hi, we're Team Parkourse. We taught a bot to do Minecraft parkour: sprinting and jumping from block to block without falling off.
- Its brain is a Q-table, a big lookup table that scores every choice in every situation. That's the method from lecture 7.
- We'll show what failed first, what fixed it, how close we get to the best possible, and what the table learns.

## [0:30] The task: land jumps of up to 4 blocks across three Minecraft courses without falling

- We set it up as a Markov decision process, the framework from the first lectures. The state is what the bot knows about the next block: how far, how high, how far sideways, plus its own speed.
- It has seven buttons, like walk, run and run-jump, and presses one every two game ticks, a tenth of a second.
- Reward is plus 100 for landing and minus 100 for falling, so it only hears back at the end of each jump.
- Timing is tight: a quarter block of takeoff error is enough to make a long jump fall short.

## [1:10] A Q-table that pressed buttons memorised one path instead of learning to jump

- Our first try was plain Q-learning with epsilon-greedy: mostly press the best-known button, sometimes a random one.
- Random pressing almost never lands. Only 0.05 percent of random runs clear Map 3's first jump, so the table rarely sees a reward. That's the exploration problem.
- Holding random buttons for 1 to 4 steps and replaying successes backward got it to 40 out of 40. At home, it looked perfect.
- But move the start by up to a fifth of a block and Map 3 lands only 3 out of 100; Map 2 lands 5. It memorised a path. That's overfitting.

## [1:50] Twenty button presses shared one reward, so the table could not tell which press failed

- Why did it fail? Credit assignment, from lecture 8. One jump is about twenty button presses, and they all share a single reward at the end.
- When the bot falls, the table can't tell which press was the mistake, so all twenty get blamed.
- Two more problems: the same table row comes before both short and long gaps, and a two-tick step can skip the last moment to take off.
- In short, each decision was too small for the reward to reach it.

## [2:30] A jump plan bundles run-up, takeoff and air control into one choice per jump

- So we changed what one choice means. Instead of a button, the agent picks a whole jump plan. In lecture terms these are options, or temporal abstraction: one decision that lasts many steps.
- A plan has four parts: the run-up, walk or sprint, where to take off, and what to do in the air. Five times two times five times three is 150 plans.
- Q-learning still learns which plan fits which jump: one row per takeoff situation, and one score for each of the 150 plans.

## [3:05] Choosing one plan per jump doubled our streaks on maps the agent never saw

- It worked. These bars are streaks: jumps landed in a row from every start, as a share of the most possible. Grey is the old button table, cyan is plans.
- Map 1 went from 39 to 82 percent, and the two test maps it never trained on roughly doubled as well, so this isn't memorising.
- From standing it lands 46 to 48 of 52 test jumps, and no plan at all can land more than 49. Training dropped from 55 minutes to 7, partly because it needed 60 thousand plan runs instead of 600 thousand button runs.

## [3:45] Map 1 scores swung by 100+ between checks, so we moved to 150 held-out courses

- Then we found our yardstick was the problem. Map 1 has only 28 jumps, so its score swung by over 100 between checks, and we kept lucky peaks. That's variance.
- Three fixes: score on 1,199 jumps from 150 generated courses it never trains on; set the step size to one over the visit count, so each cell averages every try; and report the mean of the last three checks.
- On the right you can see the result: the new step size gives a much steadier curve.

## [4:25] On a real server the table lands all 28 jumps of Map 1 in one run

- Here it is on a real Minecraft server, sped up four times. No neural network: every jump is one table lookup.
- On the left, after 1.2 million practice runs, it lands all 28 jumps of Map 1 in one go.
- On the right, an early table after 60 thousand runs misses jumps 4 and 19, exactly the two our simulator predicted. That's why we trust the simulator numbers.
- Map 1 is our validation map, so treat this as a demo, not a test score.

## [5:00] DQN needs 20–40× fewer jumps; the table catches up, then levels off 30–50 below

- Next we raced the table against DQN, a deep Q-network: a neural network that estimates the same scores, from lectures 9 and 10.
- The height is the chain score: jumps landed in a row across the 150 held-out courses, out of 1,199. DQN passes 640 after 50 thousand jumps. The table needs about a million, twenty to forty times more, then levels off 30 to 50 points below.
- Why? The network shares what it learns between similar jumps, while each table row has to learn alone, from its own tries.

## [5:40] Our best learner reaches 82% of the best the 150 plans allow; only planners get there

- How good could any agent be with these 150 plans? We searched every plan from every state, which takes minutes per course, and got at least 911.
- Our best learner, PPO, a policy-gradient method, reaches 748: 82 percent of that. Our Q-table is at 638.
- Only the planners come close, at 821 and 907, because they test plans in the simulator before each jump. Learners have to guess from experience, so the gap between 748 and 911 is the price of not looking ahead.

## [6:15] About half the missed jumps are impossible with these plans; only 1 in 3 is the learner's fault

- So where do the missing jumps go? This is our error analysis. Start from all 1,199 and take away each kind of miss.
- 223 can't be landed by any plan, so they need new moves. For 65 more, the search ran out of time, so we don't know.
- That leaves 163 real learner mistakes: picking a plan that misses when another would land, or landing somewhere that makes the next jump impossible.
- So about half the misses are impossible with these plans, and only about one in three is the learner's fault. Better learning alone can win back at most 163.

## [6:55] A perfectly filled table would land 98.9% of landable jumps; filling it is the problem

- We tested why the table falls short. If every cell held the right answer, our rows would land 98.9 percent of landable states.
- Grouping similar states into one row costs only 18 of those. The problem is filling it: 611 thousand cells, and only 80 thousand were ever tried even once.
- Trees that share what nearby rows learned add 105, and raw numbers add 40 more. So DQN wins by sharing between rows, and the fix for the table is more sharing, not finer rows.

## [7:35] What the table learns vs what transfers to new geometry

- Results pending. This slide will show what the table learns, and which parts of it carry over to new jump shapes.

## [7:40] Learning to look one jump ahead

- Results pending. This slide will show a learner that looks one jump ahead, the way the planners do.

## [7:50] Every learner decides within one tick; pressing buttons every 2 ticks costs 27 hard jumps

- Two checks on timing. Left: each dot is a method; higher scores better, further left decides faster. Every learner decides within one game tick, 50 milliseconds; the slowest, the trees, take 25. The planners are usually fast too, but their slowest decisions take over half a second.
- Right: once a plan is picked, pressing buttons only every two ticks loses 27 jumps, all hard shapes like a flat 4-block gap that need the very last takeoff tick.
- So: decide once per jump, but press buttons every tick. Minecraft agents like VPT also act every tick.

## [8:30] The table's scores reveal hard jumps; courses built from them cut every learner by 46–61%

- Because a table is a lookup, we can read it: every number is one jump type and one plan. Its favourite plan lands on 36 of 37 jump types.
- Left: each dot is a jump type, and lower means the table found a working plan sooner. Hard jumps have few working plans. A flat 4-block gap has only 9 of 150, so the table needs about 60 tries to find one.
- Right: we built courses from the jumps the table scores lowest. They cut every learner's run by 46 to 61 percent, DQN included.

## [9:10] What we learned, and what's next

- What we learned: choosing the right unit of action mattered most. One plan per jump fixed credit assignment and doubled our streaks on unseen maps.
- Measure on many held-out jumps, or you end up keeping lucky peaks and fooling yourself.
- The table's rows are good enough. Filling them is the slow part, which is why sharing between rows wins.
- Next: share between rows, learn to look one jump ahead, and add moves for the 223 jumps no plan can land. Thanks for watching!

