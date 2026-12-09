# Parkourse: talk script

16 slides, 152 spoken words, about 1.1 minutes at 140 words per minute. The appendix is not narrated.

## [0:00] Parkourse

- Hi, we're Team Parkourse. We taught a bot to do Minecraft parkour.

## [0:05] Land every jump in a row without falling

- Three maps, 80 jumps, gaps up to five blocks.

## [0:10] Decide once per jump, not every two ticks

- One decision per jump, so the reward lands on the choice that caused it.

## [0:15] One choice per jump about doubled our streaks

- Streaks roughly doubled on maps it never trained on.

## [0:20] Live, the simulator called every test-map miss

- Live on all three maps; on the test maps it missed exactly the jumps the simulator predicted.

## [0:25] DQN needs ~20× less practice; the table stalls ~30 lower

- DQN passes 640 after about 50k jumps; the table needs about 1M.

## [0:30] Our learners reach at most ~80% of the best possible

- Search finds at least 911; the trees reach 733.

## [0:35] About half of what's missing no learner can win back

- 223 lost behind unlandable jumps, 65 unknown, 178 or more learner mistakes.

## [0:40] A perfect table would land 98.9%; only 13% got filled

- Only 13% of the table was ever tried; sharing between rows fixes most of it.

## [0:45] On new shapes the table falls toward random

- Trees and DQN carry over between practised shapes; the table does not.

## [0:50] Learned lookahead helps a little; the simulator wins

- +22 over the trees, inside seed noise.

## [0:55] Every learner decides inside one 50 ms tick

- All learners decide far inside one tick.

## [1:00] Every learner loses 30–47% on the table's worst jumps

- The table's scores point at jumps that are hard for everyone.

## [1:05] What we would tell ourselves at the start

- What we learned.

## [1:05] One plan per jump made the Q-table work

- Thanks for watching!

## [1:05] How we measured

- Appendix, not narrated: how we measured, for questions.

