# Results

Every number below comes from a file in this folder or a command in the root README.

## Two tabular learners

Both learners make one decision per jump, while the bot is on the ground. The action is a routine timed in ticks: back up, sprint, sprint-jump, sprint in the air, then release. Neither one makes a decision in midair.

| | Grounded Q-table (`parkour.grounded`) | Trajectory table (`parkour.trajectory`) |
| --- | --- | --- |
| Kind | Model-free. A contextual bandit: Q[state][routine] holds the sample-average return. | Model-based. A learned table of where each routine carries the bot, plus a one-step lookup to plan the jump. |
| Learns from | ε-greedy attempts at the target layouts, from shifted starts | Its own jumps off a lone block, with no target in the world |
| State / table key | The line from bot to target, binned: edge, room behind, gap, depth, rise | Heading angle (0–45° in 5° steps) × distance to the takeoff edge (0.025 bins). Each cell holds a per-tick path. |
| Decision | Look up the state, take the best routine | Take the routine whose path comes down through the target's top with the widest margin |

## First jump of each map

Starts are the nominal start plus starts shifted up to 0.2 blocks, the same set for every row.

| | Map 1 | Map 2 | Map 3 | Files |
| --- | ---: | ---: | ---: | --- |
| Grounded Q-table, simulator (100 starts) | 100 | 100 | 100 | `simulator/grounded-maps.jsonl` |
| Grounded Q-table, live (50 starts) | 50 | 50 | 50 | `live/grounded-map-*.jsonl` |
| Trajectory table, simulator (100 starts) | 100 | 98 | 98 | `simulator/trajectory-maps.jsonl` |
| Trajectory table, live (50 starts) | 50 | 48 | 50 | `live/trajectory-map-*.jsonl` |
| Per-step Q-table trained from the nominal start only (simulator, 100 starts) | 27 | 7 | 1 | `simulator/per-step-maps.jsonl` |

The per-step row is not a like-for-like comparison: that table only ever saw the nominal start. In an earlier experiment, a per-step learner trained on shifted starts reached 198–274 of 300 (two seeds, simulator only). That run's code lives outside this folder.

The grounded Q-table was trained on these three maps. The trajectory table never saw them.

## Every encyclopedia block jump

The benchmark is the 65 block-to-block jumps from Maxaraxa's Minecraft Parkour Encyclopedia (`parkour/maps/encyclopedia-jumps.csv`), each from 30 random starts on a one-block platform, 1,950 starts in all. A start counts as reachable if any of the 825 routines lands from it. That is the ceiling for any policy using this routine set.

| | Landed | Out of reachable | Out of all starts |
| --- | ---: | ---: | ---: |
| Trajectory table (`simulator/trajectory-blocks.jsonl`) | 960 | 1,049 (91.5%) | 1,950 (49%) |
| Grounded Q-table, trained on 220 generated jumps that are not in the encyclopedia (`simulator/encyclopedia-py.jsonl`) | 278 | 1,052 (26%) | 1,950 (14%) |

- **Where the Q-table fails:** 886 of its 1,950 starts reached a state it had never visited. It can only answer for states it has seen, and an earlier prototype run with 741 generated jumps did not improve on this.
- **Trajectory table precision:** when it predicts a landing, it lands 66% of the time (960 of 1,462 decisions). Some of those decisions were made on starts no routine can land from.
- **Bunny-hop jumps:** of the 23 jumps the sheet marks as needing a bunny-hop, only 8-12 has reachable starts. A single jump makes it from 30 of 30 starts, and the trajectory table lands 29. The other 22 have no reachable start, which matches the sheet. Its labels date from 2015 (version 1.8) and are partly subjective.

| Difficulty (sheet) | Trajectory table: landed / reachable |
| --- | --- |
| Easy | 409 / 424 |
| Easy-Medium | 194 / 210 |
| Medium | 172 / 193 |
| Medium-Hard | 50 / 64 |
| Hard | 113 / 130 |
| Very Hard | 12 / 15 |
| Insane | 10 / 13 |

Ladder catches are out of scope and not included.

## Rotation, mirroring, and moving

Shifting the start by up to 0.2 blocks changes the problem for a table that memorized one trajectory: see the per-step row above. Rotating, mirroring, or moving a jump changes nothing:

- `parkour/test_invariance.py` (unit test) covers 2 jumps × 2 starts × 103 routines under rotate 90/180/270, mirror, and move. Every ending matches, including the landing tick.
- `simulator/inv-*.json` (sweep) covers 7 jumps × 3 starts × 825 routines under six transforms: 17,325 of 17,325 comparisons per transform match. The sweep was meant to cover 15 jumps, but a shell redirect cut two job lists short.

That is why the trajectory table can fold every heading into 0–45°. Both checks run in the simulator. Rotated layouts have not been run live.

## Decision time

`bench_decisions.py`, on an Intel Core Ultra 7 255H, median and p95 of 30,000 calls:

| Controller | Work | Median | p95 |
| --- | --- | ---: | ---: |
| Grounded Q-table | one lookup per jump | 2.8 µs | 3.3 µs |
| Per-step Q-table | one lookup per 2-tick step (about 7–15 per jump) | 3.4 µs | 3.7 µs |
| Trajectory table | scan 825 stored paths per jump | 54 µs | about 110 µs |
| Neural net 5-64-64-825 (numpy, random weights) | one forward pass, timing reference only | 16.6 µs | 17.5 µs |
| Simulator search, stopping at the first routine that lands | up to 825 simulations | 84 ms | 418 ms |

The trajectory median is the median of the per-jump medians in `simulator/trajectory-blocks.jsonl`. Its p95 comes from the prototype run, which measured 0.107 ms.

A Minecraft tick is 50 ms, so every learned controller decides well inside one tick. The simulator search does not.

## mineflayer-pathfinder

mineflayer-pathfinder 2.4.5, defaults, live server, nominal starts:

| Map | First jump | Result |
| --- | --- | --- |
| 1 | 3 forward, +1 | Planned and landed 20/20. Planning took a median of 1.4 ms per path. |
| 2 | 4 forward, +1 | No path, every attempt |
| 3 | 5 forward, flat | No path, every attempt |

The no-path results follow from its source (`lib/movements.js`, `getMoveParkourForward`). Parkour moves go only along the four cardinal directions and land 2–4 blocks ahead (gaps of 1–3). They allow at most one block up, and only up to 3 ahead ("4 Blocks forward 1 block up is very difficult and fails often"). They allow at most one block down. By those rules, only 1 of the 65 encyclopedia jumps (`3`) is in its move set. That count comes from reading the source, not from running it.

Baritone was not measured. Its feature list claims sprint jumps over 1–3 block gaps.

## Simulator validation against mcpk.wiki

`simulator/validate-mcpk.ts` sprint-jumps off a pillar and records the bot's height each tick. All 20 rows match the 1.9+ column of the mcpk.wiki [Tiers](https://www.mcpk.wiki/wiki/Tiers) table to 4 decimals (`simulator/validate-mcpk.txt`, where row 1 is the start pose). Counting the tick that applies the jump as tick 1, the first descending crossing of +1, flat, −1, −2 and −3 comes at tick 9, 12, 14, 15 and 17. Those match the wiki's jump durations for those tiers.

## Not established

- **Live coverage:** live runs cover the three maps' first jumps only. The encyclopedia, rotated layouts, and generated jumps are simulator results.
- **Single jumps only:** neither learner chains jumps, and whole courses still come from demonstration replay. A trajectory-table course runner would also need the landing state (velocity, position) as part of the key.
- **Routine set limits:** bunny-hops and preplanned midair turns are not in the routine set. 4>2 needs a turn.
- **Map 3 miss:** one unexplained live miss on Map 3 (nominal start, first reset after joining) did not reproduce in 65 later attempts.
