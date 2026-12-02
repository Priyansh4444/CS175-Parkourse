# Results

Every number here comes from a file in this folder or from a command in the root README. Nothing is averaged across runs unless it says so.

## What is measured

| Claim | Evidence | Result |
| --- | --- | --- |
| Tabular grounded learner lands first jumps from shifted starts (simulator) | `simulator/grounded-maps.jsonl`, `python -m parkour.grounded evaluate` | 100/100, 100/100, 100/100 |
| Same learner lands on the live server | `live/grounded-map-{1,2,3}.jsonl` | 50/50 on each map |
| Per-step baseline on the same starts (simulator) | `simulator/per-step-maps.jsonl`, `per_step_shifted.py` | 27/100, 7/100, 1/100 |
| Rotating, mirroring, or moving a jump changes no simulated outcome | `simulator/inv-*.json` (JS sweep) and `parkour/test_invariance.py` (unit test) | see below |
| Decision time per controller | `bench_decisions.py` | see below |
| Generalization to 65 encyclopedia jumps (trained on generated jumps only) | `simulator/encyclopedia-py.jsonl` | 278 landed out of 1,052 reachable starts (26%) |
| mineflayer-pathfinder on the same first jumps (live) | `pathfinder/` | Map 1 20/20; Maps 2 and 3 found no path |

## Shifting and rotating

Shifting a start by 0.2 blocks changes the problem for the per-step table: 27/100, 7/100 and 1/100, against 40/40 from the exact start. The grounded learner trains on shifted starts, so it does not depend on the exact start.

Rotating, mirroring, or moving a jump leaves the outcome of every routine unchanged. The state is built from the line between the bot and the target center, so a jump at any heading has the same state. Two checks back this up:

- `parkour/test_invariance.py` (unit test, runs in the simulator): 2 jumps × 2 starts × 103 routines, under rotate 90/180/270, mirror, and move. Every ending matches, including the tick.
- `simulator/inv-*.json` (JS sweep): 7 jumps × 3 starts × 825 routines under the same six transforms. All 17,325 comparisons per transform match. This sweep covers 7 jumps, not the 15 I intended: a shell redirect swallowed two of the job lists.

This is simulator evidence. The mirror and rotated layouts have not been run live.

## Decision time

Run `uv run --locked --with numpy python results/bench_decisions.py` on the machine below. Times are the median and 95th percentile of 30,000 calls.

| Controller | Work per decision | Median | p95 |
| --- | --- | ---: | ---: |
| Grounded table | one lookup per jump | 2.8 µs | 3.3 µs |
| Per-step table | one lookup per 2-tick step | 3.4 µs | 3.7 µs |
| Small neural net (5-64-64-825, numpy) | one forward pass | 16.6 µs | 17.5 µs |
| Simulator search until a routine lands | up to 825 routine simulations | 84 ms | 418 ms |

The table lookups are far cheaper than the neural net, and about 30,000× cheaper than the simulator search. The search only runs as a fallback, so the learned policy never pays for it. Machine: Intel Core Ultra 7 255H, 16 threads, Python 3.13.

Caveat: the grounded learner makes one decision per jump, while the per-step table makes one decision per 2 ticks. Compare them per jump, not per call: a jump costs roughly 11 per-step lookups, or one grounded lookup.

## Generalization

Training uses 741 generated jumps that never appear in the encyclopedia.

| Training layouts | Encyclopedia landed / reachable starts |
| --- | --- |
| 220 (earlier run, `tab.ts`) | 292 / 701 (42%) |
| 741 (wide run, `tab.ts`) | 294 / 701 (42%) |
| Packaged Python `train --set grid` | 278 / 1,052 (26%) |

The denominators differ because the earlier runs counted starts differently. The packaged Python evaluator counts every start where some routine can land (the reachable set), and the earlier runs counted only the starts they sampled. The packaged number is the one to use.

Per-jump results and per-difficulty breakdowns are in `simulator/encyclopedia-py.jsonl`. The table has 13,547 states. Jumps that need a bunny-hop are outside the routine set, and 586 starts in the packaged run reached a state the table never visited.

Adding training jumps did not improve generalization. A table cannot interpolate between geometries it has never seen. Closing that gap needs function approximation, not more rows.

## mineflayer-pathfinder

Setup: mineflayer-pathfinder 2.4.5 with the default `allowParkour` and `allowSprinting`, on the live server, from each map's nominal start. The goal is a one-block radius around the target.

- Map 1: planned and landed 20/20.
- Maps 2 and 3: no path in every attempt. The bot does teleport to the start (checked), so the failure is in the plan, not the reset. I have not found the cause, so this is not a planner result I can use for comparison yet.
- Planning time on Map 1, median 1.4 ms. That times one path, not one decision, so it is not comparable to the table rows above.

`pathfinder/pf.mjs` needs `mineflayer-pathfinder@2.4.5`, which the repo does not depend on. Install it in a scratch folder before running `run.py`.

## Not established

- Live results cover only the nominal start and shifts within ±0.2 blocks. Encyclopedia jumps and rotated layouts have not been run live.
- The one live miss on Map 3 (seen once in about 200 live attempts before the final checkpoint) was not reproduced in 50 later attempts.
- Jumps that need a bunny-hop, a midair turn, or ladders are not in the routine set.
- Whole-course results are not claimed here. Full courses still come from demonstration replay.
- The pathfinder comparison covers one planner and one setup. Baritone and other frameworks were not measured.
