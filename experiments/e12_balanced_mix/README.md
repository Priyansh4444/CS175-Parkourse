# e12: retrain everything on a balanced jump mix

The first practice courses picked each of the 68 catalogue shapes equally.
49 of those shapes are drops of 2–6 blocks, so same-height jumps were about
11% of practice and same-height 4-block gaps about 4%. `jumps.RISE_SHARE`
now picks the height change first (same height 40%, ±1 block 20% each,
drops of 2–6 blocks 4% each), then any gap. `practice_env(..., mix="uniform")`
rebuilds the first courses.

Every learner on the slides was retrained and rescored on the new mix
(simulator only; seed 999 = validation, seed 5151 = fresh, scored once):

| | Q-table (1.2M runs) | DQN (600k steps) |
|---|---|---|
| Validation plateau, mean of 2 seeds | 647 | 685 (Double + 3-step: 721) |
| Fresh courses, last copy, mean of 2 seeds | 657 | 723 (best copy picked on validation: 729; Double + 3-step: 752) |
| Maps 1 / 2 / 3, seed 17, last copy, restart after a miss | 27 / 21 / 22 | 28 / 21 / 22 |
| Right plan on landable jumps | 94.4% | 95.6% |
| From standing, landable validation jumps | ~98% | ~100% |

The held-out-shape study (e09) was re-run with six groups; see
`transfer.json` and `docs/slides/facts.md`.

`score.py` scores a table on fresh courses and the maps, and reads one row.
The training commands are in `wave-a.sh`,
`transfer-runner.py` and `wave-c.sh`; the e05, e11, e09, e08 and e06
scripts take the new model paths (`--table`, `--dqn`).
