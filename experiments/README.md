# Experiments

Each folder is one experiment: the script that ran it, the numbers it produced
(JSON) and its figures. Shared code lives in `parkour/jumpgym/` (the practice
gym, the plans, the Q-table, DQN/PPO, fitted Q-iteration, the search ceiling in
`ceiling.py` and the learner variants in `hill.py`).

Run any script from the repository root, for example:

```sh
uv run --locked --group deep python -m experiments.e08_decisions.gap summary
```

Everything here is from the offline simulator unless a row says live.
**Held-out yardstick:** 150 practice courses (seed 999, used for validation).
**Chain** = jumps landed in a row from each course's start, summed (max 1,199).
Maps 2–3 are test maps and were never used to pick or tune anything.
Rows 1–13 use the first practice mix (each catalogue shape equally likely); row 14 rebalances it and retrains the learners the slides use.

| # | Folder | Question | Answer |
|---|---|---|---|
| 1 | [e01_button_table](e01_button_table) | Can a Q-table that presses buttons every 2 ticks, trained only on practice courses, play the real maps? | Partly. It lands 25/28 Map 1 jumps alone but chains poorly: test streaks 29–80 of 300 (Map 2). Validation stops improving after ~100k runs. |
| 2 | [e02_jump_plans](e02_jump_plans) | Does choosing one "jump plan" per jump beat choosing buttons every 2 ticks? | Yes. Test jumps landed alone rose from 31–43 to 46–48 of 52, and test streaks roughly doubled. |
| 3 | [e03_encyclopedia](e03_encyclopedia) | What does the plan table know, and how long does each jump type take to learn? | Its favourite plan really lands on 36 of 37 landable jump types. Jumps with few working plans (gap 4 flat: 9 of 150) need ~60 tries; easy ones need 2. |
| 4 | [e04_deep_rl_and_ceiling](e04_deep_rl_and_ceiling) | How close is each learner to the best the 150 plans allow? | Search ceiling ≥ 911. Table ~600, DQN 678, PPO 714–748, trees 732. Most of the table's gap is not sharing between rows. Button-level DQN/PPO never landed. |
| 5 | [e05_parallel_table](e05_parallel_table) | Does 20× more practice (14 processes) close the table's gap? | Partly: the table climbs to ~660–680, then stops ~30–50 below DQN. DQN gets there with 20–40× fewer jumps. |
| 6 | [e06_hard_maps](e06_hard_maps) | Can the table's scores build hard courses, and does that beat using DQN? | Table scores mark hard jumps (Spearman 0.69 vs DQN 0.61). Hard courses cut run length by 46–61%. |
| 7 | [e07_aim_near](e07_aim_near) | Does aiming at the near edge of the landing block open up impossible jumps? | 21 of 85 jumps no plan could land become landable. PPO over 300 plans: +11 to +34, not yet clear. |
| 8 | [e08_decisions](e08_decisions) | How fast are decisions, where does the missing 40% go, does a full table suffice, is 2-tick execution OK? | Every learner decides within one tick. Of PPO's 451 missed jumps: ~223 no plan can land, ≤65 unknown, ~163 learner mistakes. A perfect table would land 98.9% of landable states. 2-tick buttons lose 27 jumps. |
| 9 | [e09_geometry_transfer](e09_geometry_transfer) | What carries over to jump shapes a learner never practised? | The table only where a practised shape already filled the same row (3-block gaps 75%), otherwise about a random plan (drops 48% vs 44%, climbs 35% vs 29%). Trees and DQN carry over between practised shapes (89–100%); beyond the practised range (1-block climbs) trees land 64–69%, DQN 72–97%. Controls: 98–100%. Fresh seed 5151 gives the same picture (table 71/47/36%, DQN 100/100/95%). |
| 10 | [e10_learned_lookahead](e10_learned_lookahead) | Can a learned model replace the simulator lookahead? | A little at most: on fresh seed 5151 the learned lookahead scores 846 vs 824 for the same-data trees (+22, inside seed noise); the simulator planners reach 920 and 1,014. Next-jump features alone made trees worse (696 vs 741). |
| 11 | [e08_decisions](e08_decisions) `landable_choices.py` | On jumps some plan can land, how often does each learner pick a landing plan, and why is the table wrong? | Q-table 95.2% (step 1/visits; 93.9% at step 0.1), DQN 95.1%, lookahead 100% by checking. A table with the best plan per row would reach 98.9%. In every table mistake the right plan had already been tried in that row and scored lower (half by < 10 points). |
| 12 | [e06_hard_maps](e06_hard_maps) `hard_maps_lookahead.py`, `few_plans.py` | Do hard courses hurt the 2-jump lookahead too? | No. Table-hard courses: lookahead 79% → 90% (learners −30%, −47%). Courses from the shapes the fewest plans land (6–15 of 150): Q-table 30%, DQN 23%, lookahead 83%. |
| 13 | live (`docs/slides/video/record_la.py`) | Live run of the 2-jump lookahead on all three maps | 28/28, 23/24, 25/28 (76/80), one take each; the 4 misses are jumps no plan lands, exactly as the simulator predicted. |
| 14 | [e12_balanced_mix](e12_balanced_mix) | Was the practice mix fair, and do the results hold on a balanced one? | No: 72% of practice jumps were big drops. Rebalanced (40% same height) and retrained: DQN still ends ~40 above the table (685 vs 647 validation, 723 vs 657 fresh, last copies); on Maps 1–3 they are even (71 vs 70 of 80). |

See the [final report](../docs/report/FinalReport.pdf) for the submitted results,
the [research notes](../docs/research/README.md) for earlier comparisons, and
the [jumpgym README](../parkour/jumpgym/README.md) for the simulator and training setup.
