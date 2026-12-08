# What to try next: a short research survey for jumpgym

Our setup: an offline physics simulator, 7 buttons, +100 for a landing, −100 for a fall, −1 per step. We train only on random practice courses. Tabular Q-learning over 150 jump plans (options) with a "shape row" fallback roughly doubled test-map streaks compared with per-tick Q-learning. Weak spots: chaining jumps together, hard jump types (gap 4 flat: 9 of 150 plans land), and practice courses that don't look like the maps.

## 1. Options and macro-actions

- **Options framework.** An option is a mini-policy with its own start and stop rules, and the Q-learning update works the same over options as over buttons. Sutton, Precup & Singh 1999, https://doi.org/10.1016/S0004-3702(99)00052-1
- **Why macros help.** Macros help in two ways: they explore farther, and reward travels back through fewer decisions. A bad macro set can also slow learning. McGovern & Sutton 1998, https://papersdb.cs.ualberta.ca/~papersdb/view_publication.php?pub_id=476
- **Option-critic.** It learns the options themselves (their policies and stop rules) with gradients, with no hand design. Bacon, Harb & Precup 2017, https://arxiv.org/abs/1609.05140
- **For us:** our plans are hand-made options. That is why the ±100 now lands on one decision instead of about 20. Macros beat primitive actions when the reward is delayed and good behavior is a few recognizable routines, which describes jumping. Option-critic needs a neural network and a lot of data, so it isn't worth it here. Better plans are the cheap improvement. Gap 4 flat has only 9 plans that land, so add finer takeoff points (−0.1, −0.15, 1-tick timing) and more run-up lengths for long gaps. Cost: hours.

## 2. Deep RL (DQN family, PPO, SAC)

- **DQN.** A neural network replaces the Q-table, with a replay buffer and a slowly updated target network. Mnih et al. 2015, https://www.nature.com/articles/nature14236
- **DQN fixes.** Double DQN fixes Q-values that come out too high: https://arxiv.org/abs/1509.06461. Dueling DQN learns separate state and action values: https://arxiv.org/abs/1511.06581. Prioritized replay replays surprising transitions more often: https://arxiv.org/abs/1511.05952. Rainbow combines all of these plus n-step returns: https://arxiv.org/abs/1710.02298
- **PPO.** A stable policy-gradient method that trains on fresh batches of experience. It is usually less sample-efficient than DQN. Schulman et al. 2017, https://arxiv.org/abs/1707.06347
- **SAC for discrete actions.** Christodoulou 2019, https://arxiv.org/abs/1910.07207. It can be unstable, see Zhou et al. 2022, https://arxiv.org/abs/2209.10081
- **Data needs and when tabular wins.** Deep RL needs 10⁵–10⁶ steps even on CartPole-size tasks, and results swing a lot between seeds (Henderson et al. 2018, https://arxiv.org/abs/1709.06560). Tabular methods win when the state is small and low-dimensional, the hand-made boxes match the physics, the simulator is deterministic, and the compute budget is small. All four hold for us.
- **For us:** DQN over the 150 plans, fed the raw `Seen` numbers instead of the rounded row, is a fair test. Its value is that the network can generalize between rows in a smooth way. We already make about 60k–400k plan decisions, which is enough data for DQN. A deep learner on primitive buttons is mostly useful as a baseline for the report.
- **Stable-Baselines3 settings for small discrete tasks** (rl-zoo CartPole values, https://huggingface.co/sb3/dqn-CartPole-v1; check `hyperparams/*.yml` in DLR-RM/rl-baselines3-zoo):
  - **DQN:** `lr=2.3e-3, buffer_size=100_000, learning_starts=1000, batch_size=64, gamma=0.99, train_freq=256, gradient_steps=128, target_update_interval=10, exploration_fraction=0.16, exploration_final_eps=0.04, net_arch=[256,256]`. Use `gamma=0.9` at the plan level to match the table.
  - **PPO:** `n_envs=8, n_steps=32, batch_size=256, n_epochs=20, gamma=0.98, gae_lambda=0.8, lr=1e-3 (linear decay), clip=0.2`. Raise `ent_coef` to about 0.01 when there are 150 actions.
  - Normalize observations (`VecNormalize`).
  - Run at least 3 seeds.

## 3. Curriculum and choosing which levels to practice

- **Curriculum learning.** Showing easy examples first, then hard ones, speeds learning. Bengio et al. 2009, https://dl.acm.org/doi/10.1145/1553374.1553380
- **Teacher-student curriculum (TSCL).** A teacher picks the task where the student's score is changing fastest, or getting worse. It solved a Minecraft maze that uniform sampling could not. Matiisen et al. 2017, https://arxiv.org/abs/1707.00183
- **Prioritized Level Replay (PLR).** It replays generated levels with high learning potential, measured by value error, and improves test performance on Procgen. Jiang, Grefenstette & Rocktäschel 2021, https://arxiv.org/abs/2010.03934
- **POET.** It evolves obstacle courses together with the agents that solve them. Wang et al. 2019, https://arxiv.org/abs/1901.01753
- **Procgen.** Agents overfit to small sets of levels, and more distinct training levels close the gap between training and test. Cobbe et al. 2019/2020, https://arxiv.org/abs/1812.02341, https://arxiv.org/abs/1912.01588
- **Minecraft curriculum.** Learning-progress curricula work in Minecraft, especially combined with an exploration bonus. Kanitscheider et al. 2021, https://arxiv.org/abs/2106.14876
- **For us:** this is the most direct fix for "uniform practice ≠ maps". Treat each jump shape (gap, rise, block sizes) as a "level". Sample it in proportion to its recent miss rate or its TD error, as PLR does, with a floor so that no shape stops being practiced. It uses only practice data, so there is no test leakage. Gap 4 flat currently gets 1 in 68 practice picks and needs about 62 tries before its favorite plan lands. Cost: about 30 lines in the course generator.

## 4. Sparse rewards, shaping, exploration

- **Potential-based shaping.** Adding a bonus F = γΦ(s′) − Φ(s) for any potential function Φ never changes which policy is best. Shaping of any other form can. Ng, Harada & Russell 1999, https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf
- **Count-based exploration.** Give a bonus that falls like 1/√N(s,a) as a state-action pair is tried more often. Bellemare et al. 2016, https://arxiv.org/abs/1606.01868, and Tang et al. 2017, https://arxiv.org/abs/1611.04717. UCB1 is the bandit version of the same idea (Auer et al. 2002, https://doi.org/10.1023/A:1013689704352).
- **For us:**
  - At the plan level, the reward is no longer sparse, so shaping matters only for any per-tick or deep baseline. There, use Φ = −(distance to the landing centre) so the optimal policy stays the same.
  - At the plan level, "try every untried plan, then ε = 0.1" spends a lot of tries on easy shapes. Use UCB over plans instead (Q + c·√(ln N_row / N_row,plan)). It focuses tries on the few plausible plans for hard shapes. Cost: about 20 lines.

## 5. Minecraft, parkour and locomotion

- **Malmo.** The original Minecraft research platform. Johnson et al. 2016, https://www.ijcai.org/Proceedings/16/Papers/643.pdf
- **MineRL.** A dataset of human play and a competition. Guss et al. 2019, https://arxiv.org/abs/1907.13440
- **VPT.** Pretraining on internet videos, then RL fine-tuning, with mouse and keyboard actions. Baker et al. 2022, https://arxiv.org/abs/2206.11795
- **Heess et al. 2017.** Simple rewards plus varied, gradually harder terrain gave rise to running and jumping with PPO. It needed about 10⁸ steps. https://arxiv.org/abs/1707.02286
- **Minecraft parkour itself:** we found no peer-reviewed RL paper. The closest references are the MCPK wiki on jump physics (https://www.mcpk.wiki) and Mineflayer and pathfinder bots, which use scripted movement. Our project fills a real gap.
- **For us:** Heess et al. support "varied practice with a curriculum" over "more of the same". VPT and MineRL work from pixels at very large scale, so neither transfers to our setup. Our state-based simulator is the right choice.

## 6. State abstraction, aliasing and generalization

- **Tile coding.** Several overlapping grids at shifted offsets, averaged together, give smooth generalization while staying linear and cheap. Sutton & Barto 2018, §9.5, http://incompleteideas.net/book/the-book-2nd.html
- **State aggregation.** Merging states is safe only when the merged states share the same Q-values. Coarser merging learns faster but makes worse decisions. Li, Walsh & Littman 2006, https://rbr.cs.umass.edu/aimath06/proceedings/P21.pdf
- **Aliasing.** When different true states look the same, the agent can't tell them apart (a partially observable problem, or POMDP). Fix it with more features or with memory. Whitehead & Ballard 1991; McCallum 1996, https://www.cs.rochester.edu/u/mccallum/ (thesis)
- **Overfitting in RL.** Deep RL agents can memorize their training levels, so they must be judged on held-out levels. Zhang et al. 2018, https://arxiv.org/abs/1804.06893. See also the survey by Kirk et al. 2023, https://arxiv.org/abs/2111.09794
- **For us:**
  - The shape-row fallback is hierarchical aggregation. Its weakness is the all-or-nothing switch: a full row with one lucky try ignores everything its shape row has learned. Blend the two by visit counts instead: Q = (n·Q_full + k·Q_shape)/(n + k).
  - For speed and edge distance, try 2–3 offset tilings in place of one grid.
  - Measure generalization with a held-out generated test set, not only Map 1. Map 1 is the "best of 30 noisy checks", so its scores are optimistic.

## Ranked experiments

1. **Failure-weighted practice sampling (PLR/TSCL over jump shapes).**
   - Hypothesis: giving hard shapes more tries raises their success rate and test streaks.
   - Metric: Maps 2–3 streak sum, mean of seeds 17/43/71, above 120/300 (Map 2) and 76/406 (Map 3). Also the per-shape success rate on gap 4 flat and gap 3 up 1.
2. **Finer plans for hard jumps** (1-tick takeoff offsets, −0.1/−0.15 takeoffs, more run-ups).
   - Hypothesis: more of the 150+ plans land gap 4 flat, so the favorite plan is more robust to different arrivals.
   - Metric: the encyclopedia count for gap 4 flat rises from 9, and Map 2/3 solo rises to at least 47/52.
3. **UCB exploration plus count-blended backoff.**
   - Hypothesis: fewer wasted tries, and fewer full rows that confidently pick a bad plan.
   - Metric: runs needed until gap 4 flat's favorite lands (now about 2,000), and test streaks.
4. **Held-out generated test set and a sweep over the number of practice courses** (Cobbe/Zhang).
   - Hypothesis: the validation noise and the gap between practice and maps can be measured without touching Maps 2–3.
   - Metric: a curve of held-out success against the number of courses, and how well the held-out score predicts the Map 1 ranking.
5. **SB3 DQN over plans with raw `Seen` input** (settings above).
   - Hypothesis: smooth generalization helps arrivals that are rarely seen.
   - Metric: matches or beats the table's test streaks within the same number of practice runs.
6. **SB3 PPO/DQN on primitive buttons with 1-tick steps and potential-based shaping.**
   - Hypothesis: it stays below plan-level tabular, which confirms that macro-actions matter.
   - Metric: test streaks compared with the per-tick table (29–80 on Map 2). A baseline for the report.
