#!/bin/bash
# PPO over the plans on the balanced mix, same checks as the DQN runs; then score fresh courses and maps.
cd /home/pronsh/School/CS175-Parkourse-merge
R=/home/pronsh/School/parkour-runs/balanced-20261209
U="uv run --locked --group deep python -m"
for s in 17 43; do
  $U experiments.e11_dqn_plus.dqn_plus --variant ppo --seed $s --envs 4 --out $R/ppo-$s > $R/ppo-$s.log 2>&1 &
done
wait
$U experiments.e11_dqn_plus.score final $R/c/ppo-final.json $R/ppo-17/step-600k $R/ppo-43/step-600k > $R/c/ppo-final.log 2>&1
echo PPO-DONE
