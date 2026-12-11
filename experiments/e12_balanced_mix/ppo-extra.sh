#!/bin/bash
# After ppo.sh: right-plan share on landable jumps and hard courses, with PPO next to the Q-table and DQN.
cd /home/pronsh/School/CS175-Parkourse-merge
R=/home/pronsh/School/parkour-runs/balanced-20261209
U="uv run --locked --group deep python -m"
until grep -q PPO-DONE $R/ppo.out; do sleep 30; done
mkdir -p $R/cppo
$U experiments.e08_decisions.landable_choices $R/cppo/landable-choices.json --table $R/table-17/plans.json --dqn $R/dqn-base-17/step-600k --ppo $R/ppo-17/step-600k > $R/cppo/landable.log 2>&1 &
for s in 17 43; do
  $U experiments.e06_hard_maps.hard_maps --table $R/table-17/plans.json --visits $R/table-17/visits.json --variant count --dqn $R/dqn-base-$s/step-600k --ppo $R/ppo-$s/step-600k --courses 200 --out $R/cppo/hard200-$s.json > $R/cppo/hard200-$s.log 2>&1 &
done
wait
echo PPO-EXTRA-DONE
