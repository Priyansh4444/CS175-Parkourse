#!/bin/bash
cd /home/pronsh/School/CS175-Parkourse-merge
R=/home/pronsh/School/parkour-runs/balanced-20261209
U="uv run --locked --group deep python -m"
for s in 17 43; do
  $U experiments.e05_parallel_table.parallel --variant count --seed $s --courses own --runs 1200000 --round 1000 --check-every 100000 --workers 4 --out $R/table-$s > $R/table-$s.log 2>&1 &
  for v in base double-nstep; do
    $U experiments.e11_dqn_plus.dqn_plus --variant $v --seed $s --out $R/dqn-$v-$s > $R/dqn-$v-$s.log 2>&1 &
  done
done
for s in 17 43 71; do
  $U parkour.jumpgym.train --runs 600000 --seed $s --out $R/buttons-$s.json > $R/buttons-$s.log 2>&1 &
done
wait
for s in 17 43 71; do
  $U parkour.jumpgym.plan_learn --runs 60000 --seed $s --out $R/plans-$s.json > $R/plans-$s.log 2>&1 &
done
wait
echo done > $R/wave-a.done
