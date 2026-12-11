#!/bin/bash
# After wave A and the transfer runner: score and read everything the slides use.
cd /home/pronsh/School/CS175-Parkourse-merge
R=/home/pronsh/School/parkour-runs/balanced-20261209
U="uv run --locked --group deep python -m"
until [ -f $R/wave-a.done ]; do sleep 60; done
mkdir -p $R/c
$U experiments.e11_dqn_plus.score summary $R > $R/c/dqn-summary.json 2> $R/c/dqn-summary.err
best() { python3 -c "import json,sys;c=json.load(open('$R/dqn-$1/curve.json'));b=max(c,key=lambda x:x['chain']);print('$R/dqn-$1/step-%dk'%(b['steps']//1000))"; }
MAIN=$(best base-17)
echo "$MAIN" > $R/c/main-dqn.txt
$U experiments.e11_dqn_plus.score final $R/c/dqn-final.json $(best base-17) $(best base-43) $(best double-nstep-17) $(best double-nstep-43) > $R/c/dqn-final.log 2>&1 &
for s in 17 43; do $U experiments.e12_balanced_mix.score table $R/c/table-$s.json $R/table-$s > $R/c/table-$s.log 2>&1 & done
$U experiments.e12_balanced_mix.score row $R/c/qrow.json $R/table-17 1,6,0,1,1,1,0,0 > $R/c/qrow.log 2>&1
$U experiments.e08_decisions.landable_choices $R/c/landable-choices.json --table $R/table-17/plans.json --dqn $MAIN > $R/c/landable.log 2>&1 &
$U experiments.e06_hard_maps.hard_maps --table $R/table-17/plans.json --visits $R/table-17/visits.json --variant count --dqn $MAIN --out $R/c/hard-maps.json > $R/c/hard.log 2>&1 &
for p in 0 1 2 3; do $U experiments.e08_decisions.aliasing collect --table $R/table-17/plans.json --table-only --part $p --parts 4 --out $R/c/alias-$p.json > $R/c/alias-$p.log 2>&1 & done
uv run --locked python -m experiments.e01_button_table.streaks $R/c/button-streaks.json $R/buttons-17.json $R/buttons-43.json $R/buttons-71.json > $R/c/button-streaks.log 2>&1 &
for s in 17 43 71; do uv run --locked python -m parkour.jumpgym.plan_learn --test $R/plans-$s.json > $R/c/plans-test-$s.log 2>&1 & done
wait
$U experiments.e08_decisions.aliasing summary --files $R/c/alias-*.json --out $R/c/aliasing.json > $R/c/alias-summary.log 2>&1
echo done > $R/c/wave-c.done
