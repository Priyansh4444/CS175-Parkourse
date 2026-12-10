#!/bin/bash
# e09 with the slides' Q-table: step 1/visits, 1.2M runs, each group held out; then score.
cd /home/pronsh/School/CS175-Parkourse-merge
R=/home/pronsh/School/parkour-runs/balanced-20261209/transfer
M="uv run --locked --group deep python -m experiments.e09_geometry_transfer.transfer"
one() {
  g=$1
  $M table --variant count --group $g --runs 1200000 --out $R/table-count-$g > $R/logs/table-count-$g.log 2>&1 || { echo "FAILED table $g"; return; }
  for s in 999 5151; do
    $M score --learner table-count --path $R/table-count-$g --seed $s --out $R/score-$s/table-count-$g.json >> $R/logs/score-table-count-$g.log 2>&1 || echo "FAILED score $g $s"
  done
  echo "done $g"
}
for g in control flat flat4 gap3 gap4 drop3 up1; do one $g & done
wait
echo ALL-DONE
