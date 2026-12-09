#!/usr/bin/env bash
# Usage: run_map.sh MAP "WORLD DIR"  -- start a fresh server on that world, record lookahead-2, stop the server.
set -u
L=/home/pronsh/School/parkour-runs/live-lookahead-20261209
M=$1; W=$2
rm -f $L/cmd; mkfifo $L/cmd
cd /home/pronsh/School/CS175-Parkourse-deep
setsid nohup bash -c "exec env MINECRAFT_EULA=true JAVA=$HOME/.local/share/PrismLauncher/java/java-runtime-epsilon/bin/java PARKOURSE_RUN_DIR=$L/server-map$M ./scripts/headless /home/pronsh/School/parkour-runs/downloaded-maps-visible-20261109/map-1/server.jar '$W' < $L/cmd > $L/server-map$M.log 2>&1" >/dev/null 2>&1 < /dev/null &
setsid nohup sleep infinity > $L/cmd 2>/dev/null < /dev/null &
HOLD=$!
for i in $(seq 1 120); do grep -aq "Done (" $L/server-map$M.log 2>/dev/null && break; sleep 1; done
grep -a "Done (" $L/server-map$M.log | head -1
printf 'gamerule fallDamage false\ngamerule fall_damage false\n' > $L/cmd
sleep 2
if [ "$M" = 3 ]; then  # same documented change as parkour/full_course.py: lower landing 21 by one block
  echo "execute in minecraft:overworld run forceload add 16 12" > $L/cmd; sleep 2
  echo "execute if block 16 27 12 minecraft:purple_terracotta if block 17 27 12 minecraft:oak_wall_sign if block 16 26 12 minecraft:air if block 17 26 12 minecraft:air run clone 16 27 12 17 27 12 16 26 12 replace move" > $L/cmd; sleep 1
  echo "execute if block 16 26 12 minecraft:purple_terracotta if block 17 26 12 minecraft:oak_wall_sign if block 16 27 12 minecraft:air if block 17 27 12 minecraft:air run say Parkourse lowered landing 21" > $L/cmd; sleep 1
  echo "forceload remove 16 12" > $L/cmd; sleep 1
  grep -aq "Parkourse lowered landing 21" $L/server-map$M.log || { echo "landing 21 not lowered"; exit 1; }
fi
PYTHONPATH=. uv run --locked --group deep python $L/record_la.py $M /home/pronsh/School/parkour-runs/jumpgym-parallel-20261208/base-own-1.2m/plans.json $L/map$M-la2-live.mp4 > $L/run-map$M.jsonl 2> $L/run-map$M.err
echo "recorder exit $?"
echo stop > $L/cmd
for i in $(seq 1 30); do grep -aq "All dimensions are saved\|Stopping server" $L/server-map$M.log && break; sleep 1; done
sleep 5; kill $HOLD 2>/dev/null
tail -1 $L/run-map$M.jsonl
