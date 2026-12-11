#!/usr/bin/env bash
# main's own pipeline: standalone per-jump tables, mixed (moving-start) tables, then chain both sets.
set -u
cd "$(dirname "$0")/.."
for m in 1 2 3; do
  s=$(date +%s)
  .venv/bin/python -m parkour.train --map $m --jump all > logs/train-$m.log 2>&1
  .venv/bin/python -m parkour.momentum --map $m > logs/momentum-$m.log 2>&1
  echo "map $m train+momentum $(( $(date +%s) - s ))s"
  .venv/bin/python -m parkour.chain --map $m --tables standalone 2>/dev/null | tail -1 > logs/chain-standalone-$m.json
  .venv/bin/python -m parkour.chain --map $m --tables mixed 2>/dev/null | tail -1 > logs/chain-mixed-$m.json
  cat logs/chain-*-$m.json
done
