#!/usr/bin/env bash
# E2 grid: the tier simulation over the long routing traces. usage: run_grid.sh <trace dir> <out file>
set -u
T="$1"; OUT="$2"
S="python -I tools/hybrid-tier/tier_sim.py --traces $T"
: > "$OUT"
run() { echo "$($S "$@" 2>&1 | tail -1)" >> "$OUT"; }
# capacities: V = VRAM slots per layer (35 = 11.8 GB, 47 = 15.9 GB of experts), R = RAM slots per layer (90 ~ 31 GB: today's page cache; 160 ~ 55 GB: the planned tier)
for V in 35 47; do
  run --v $V --r 0   --ram none --mode warm
  for R in 90 160; do
    run --v $V --r $R --ram incl --mode warm
    run --v $V --r $R --ram excl --mode warm
  done
done
# cold starts (each prompt from the initial state) at the planned size
run --v 47 --r 160 --ram incl --mode cold
run --v 47 --r 160 --ram excl --mode cold
# seeding from the prompt (E7), cold, on the two long prompts only and on all
run --v 47 --r 160 --ram excl --mode cold --seed
run --v 47 --r 160 --ram excl --mode cold --seed --seed-fill
run --v 47 --r 160 --ram excl --mode cold --only long_sdd,long_plan
run --v 47 --r 160 --ram excl --mode cold --only long_sdd,long_plan --seed
run --v 47 --r 160 --ram excl --mode cold --only long_sdd,long_plan --seed --seed-fill
cat "$OUT"
