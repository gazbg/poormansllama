#!/usr/bin/env bash
# Speed sessions of the unified-expert-pool runs: one server per session, each under the GPU mutex, in the given order (run an A B B A order). Refuses to start a session on battery.
# Usage (from the repository root): tools/pool/run-speed.sh OUTDIR N_PREDICT ARM [ARM ...]   (arm names of tools/pool/mk-configs.py; session i writes OUTDIR/i-ARM;
# CFG=DIR picks another config directory, for another model file)
set -u
out=$1; np=$2; shift 2
P=build/pool/prompts/long.txt
i=0
for a in "$@"; do
  i=$((i + 1))
  ac=$(python -I -c "import importlib.util as u; s=u.spec_from_file_location('r','tools/run-tg-arms.py'); m=u.module_from_spec(s); s.loader.exec_module(m); print(m.power_state())")
  case "$ac" in *"'ac_line': 'mains'"*) ;; *) echo "REFUSING session $i: not on mains power ($ac)"; exit 1 ;; esac
  bin=${NEWBIN:-build/pool/bin-new2}; waive=0
  case $a in base*) bin=build/pool/bin-base; waive=1;; esac
  tag="spd$(basename "$out")-$i-$a"
  tools/pool/arm.sh "$tag" "$bin" "$waive" "tools/pool/bench.py run --config ${CFG:-build/pool/cfg}/cfg-$a.json --out $out/$i-$a --prompt $P:1100 --prompt $P:4096 --prompt $P:24000 --prompt $P:50000 --reps 4 --n-predict $np --extra-arg=--ctx-checkpoints --extra-arg=0" > /dev/null
  rc=$?
  echo "session $i $a exit $rc, power $ac"
  tr -d '\000' < "build/pool/logs/$tag.log" | grep -E "^rep [2-4]" | head -12
done
echo SPEED DONE
