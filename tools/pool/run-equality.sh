#!/usr/bin/env bash
# Greedy 400-token continuations with top-5 logprobs in the deterministic configuration (--hybrid-moe-frozen --hybrid-moe-slots 16), one server per arm, each under the GPU mutex.
# Usage (from the repository root): tools/pool/run-equality.sh OUTDIR [ARM ...]
set -u
out=${1:?output directory}; shift
arms=${@:-base-frozen off-frozen reuse-frozen reuse-frozen-corrupt pool-frozen pool-frozen-corrupt pool-frozen-inplace pool-frozen-inplace-corrupt}
P=build/pool/prompts/long.txt
for a in $arms; do
  bin=build/pool/bin-new; waive=0
  case $a in base*) bin=build/pool/bin-base; waive=1;; esac
  tools/pool/arm.sh "eq-$a" "$bin" "$waive" "tools/server_gen.py run --config build/pool/cfg/cfg-$a.json --out $out/$a --prompt $P:1100 --prompt $P:4096 --prompt $P:24000 --n-predict 400 --extra-arg=--ctx-checkpoints --extra-arg=0"
  tr -d '\000' < "build/pool/logs/eq-$a.log" | grep -E "^long" || true
done
echo EQUALITY DONE
