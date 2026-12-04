#!/usr/bin/env bash
# Resize checks of the unified-expert-pool plan: T-POOL-01 criterion 5 (no cache resize inside a pass under LLAMA_HYBRID_SLACK_MIB=0, arm reuse-slack) and
# T-POOL-02 criterion 2 (resize verify under forced shrink and regrow, arm pool-verify). Each arm is one server session under the GPU mutex.
# Usage (from the repository root): tools/pool/run-verify.sh OUTDIR ARM [ARM ...]   (CFG=DIR picks another config directory, for another model file)
set -u
out=$1; shift
P=build/pool/prompts/long.txt
cfg=${CFG:-build/pool/cfg}
for a in "$@"; do
  tag="ver$(basename "$out")-$a"
  tools/pool/arm.sh "$tag" ${NEWBIN:-build/pool/bin-new2} 0 "tools/pool/bench.py run --config $cfg/cfg-$a.json --out $out/$a --prompt $P:1100 --prompt $P:4096 --prompt $P:24000 --prompt $P:50000 --reps 3 --n-predict 64 --extra-arg=--ctx-checkpoints --extra-arg=0" > /dev/null
  echo "$a exit $?"
  tr -d '\000' < "build/pool/logs/$tag.log" | grep -E "^rep " | tail -4
done
echo VERIFY DONE
