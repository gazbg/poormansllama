#!/usr/bin/env bash
# Multi-turn agentic run of T-POOL-03: tools/server_mt.py on tools/server-fixtures/agentic-A.json with 3 s of think time and --lm-prefill-prearm auto,
# baseline (arm base-mt, bin-base) and pool (arm pool-mt). One server session per GPU-mutex hold.
# Usage (from the repository root): tools/pool/run-mt.sh OUTDIR ARM [ARM ...]   (session i writes OUTDIR/i-ARM)
set -u
out=$1; shift
i=0
for a in "$@"; do
  i=$((i + 1))
  bin=${NEWBIN:-build/pool/bin-new2}; waive=0
  case $a in base*) bin=build/pool/bin-base; waive=1;; esac
  tag="mt$(basename "$out")-$i-$a"
  tools/pool/arm.sh "$tag" "$bin" "$waive" "tools/server_mt.py run --config build/pool/cfg/cfg-$a.json --out $out/$i-$a --fixture tools/server-fixtures/agentic-A.json --think 3" > /dev/null
  echo "$i-$a exit $?"
  tr -d '\000' < "build/pool/logs/$tag.log" | grep -iE "expectation|FAIL|MISS|PASS|met" | tail -8
done
echo MT DONE
