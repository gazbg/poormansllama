#!/usr/bin/env bash
# Soaks of the unified-expert-pool plan (T-POOL-02 criterion 4, T-POOL-03 criteria 4 and 5): 160 mixed requests per server session, one session per GPU-mutex hold,
# for every seed the baseline server (bin-base) and the pool server. The same seed gives both arms the same request sequence.
# Usage (from the repository root): tools/pool/run-soaks.sh OUTDIR SEED [SEED ...]   (writes OUTDIR/<seed>-<arm>)
set -u
out=$1; shift
F=tools/server-fixtures/agentic-A.json,tools/server-fixtures/agentic-B.json,tools/server-fixtures/agentic-G.json
for s in "$@"; do
  for a in base-soak pool-soak; do
    bin=${NEWBIN:-build/pool/bin-new2}; waive=0
    case $a in base*) bin=build/pool/bin-base; waive=1;; esac
    tag="soak$(basename "$out")-$s-$a"
    tools/pool/arm.sh "$tag" "$bin" "$waive" "tools/server_soak.py --config build/pool/cfg/cfg-$a.json --out $out/$s-$a --fixtures $F --requests 160 --seed $s --rss-allow-mib 9216" > /dev/null
    echo "seed $s $a exit $?"
    python -I tools/pool/soak-count.py "$out/$s-$a" 2>&1 | tail -1
  done
done
echo SOAKS DONE
