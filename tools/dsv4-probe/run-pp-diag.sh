#!/usr/bin/env bash
# One stock-path prefill of DeepSeek V4.1 through route-trace with per-layer timing (--layer-times) and Windows performance counters sampled every second
# (disk read rate, page and cache faults, CPU, available memory), so that a slow prefill sweep can be attributed to disk, page faults, CPU or the GPU path.
# usage: run-pp-diag.sh <route-trace dir> <prompts.txt> <out dir> <shard1.gguf> <tag> [extra route-trace args ...]
set -u
RT="$1"; PROMPTS="$2"; OUT="$3"; MODEL="$4"; TAG="$5"; shift 5
unset CUDA_VISIBLE_DEVICES LLAMA_MOE_HYBRID LLAMA_MOE_HYBRID_ROUTE_CHECK LLAMA_MOE_HYBRID_LEAN
mkdir -p "$OUT"
rm -f "$OUT/counters.csv"
typeperf "\\PhysicalDisk(_Total)\\Disk Read Bytes/sec" "\\Memory\\Page Faults/sec" "\\Memory\\Cache Faults/sec" "\\Memory\\Page Reads/sec" \
    "\\Processor(_Total)\\% Processor Time" "\\Memory\\Available MBytes" "\\Memory\\Standby Cache Normal Priority Bytes" \
    -si 1 -sc 3000 -f CSV -o "$(cygpath -w "$OUT/counters.csv")" -y > "$OUT/typeperf.log" 2>&1 &
TP=$!
CMD="\"$RT/route-trace.exe\" -m \"$MODEL\" -p \"$PROMPTS\" -o \"$OUT\" -t 16 -ngl 99 --cmoe --greedy --layer-times $* > \"$OUT/out.txt\" 2>&1"
powershell.exe -NoProfile -File tools/with-gpu-lock.ps1 -Command "$CMD" -VerdictTag "dsv41-ppdiag-$TAG" -AllowUnprovenanced -TimeoutSeconds 3000 > "$OUT/wrap.log" 2>&1
kill "$TP" 2>/dev/null   # only our own sampler (it also ends by itself after -sc samples)
echo "$TAG: $(grep -a Verdict "$OUT/wrap.log" | cut -c1-30) | $(tr -d '\000' < "$OUT/out.txt" | grep -a -E '^\[[a-z0-9_]+\] prefill' | head -1)"
