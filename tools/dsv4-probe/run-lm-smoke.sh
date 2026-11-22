#!/usr/bin/env bash
# Stock-path against layer-major prefill (T-DV-06) on DeepSeek V4.1 through route-trace, one arm after the other under tools/with-gpu-lock.ps1.
# usage: run-lm-smoke.sh <route-trace dir> <prompts.txt> <out dir> <shard1.gguf> <arm>:<extra args> [...]
#   e.g. "stock:-b 4096 --ub 512"  "lm:-b 4096 --ub 512 --lm-prefill --lm-ubatch 512"
# Prints per arm: the verdict, the prefill line, the first-token top-5 line and the generated text (the .json of the trace dir).
set -u
RT="$1"; PROMPTS="$2"; OUT="$3"; MODEL="$4"; shift 4
# only the GPU mask and the debug route check are cleared: the hybrid / pool / pass variables an arm sets on the command line must reach the binary
# (until 2026-11-22 this line also unset LLAMA_MOE_HYBRID and LLAMA_MOE_HYBRID_LEAN, which silently turned every "hybrid" arm into a stock arm)
unset CUDA_VISIBLE_DEVICES LLAMA_MOE_HYBRID_ROUTE_CHECK
for spec in "$@"; do
    arm="${spec%%:*}"; extra="${spec#*:}"
    mkdir -p "$OUT/$arm"
    echo "arm $arm env: LLAMA_MOE_HYBRID=${LLAMA_MOE_HYBRID:-} LEAN=${LLAMA_MOE_HYBRID_LEAN:-} POOL_MIB=${LLAMA_MOE_HYBRID_POOL_MIB:-} HOST_SLAB=${LLAMA_LM_HOST_SLAB:-}" > "$OUT/$arm/env.txt"
    CMD="\"$RT/route-trace.exe\" -m \"$MODEL\" -p \"$PROMPTS\" -o \"$OUT/$arm\" -t 16 -ngl 99 --cmoe --greedy --no-trace $extra > \"$OUT/$arm/out.txt\" 2>&1"
    powershell.exe -NoProfile -File tools/with-gpu-lock.ps1 -Command "$CMD" -VerdictTag "dsv41-lm-$arm" -AllowUnprovenanced -TimeoutSeconds 3600 > "$OUT/$arm/wrap.log" 2>&1
    echo "== $arm ($extra): $(grep -a Verdict "$OUT/$arm/wrap.log" | cut -c1-30)"
    tr -d '\000' < "$OUT/$arm/out.txt" | grep -a -E '^\[[a-z0-9_]+\] (prefill|first-token)|lm-prefill|GGML_ASSERT|error' | head -12
done
echo "all arms done"
