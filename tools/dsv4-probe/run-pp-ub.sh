#!/usr/bin/env bash
# Stock-path prefill of a long prompt at several ubatch sizes on DeepSeek V4.1 (route-trace --cmoe -ngl 99: attention, dense and shared experts on the GPU, routed banks in host memory read by mmap).
# usage: run-pp-ub.sh <route-trace dir> <prompts.txt> <out dir> <shard1.gguf> <ub> [<ub> ...]
# One run per ubatch under tools/with-gpu-lock.ps1; the prefill line of every run is printed at the end. The prompt's n_predict is small: this measures the prefill.
set -u
RT="$1"; PROMPTS="$2"; OUT="$3"; MODEL="$4"; shift 4
unset CUDA_VISIBLE_DEVICES LLAMA_MOE_HYBRID LLAMA_MOE_HYBRID_ROUTE_CHECK LLAMA_MOE_HYBRID_LEAN
for ub in "$@"; do
    mkdir -p "$OUT/ub$ub"
    CMD="\"$RT/route-trace.exe\" -m \"$MODEL\" -p \"$PROMPTS\" -o \"$OUT/ub$ub\" -t 16 -ngl 99 --cmoe -b $ub --greedy > \"$OUT/ub$ub/out.txt\" 2>&1"
    powershell.exe -NoProfile -File tools/with-gpu-lock.ps1 -Command "$CMD" -VerdictTag "dsv41-ppub-$ub" -AllowUnprovenanced -TimeoutSeconds 3000 > "$OUT/ub$ub/wrap.log" 2>&1
    echo "ub $ub: $(grep -a Verdict "$OUT/ub$ub/wrap.log" | cut -c1-30) | $(tr -d '\000' < "$OUT/ub$ub/out.txt" | grep -a -E '^\[[a-z0-9_]+\] prefill' | head -1)"
done
echo "all ubatch sizes done"
