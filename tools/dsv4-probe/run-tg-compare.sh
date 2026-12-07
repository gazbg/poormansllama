#!/usr/bin/env bash
# TG comparison on DeepSeek V4.1 through route-trace: STOCK (experts in host memory, read by mmap) against the hybrid engine with N VRAM slots per layer.
# usage: run-tg-compare.sh <route-trace dir with the new DLLs> <prompts.txt> <out dir> <shard1.gguf> <arm> [<arm> ...]
#   arm = stock | hyb<N> | hyb<N>l      (hyb8 = LLAMA_MOE_HYBRID=8; a trailing "l" adds LLAMA_MOE_HYBRID_LEAN=1, the lean host leg)
# Every arm runs under tools/with-gpu-lock.ps1, one after the other; the trace files and out.txt of an arm go to <out dir>/<arm>/.
set -u
RT="$1"; PROMPTS="$2"; OUT="$3"; MODEL="$4"; shift 4
unset CUDA_VISIBLE_DEVICES LLAMA_MOE_HYBRID LLAMA_MOE_HYBRID_ROUTE_CHECK LLAMA_MOE_HYBRID_LEAN
for arm in "$@"; do
    mkdir -p "$OUT/$arm"
    unset LLAMA_MOE_HYBRID LLAMA_MOE_HYBRID_LEAN
    if [[ "$arm" == hyb* ]]; then
        n="${arm#hyb}"
        if [[ "$n" == *l ]]; then export LLAMA_MOE_HYBRID_LEAN=1; n="${n%l}"; fi
        export LLAMA_MOE_HYBRID="$n"
    fi
    CMD="\"$RT/route-trace.exe\" -m \"$MODEL\" -p \"$PROMPTS\" -o \"$OUT/$arm\" -t 16 -ngl 99 --cmoe -b 512 --greedy > \"$OUT/$arm/out.txt\" 2>&1"
    powershell.exe -NoProfile -File tools/with-gpu-lock.ps1 -Command "$CMD" -VerdictTag "dsv41-tg-$arm" -AllowUnprovenanced -TimeoutSeconds 2400 > "$OUT/$arm/wrap.log" 2>&1
    echo "$arm: $(grep -a Verdict "$OUT/$arm/wrap.log" | cut -c1-40)"
done
echo "all arms done"
