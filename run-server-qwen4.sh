#!/usr/bin/env bash
# run-server-qwen4.sh - Qwen4-35B-A3B on the two GTX 1070 box: one instance per card, one port.
# Flags are recipe R7 of run-server.sh without the vision projector, plus --fattn-head-tile (halves a temporary copy of the K/V cache that grows with the history); measured results and limits:
# docs/plans/qwen4-layer-major.md, section "Two GTX 1070 (Linux)".
# Build: cmake -S third_party/llama.cpp -B build/llama-qwen4 -DGGML_CUDA=ON -DLLAMA_LAYER_STREAMING=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_BUILD_TYPE=Release
#        cmake --build build/llama-qwen4 --target llama-server --parallel 8
# Environment: HOST (default 0.0.0.0, as run-server.sh; set 127.0.0.1 to keep it off the network), PORT (8090),
# GPUS (0,1; one card: GPUS=0), CTX (262144), MODEL, BIN, LLAMA_FATTN_PASCAL_SPARSE (1). Extra arguments go to llama-server.
# The lookup table of the model is read ahead in the background during a prompt (on with --lm-prefill); LLAMA_LM_PLE_PF=0 turns it off.

set -u
set -o pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
EXE="${BIN:-$DIR/build/llama-qwen4/bin}/llama-server"
MODEL="${MODEL:-$HOME/models/qwen4/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8090}"
GPUS="${GPUS:-0,1}"
CTX="${CTX:-262144}"
LOG="$DIR/build/llama-qwen4/server-qwen4.log"
# max new tokens per response (-n) for a request that sets no max_tokens of its own
MAX_TOKENS=65000
# reasoning budget (--reasoning-budget) for a request that sets no reasoning_budget_tokens of its own
REASONING_BUDGET=12000

[ -x "$EXE" ] || { echo "no server binary at $EXE (see the build lines at the top of this script)" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "no model at $MODEL" >&2; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$GPUS"
# attention reads only the keys Qwen4 selected instead of scanning the whole history (cards without tensor cores); 0 turns it off
export LLAMA_FATTN_PASCAL_SPARSE="${LLAMA_FATTN_PASCAL_SPARSE:-1}"

INSTANCES=()
# short turns. Two cards: the pass starts at 400 new tokens (the ordinary path is slower from about there), the tail batch behind the last context
# checkpoint is 4 tokens (24 tokens cost about 0.7 s more on this CPU). The pass is prepared after every request; experts on the card are kept.
# One card keeps the earlier values: the others were not measured there.
SHORT=(--lm-prefill-ckpt-chunk 24 --lm-prefill-prearm always)
case "$GPUS" in *,*)
    INSTANCES=(--gpu-instances 2)
    SHORT=(--lm-prefill-min 400 --lm-prefill-ckpt-chunk 4 --lm-prefill-prearm always) ;;
esac

mkdir -p "$(dirname "$LOG")"
"$EXE" -m "$MODEL" --host "$HOST" --port "$PORT" -n "$MAX_TOKENS" --reasoning-budget "$REASONING_BUDGET" -c "$CTX" -ctk q5_0 -ctv q5_0 -fa on -np 1 \
    --hybrid-moe --hybrid-moe-pool -fitt 16 --hybrid-moe-prefill-ubatch 0 --hybrid-moe-slow-ms 10000 --hybrid-moe-lean-stall-ms 10000 \
    --lm-prefill --lm-prefill-ubatch 2048 --lm-prefill-slots 2 --lm-prefill-segment 16384 --lm-prefill-bf16 --lm-prefill-free-sched "${SHORT[@]}" \
    --fattn-head-tile -b 32768 -ub 512 -lv 4 "${INSTANCES[@]}" "$@" 2>&1 | tee "$LOG"
