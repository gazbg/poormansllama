#!/bin/bash
# Host-only unit test for SDD D35: every hybrid-MoE profile passes --hybrid-moe-lean-stall-ms 10000 (the 'lean request' warnings
# of the lean host leg stay out of the console; a separate flag from --hybrid-moe-slow-ms, D34). Dense profiles are untouched,
# an explicit value in a row is kept, completing twice adds nothing, and the R5-R7 rows no longer carry the old environment variable.
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SETUP="$REPO/setup.sh"
PASS=0; FAIL=0
check() {   # check NAME EXPECTED ACTUAL
    if [ "$2" = "$3" ]; then PASS=$((PASS + 1)); echo "  PASS $1"; else FAIL=$((FAIL + 1)); echo "  FAIL $1 (expected '$2', got '$3')"; fi
}
count() {   # count TEXT PATTERN -> number of occurrences
    printf '%s\n' "$1" | grep -o -- "$2" | wc -l | tr -d ' '
}

CUT_AT=$(grep -n '^# --- main' "$SETUP" | head -1 | cut -d: -f1)
[ -n "$CUT_AT" ] || { echo '[FAIL] main marker not found in setup.sh'; exit 1; }
CUT_FILE=$(mktemp)
head -n $((CUT_AT - 1)) "$SETUP" > "$CUT_FILE"
# shellcheck disable=SC1090
source "$CUT_FILE"
rm -f "$CUT_FILE"
set +e

LEAN='--hybrid-moe-lean-stall-ms 10000'
H='-c 262144 -fa on -np 1 --hybrid-moe -fitt 16 --lm-prefill --lm-prefill-prearm always'
D='-c 128000 -fa on -np 1 -t 16 --lm-prefill-host-layers 0-63 --lm-prefill --lm-prefill-prearm always'

# synthetic flags
out=$(complete_row_flags "$H" '' '')
check 'hybrid flags gain the lean flag'                  1 "$(count "$out" "$LEAN")"
check 'the slow-ms flag of D34 is still there'           1 "$(count "$out" '--hybrid-moe-slow-ms 10000')"
out2=$(complete_row_flags "$out" '' '')
check 'completing twice adds no second lean flag'        1 "$(count "$out2" '--hybrid-moe-lean-stall-ms')"
keep=$(complete_row_flags "$H --hybrid-moe-lean-stall-ms 3" '' '')
check 'an explicit lean value is kept'                   1 "$(count "$keep" '--hybrid-moe-lean-stall-ms 3')"
check 'an explicit lean value gets no 10000 copy'        0 "$(count "$keep" '--hybrid-moe-lean-stall-ms 10000')"
check 'dense flags are untouched'                        0 "$(count "$(complete_row_flags "$D" '' '')" '--hybrid-moe-lean-stall-ms')"
only=$(complete_row_flags '-c 1 --hybrid-moe-prefill-ubatch 0 --lm-prefill' '' '')
check 'a flag that only starts with --hybrid-moe does not count' 0 "$(count "$only" '--hybrid-moe-lean-stall-ms')"
last=$(complete_row_flags '-c 1 --lm-prefill --hybrid-moe' '' '')
check '--hybrid-moe as the last token counts'            1 "$(count "$last" "$LEAN")"

# the real rows through the whole completion
row() {  # row MODEL VRAM CTX QUANT -> completed flags of that row
    recipe_exact "$1" "$2" "$3" "$4" >/dev/null 2>&1 || { echo "NO-ROW"; return; }
    complete_row_flags "$R_FLAGS" "$R_ENV" ''
}
check 'R4 (flint full 262k)'                 1 "$(count "$(row flint full 262k q5k_xl)" "$LEAN")"
check 'R5 (qwen36 full 262k q8k_xl)'         1 "$(count "$(row qwen36 full 262k q8k_xl)" "$LEAN")"
check 'R6 (qwen36 16g 262k q8k_xl)'          1 "$(count "$(row qwen36 16g 262k q8k_xl)" "$LEAN")"
check 'R7 (qwen36 8g 262k q4k_m)'            1 "$(count "$(row qwen36 8g 262k q4k_m)" "$LEAN")"
check 'R8 (qwen36 16g 262k q4k_m)'           1 "$(count "$(row qwen36 16g 262k q4k_m)" "$LEAN")"
check 'R9 (apex35 full 262k q5k_m)'          1 "$(count "$(row apex35 full 262k q5k_m)" "$LEAN")"
check 'R1 (qwen38 full, dense)'              0 "$(count "$(row qwen38 full 262k q4k_m)" '--hybrid-moe-lean-stall-ms')"

# the old environment variable is gone from the hybrid rows (the flag replaces it)
recipe_exact qwen36 8g 262k q4k_m >/dev/null 2>&1
check 'R7 row env: no LLAMA_MOE_HYBRID_LEAN_STALL_US'    0 "$(count "$R_ENV" 'LLAMA_MOE_HYBRID_LEAN_STALL_US')"
recipe_exact qwen36 full 262k q8k_xl >/dev/null 2>&1
check 'R5 row env: no LLAMA_MOE_HYBRID_LEAN_STALL_US'    0 "$(count "$R_ENV" 'LLAMA_MOE_HYBRID_LEAN_STALL_US')"

# the wizard end to end (dry run): the emitted command carries the flag exactly once
E=$(bash "$SETUP" --dry-run --non-interactive --model qwen36 --quant q5k_xl --vram 8g --context 262k --skip-build --skip-model --no-start --no-vision --clone-dir "$REPO" 2>&1)
check 'wizard dry run (R7): the lean flag once'  1 "$(count "$(printf '%s\n' "$E" | grep -F '"$EXE"')" "$LEAN")"

echo
if [ "$FAIL" -eq 0 ]; then echo "D35 sh: all $PASS checks passed"; exit 0; else echo "D35 sh: $FAIL of $((PASS + FAIL)) check(s) FAILED"; exit 1; fi
