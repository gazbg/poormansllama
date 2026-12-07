#!/bin/bash
# Host-only unit test for SDD D34: every hybrid-MoE profile emits --hybrid-moe-slow-ms 10000 (the 'slow host request' warnings stay out of
# the console); dense profiles are untouched; an explicit value in a row is kept; completing twice adds nothing.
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

# synthetic flags
H='-c 262144 -fa on -np 1 --hybrid-moe -fitt 16 --lm-prefill --lm-prefill-prearm always'
D='-c 128000 -fa on -np 1 -t 16 --lm-prefill-host-layers 0-63 --lm-prefill --lm-prefill-prearm always'
out=$(complete_row_flags "$H" '' '')
check 'hybrid flags gain the parameter'            1 "$(count "$out" '--hybrid-moe-slow-ms 10000')"
check 'it is the value 10000'                      yes "$(case "$out" in *'--hybrid-moe-slow-ms 10000'*) echo yes ;; *) echo no ;; esac)"
out2=$(complete_row_flags "$out" '' '')
check 'completing twice adds no second copy'       1 "$(count "$out2" '--hybrid-moe-slow-ms')"
check 'dense flags are untouched'                  0 "$(count "$(complete_row_flags "$D" '' '')" '--hybrid-moe-slow-ms')"
keep=$(complete_row_flags "$H --hybrid-moe-slow-ms 50" '' '')
check 'an explicit value is kept'                  yes "$(case "$keep" in *'--hybrid-moe-slow-ms 50'*) echo yes ;; *) echo no ;; esac)"
check 'an explicit value gets no second copy'      1 "$(count "$keep" '--hybrid-moe-slow-ms')"
# --hybrid-moe-prefill-ubatch must not be mistaken for --hybrid-moe
only=$(complete_row_flags '-c 1 --hybrid-moe-prefill-ubatch 0 --lm-prefill' '' '')
check 'a flag that only starts with --hybrid-moe does not count' 0 "$(count "$only" '--hybrid-moe-slow-ms')"
last=$(complete_row_flags '-c 1 --lm-prefill --hybrid-moe' '' '')
check '--hybrid-moe as the last token counts'      1 "$(count "$last" '--hybrid-moe-slow-ms 10000')"

# the real rows through the whole completion
row() {  # row MODEL VRAM CTX QUANT -> completed flags of that row
    recipe_exact "$1" "$2" "$3" "$4" >/dev/null 2>&1 || { echo "NO-ROW"; return; }
    complete_row_flags "$R_FLAGS" "$R_ENV" ''
}
check 'R7 (qwen36 8g)'                1 "$(count "$(row qwen36 8g 262k q4k_m)" '--hybrid-moe-slow-ms 10000')"
check 'R1 (qwen38 full, dense)'       0 "$(count "$(row qwen38 full 262k q4k_m)" '--hybrid-moe-slow-ms')"

# the wizard end to end (dry run): the emitted command carries it exactly once
E=$(bash "$SETUP" --dry-run --non-interactive --model qwen36 --quant q5k_xl --vram 8g --context 262k --skip-build --skip-model --no-start --no-vision --clone-dir "$REPO" 2>&1)
check 'wizard dry run: emitted exactly once'  1 "$(count "$(printf '%s\n' "$E" | grep -F '"$EXE"')" '--hybrid-moe-slow-ms 10000')"

echo
if [ "$FAIL" -eq 0 ]; then echo "D34 sh: all $PASS checks passed"; exit 0; else echo "D34 sh: $FAIL of $((PASS + FAIL)) check(s) FAILED"; exit 1; fi
