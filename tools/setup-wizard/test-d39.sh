#!/bin/bash
# Host-only unit test for SDD D39: every hybrid-MoE profile passes --hybrid-moe-pool (the VRAM expert cache is one pool of expert units).
# Dense profiles are untouched, an explicit occurrence in a row is kept, completing twice adds nothing, and the rows that are kept as
# measured (R10, R11) get the flag too.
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

POOL='--hybrid-moe-pool'
H='-c 262144 -fa on -np 1 --hybrid-moe -fitt 16 --lm-prefill --lm-prefill-prearm always'
D='-c 128000 -fa on -np 1 -t 16 --lm-prefill-host-layers 0-63 --lm-prefill --lm-prefill-prearm always'

# synthetic flags
out=$(complete_row_flags "$H" '' '')
check 'hybrid flags gain the pool flag'                  1 "$(count "$out" "$POOL")"
check 'the flags of D34 and D35 are still there'         2 "$(count "$out" '-ms 10000')"
out2=$(complete_row_flags "$out" '' '')
check 'completing twice adds no second pool flag'        1 "$(count "$out2" "$POOL")"
keep=$(complete_row_flags "$H --hybrid-moe-pool" '' '')
check 'an explicit pool flag is kept, once'              1 "$(count "$keep" "$POOL")"
check 'dense flags are untouched'                        0 "$(count "$(complete_row_flags "$D" '' '')" "$POOL")"
only=$(complete_row_flags '-c 1 --hybrid-moe-prefill-ubatch 0 --lm-prefill' '' '')
check 'a flag that only starts with --hybrid-moe does not count' 0 "$(count "$only" "$POOL")"
last=$(complete_row_flags '-c 1 --lm-prefill --hybrid-moe' '' '')
check '--hybrid-moe as the last token counts'            1 "$(count "$last" "$POOL")"
meas=$(complete_row_flags "$H" '' '' 0 1)
check 'a row kept as measured gets the pool flag too'    1 "$(count "$meas" "$POOL")"
check 'the pool flag does not hide the prearm flag'      1 "$(count "$out" '--lm-prefill-prearm always')"

# the real rows through the whole completion
row() {  # row MODEL VRAM CTX QUANT -> completed flags of that row
    recipe_exact "$1" "$2" "$3" "$4" >/dev/null 2>&1 || { echo "NO-ROW"; return; }
    complete_row_flags "$R_FLAGS" "$R_ENV" '' 0 "$R_AS_MEASURED"
}
check 'R4 (flint full 262k)'                 1 "$(count "$(row flint full 262k q5k_xl)" "$POOL")"
check 'R5 (qwen36 full 262k q8k_xl)'         1 "$(count "$(row qwen36 full 262k q8k_xl)" "$POOL")"
check 'R6 (qwen36 16g 262k q8k_xl)'          1 "$(count "$(row qwen36 16g 262k q8k_xl)" "$POOL")"
check 'R7 (qwen36 8g 262k q4k_m)'            1 "$(count "$(row qwen36 8g 262k q4k_m)" "$POOL")"
check 'R8 (qwen36 16g 262k q4k_m)'           1 "$(count "$(row qwen36 16g 262k q4k_m)" "$POOL")"
check 'R9 (apex35 full 262k q5k_m)'          1 "$(count "$(row apex35 full 262k q5k_m)" "$POOL")"
check 'R10 (qwen4 8g 262k q4k_m)'            1 "$(count "$(row qwen4 8g 262k q4k_m)" "$POOL")"
check 'R11 (qwen4 full 262k q4k_m)'          1 "$(count "$(row qwen4 full 262k q4k_m)" "$POOL")"
check 'R1 (qwen38 full, dense)'              0 "$(count "$(row qwen38 full 262k q4k_m)" "$POOL")"
check 'R3 (qwen38 8g, dense)'                0 "$(count "$(row qwen38 8g 128k q4k_m)" "$POOL")"

# no row carries the flag itself: the wizard adds it, so a row cannot get it twice
for spec in 'flint full 262k q5k_xl' 'qwen36 full 262k q8k_xl' 'qwen36 8g 262k q4k_m' 'apex35 full 262k q5k_m' 'qwen4 8g 262k q4k_m' 'qwen4 full 262k q4k_m'; do
    set -- $spec
    recipe_exact "$1" "$2" "$3" "$4" >/dev/null 2>&1
    check "row $1 $2 has no pool flag of its own" 0 "$(count "$R_FLAGS" "$POOL")"
done

# the wizard end to end (dry run): the emitted command carries the flag exactly once, and the script says why
E=$(bash "$SETUP" --dry-run --non-interactive --model qwen36 --quant q4k_m --vram 8g --context 262k --skip-build --skip-model --no-start --no-vision --clone-dir "$REPO" 2>&1)
check 'wizard dry run (R7): the pool flag once'          1 "$(count "$(printf '%s\n' "$E" | grep -F '"$EXE"')" "$POOL")"
check 'wizard dry run (R7): the script explains it'      1 "$(count "$E" 'was added by the wizard (SDD D39)')"
E=$(bash "$SETUP" --dry-run --non-interactive --model qwen4 --quant q4k_m --vram 8g --context 262k --skip-build --skip-model --no-start --no-vision --clone-dir "$REPO" 2>&1)
check 'wizard dry run (R10): the pool flag once'         1 "$(count "$(printf '%s\n' "$E" | grep -F '"$EXE"')" "$POOL")"
E=$(bash "$SETUP" --dry-run --non-interactive --model qwen38 --quant q4k_m --vram full --context 262k --skip-build --skip-model --no-start --no-vision --clone-dir "$REPO" 2>&1)
check 'wizard dry run (R1 dense): no pool flag'          0 "$(count "$E" "$POOL")"

echo
if [ "$FAIL" -eq 0 ]; then echo "D39 sh: all $PASS checks passed"; exit 0; else echo "D39 sh: $FAIL of $((PASS + FAIL)) check(s) FAILED"; exit 1; fi
