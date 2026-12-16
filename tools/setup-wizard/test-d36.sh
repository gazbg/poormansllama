#!/bin/bash
# Host-only unit test for SDD D36: Qwen4-35B-A3B in setup.sh (three split builds, rows R10 / R11).
# No GPU, no model, no network: nvidia-smi is replaced by SETUP_WIZARD_GPUS and curl by a stub on the PATH.
# Same shape as test-d30.sh: cut setup.sh at the '# --- main' marker, source the function part, then run the wizard with --dry-run.
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
SETUP="$REPO/setup.sh"
PASS=0; FAIL=0
check() {   # check NAME EXPECTED ACTUAL
    if [ "$2" = "$3" ]; then PASS=$((PASS + 1)); echo "  PASS $1"; else FAIL=$((FAIL + 1)); echo "  FAIL $1 (expected '$2', got '$3')"; fi
}
has() { case "$1" in *"$2"*) echo yes ;; *) echo no ;; esac; }

CUT_AT=$(grep -n '^# --- main' "$SETUP" | head -1 | cut -d: -f1)
[ -n "$CUT_AT" ] || { echo '[FAIL] main marker not found in setup.sh'; exit 1; }
CUT_FILE=$(mktemp)
head -n $((CUT_AT - 1)) "$SETUP" > "$CUT_FILE"
# shellcheck disable=SC1090
source "$CUT_FILE"
rm -f "$CUT_FILE"
set +e
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

H=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main

# model table
pick() { ( mi "$@" >/dev/null 2>&1 || exit 1; echo "${M_KEYS[$MI_IDX]}:${M_QUANTS[$MI_IDX]}" ); }
check 'qwen4 default quant'  'qwen4:q4k_xl' "$(pick qwen4)"
check 'qwen4 q4k_xl'         'qwen4:q4k_xl' "$(pick qwen4 q4k_xl)"
check 'qwen4 iq4_xs'         'qwen4:iq4_xs' "$(pick qwen4 iq4_xs)"
check 'pick 8'               'qwen4:q4k_m'  "$(pick 8)"
check 'pick 10'              'qwen4:iq4_xs' "$(pick 10)"
check 'pick 11'              'qwen4:q8k_xl' "$(pick 11)"
check 'pick 7 unchanged'     'apex35:q5k_m' "$(pick 7)"
check 'no such quant'        ''             "$(pick qwen4 q5k_xl)"
for q in q4k_m:UD-Q4_K_M q4k_xl:UD-Q4_K_XL iq4_xs:UD-IQ4_XS q8k_xl:UD-Q8_K_XL; do
    mi qwen4 "${q%%:*}"; d="${q##*:}"
    check "$d: first file URL"  "$H/$d/Qwen4-35B-A3B-$d-00001-of-00002.gguf" "$(model_url "${M_FILES[$MI_IDX]}")"
    check "$d: second file URL" "$H/$d/Qwen4-35B-A3B-$d-00002-of-00002.gguf" "$(model_url "${M_MORE_FILES[$MI_IDX]}")"
    check "$d: local folder"    "$HOME/models/qwen4/$d" "${M_DIRS[$MI_IDX]}"
done
mi qwen36 q4k_m
check 'one-file model: URL has no folder' 'https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf' "$(model_url "${M_FILES[$MI_IDX]}")"

# missing parts and the download loop (stub curl: writes the URL into the output file and logs it)
mkdir -p "$TMP/bin" "$TMP/m"
cat > "$TMP/bin/curl" <<'EOF'
#!/bin/bash
out=''; url=''
while [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift 2 ;; http*) url="$1"; shift ;; *) shift ;; esac; done
echo "$url" >> "$CURL_LOG"
printf '%s\n' "$url" > "$out"
EOF
chmod +x "$TMP/bin/curl"
export CURL_LOG="$TMP/curl.log"
mi qwen4 q4k_m
F1="${M_FILES[$MI_IDX]}"; F2="${M_MORE_FILES[$MI_IDX]}"
check 'empty folder: both files missing' "$F1 $F2" "$(model_missing "$TMP/m" | tr '\n' ' ' | sed 's/ $//')"
: > "$CURL_LOG"
( PATH="$TMP/bin:$PATH"; download_model "$TMP/m" >/dev/null 2>&1; rc=$?; echo "$rc $LOCAL_FILE" > "$TMP/dl" )
check 'download: rc and the file the server is given' "0 $TMP/m/$F1" "$(cat "$TMP/dl")"
check 'download: two transfers' 2 "$(grep -c . "$CURL_LOG")"
check 'download: both files in place' '' "$(model_missing "$TMP/m")"
rm "$TMP/m/$F2"; : > "$CURL_LOG"
LOCAL_FILE=''; MODEL_FILE_TARGET=''; MODEL_DIR="$TMP/m"; MODEL_FILE=''
resolve_model_file >/dev/null
check 'half a model: it is a download target, not a local file' "/$TMP/m/$F1" "$LOCAL_FILE/$MODEL_FILE_TARGET"
( PATH="$TMP/bin:$PATH"; download_model "$TMP/m" >/dev/null 2>&1 )
check 'half a model: only the missing part is fetched' "$H/UD-Q4_K_M/$F2" "$(cat "$CURL_LOG")"
LOCAL_FILE=''; MODEL_FILE_TARGET=''
resolve_model_file >/dev/null
check 'complete model: used as it is' "$TMP/m/$F1/" "$LOCAL_FILE/$MODEL_FILE_TARGET"
MODEL_DIR=''

# recipes
row() { ( recipe_for "$1" "$3" "$4" "$2" >/dev/null 2>&1 && echo "$R_ID/$R_CLASS_FALLBACK" || echo none ); }
for q in q4k_m q4k_xl iq4_xs; do
    check "qwen4 $q 8g 262k -> R10"    'R10/0' "$(row qwen4 $q 8g 262k)"
    check "qwen4 $q full 262k -> R11"  'R11/0' "$(row qwen4 $q full 262k)"
    check "qwen4 $q 16g 262k -> none"  none    "$(row qwen4 $q 16g 262k)"
    check "qwen4 $q 8g 128k -> none"   none    "$(row qwen4 $q 8g 128k)"
done
check 'qwen4 q8k_xl full 262k -> R11' 'R11/0' "$(row qwen4 q8k_xl full 262k)"
check '8g: the Q8 build (index 10) is not offered' no "$(has " $(offered_indices 8g | tr '\n' ' ')" ' 10 ')"
check 'qwen36 8g still R7' 'R7/0' "$(row qwen36 q4k_m 8g 262k)"
check 'apex35 8g still takes the shared profile' 'R7/1' "$(row apex35 q5k_m 8g 262k)"

# flag completion: Qwen4 rows keep their measured flags, other rows are completed as before
flags() {  # flags MODEL VRAM CARDS CC -> the completed flags
    ( recipe_for "$1" "$2" 262k q4k_m >/dev/null 2>&1; GPU_COUNT=$3; card_count_flags; complete_row_flags "$R_FLAGS" "$R_ENV" "$4" 0 "$R_AS_MEASURED" 2>/dev/null )
}
one=$(flags qwen4 8g 1 6.1); two=$(flags qwen4 8g 2 6.1)
check 'R10: bf16 slab, one and two cards (D38)'     '1 1' "$(printf '%s' "$one" | grep -c -- '--lm-prefill-bf16') $(printf '%s' "$two" | grep -c -- '--lm-prefill-bf16')"
row_flags() { ( recipe_for "$1" 8g "$2" q4k_m >/dev/null 2>&1; printf '%s' "$R_FLAGS" ); }
check 'R3 and R7 (8 GiB): bf16 slab (D38)'      'yes yes' "$(has "$(row_flags qwen38 128k)" '--lm-prefill-bf16') $(has "$(row_flags qwen36 262k)" '--lm-prefill-bf16')"
check 'R10 one card: prearm always'             yes "$(has "$one" '--lm-prefill-ckpt-chunk 24 --lm-prefill-prearm always')"
check 'R10 one card: no pass threshold'         no  "$(has "$one" '--lm-prefill-min')"
check 'R10 two cards: short-turn flags'         yes "$(has "$two" '--lm-prefill-min 400 --lm-prefill-ckpt-chunk 4 --lm-prefill-prearm always')"
check 'R10 two cards: no auto (D44)'               no  "$(has "$two" '--lm-prefill-prearm auto')"
check 'R10, R7: no free-all (D44)'                 no  "$(has "$one$two$(row_flags qwen36 262k)" '--hybrid-moe-prefill-free-all')"
check 'R10: q5_0 K/V (D43)'                        yes "$(has "$one" '-ctk q5_0 -ctv q5_0')"
check 'R10 Pascal: no int8 attention added'     no  "$(has "$one$two" '--lm-prefill-attn-int8')"
check 'R10: warning thresholds added'           yes "$(has "$one" '--hybrid-moe-slow-ms 10000 --hybrid-moe-lean-stall-ms 10000')"
check 'R11: q5_0 KV cache (D42)'                yes "$(has "$(flags qwen4 full 1 8.9)" '-ctk q5_0 -ctv q5_0')"
check 'R11: no prearm added'                    no  "$(has "$(flags qwen4 full 1 8.9)" '--lm-prefill-prearm')"
check 'R7 two cards: unchanged by Qwen4 rule'   yes "$(has "$(flags qwen36 8g 2 6.1)" '--lm-prefill-ckpt-chunk 24')"
check 'R7: D22 still sets prearm always'        yes "$(has "$(flags qwen36 8g 2 6.1)" '--lm-prefill-prearm always')"

# the whole wizard, dry run
export SETUP_WIZARD_GPUS=$'0|NVIDIA GeForce GTX 1070|8192|8150\n1|NVIDIA GeForce GTX 1070|8192|8150'
export SETUP_WIZARD_GPU_CC=6.1
emit() { bash "$SETUP" --dry-run --non-interactive --model qwen4 --context 262k --skip-build --no-start --clone-dir "$REPO" --model-dir "$TMP/dry" "$@" 2>&1; }
E=$(emit --quant iq4_xs --vram 8g --gpus 0,1)
check 'dry run: both files announced'      2   "$(printf '%s\n' "$E" | grep -c 'would fetch .*UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-0000')"
check 'dry run: server gets the first file' yes "$(has "$E" "MODEL=\"$TMP/dry/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf\"")"
check 'dry run: recipe R10'                 yes "$(has "$E" '# Recipe R10 ')"
check 'dry run: sparse attention switch'    yes "$(has "$E" 'export LLAMA_FATTN_PASCAL_SPARSE=1')"
check 'dry run: two instances'              yes "$(has "$E" '--gpu-instances 2')"
check 'dry run: short-turn flags'           yes "$(has "$E" '--lm-prefill-min 400 --lm-prefill-ckpt-chunk 4 --lm-prefill-prearm always')"
check 'dry run: vision on by default'       yes "$(has "$E" '--mmproj "$MMPROJ" --mmproj-on-demand')"
check 'dry run: vision note for Qwen4'      yes "$(has "$E" '# vision on Qwen4 had a short check only')"
E=$(emit --vram 8g --gpus 1 --no-vision)
check 'dry run, one card: default build'    yes "$(has "$E" 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf')"
check 'dry run, one card: --device CUDA1'   yes "$(has "$E" '--device CUDA1')"
check 'dry run, one card: no short flags'   no  "$(has "$E" '--lm-prefill-min')"
E=$(emit --vram full --no-vision)
check 'dry run, large card: recipe R11'     yes "$(has "$E" '# Recipe R11 ')"
E=$(emit --vram 16g); rc=$?
check '16g: refused (exit 3)'               3   "$rc"
check '16g: R10 and R11 listed once each'   '1 1' "$(printf '%s\n' "$E" | grep -c '^    R10 ') $(printf '%s\n' "$E" | grep -c '^    R11 ')"
check '16g: no other model'\''s row'        no  "$(has "$E" 'R7 ')"

echo
if [ "$FAIL" -eq 0 ]; then echo "D36 sh: all $PASS checks passed"; exit 0; else echo "D36 sh: $FAIL of $((PASS + FAIL)) check(s) FAILED"; exit 1; fi
