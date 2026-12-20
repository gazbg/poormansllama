#!/usr/bin/env bash
# ============================================================================
# setup.sh - poormansllama setup wizard (Linux)
#
# Purpose: check the environment (git, cmake, CUDA toolkit, gcc, NVIDIA GPU),
# auto-install missing toolchain pieces via apt (y/n confirmed), clone the
# repo if not already inside a checkout, then ask ALL settings up front
# (model, quant, local path, VRAM target, context; SDD D20) - the unmeasured-
# combo refusal (exit 3) happens BEFORE any build or download. The build
# (llama-server with GGML_CUDA=ON, LLAMA_LAYER_STREAMING=ON) and the model
# download (Hugging Face, resume-capable) then run IN PARALLEL with one
# combined status line, fail-fast. One of the MEASURED recipe rows
# (R1-R11) is emitted as a ready-to-run run-server.sh in the repo root.
# Optionally starts the server.
#
# Mirror of setup.ps1 (Windows). Design: docs/setup-wizard-sdd.md
# Plan + acceptance: docs/plans/setup-wizard-plan.md
#
# Safety: downloads only from huggingface.co; no driver install (a missing
# GPU/driver is fatal with manual guidance); auto-install only behind y/n and
# only via the apt packages in the SDD. The HF token, if given, is never
# printed and never written to any file.
#
# Exit codes: 0 ok / 1 usage / 2 environment / 3 no measured recipe /
# 4 build failure / 5 model download failure / 6 user abort
#
# Test hook (documented, mirrors LLAMA_LM_PEER_FAIL):
#   SETUP_WIZARD_FORCE_MISSING='cmake,git' makes named tools report missing
#   so the install path is testable; it only affects the report, never the
#   install.
# ============================================================================
set -u

# --- options ---------------------------------------------------------------
MODEL=''
VRAM=''
CONTEXT=''
PORT=''   # empty = ask (default 8090); an explicit --port suppresses the question (D22)
BIND=''
DEVICE=''     # CUDA index for device-pinned rows R5/R7; empty = auto (SDD D17)
GPUS=''       # --gpus LIST: the cards to run on (0,1 or all); two or more = --gpu-instances (SDD D30)
GPU_SEL=''    # the chosen cards, comma list; empty = the automatic single-card pick
GPU_COUNT=1
QUANT=''      # q4k_m|q5k_xl|q8k_xl|q5k_m|q4k_xl|iq4_xs (SDD D19, D23, D36); empty = the model's default
MODEL_FILE=''
MODEL_DIR=''
CLONE_DIR=''   # empty = in-repo detection / default path (see invoke_clone)
BRANCH='claude/flint-support'
REPO_URL='https://github.com/gazbg/poormansllama.git'
CUDA_ARCH=''
FULL_CLONE=0
FULL_BUILD=0
SKIP_BUILD=0
SKIP_MODEL=0
SKIP_DOWNLOAD=0
NO_START=0
DRY_RUN=0
NI=0
YES_INSTALL=0
HF_TOKEN="${HF_TOKEN:-}"
MAX_DL_MIB=0
# VOD-6 / SDD D27 (docs/plans/vision-on-demand-plan.md): vision support. The projector comes from the model's own
# Hugging Face repo (M_MMPROJ_REPOS names another repo when the model's own publishes none); the emitted command
# gets --mmproj "$MMPROJ" --mmproj-on-demand.
NO_VISION=0
MMPROJ_FILE=''   # --mmproj-file: a local projector (implies vision)
VISION=0         # set by the settings phase
MMPROJ_PATH=''
# D20 state: set by resolve_model_file (settings phase), consumed by the
# parallel phase. Initialized so set -u is happy on every path.
LOCAL_FILE=''
MODEL_FILE_TARGET=''
BUILD_PID=''

usage() {
    cat <<'EOF'
usage: setup.sh [options]
  --model qwen38|qwen36|flint|apex35|qwen4   model to use (asked if omitted)
  --quant NAME                  quant build (qwen38/qwen36: q4k_m q5k_xl q8k_xl; flint: q5k_xl; apex35: q5k_m; qwen4: q4k_m q4k_xl iq4_xs q8k_xl; default: the row's own)
  --vram full|16g|8g            VRAM target (asked first if omitted; 8g offers no Q8 build)
  --context 262k|128k           context size (asked if omitted)
  --port N                      server port (default 8090, asked if omitted; D22)
  --host ADDR                   bind address (default: the recipe row's own)
  --device N                    CUDA index for device-pinned rows R5/R7 (default: auto)
  --gpus LIST                   cards to run on, e.g. 0,1 or all (8g profiles R7 and R10: two or more cards = one llama-server process with one model context per card, --gpu-instances; asked when the machine has several cards)
  --model-file PATH             explicit local GGUF (still needs --model)
  --mmproj-file PATH            local multimodal projector GGUF (implies vision)
  --no-vision                   no vision support (no projector download, no --mmproj flags)
  --model-dir DIR               where to look for / download the model
  --clone-dir DIR               clone target (default ~/poormansllama)
  --branch B                    clone branch (default claude/flint-support)
  --repo-url U                  clone URL (default the GitHub repo)
  --cuda-arch N                 CUDA arch (default: detected from nvidia-smi)
  --full-clone                  clone full history instead of --depth 1
  --full-build                  rebuild even if the binary is newer than sources
  --skip-build                  emit build commands only
  --skip-model                  skip model lookup/download (recipe still checked)
  --skip-download               refuse to download (fail if no local model)
  --no-start                    do not ask to start the server at the end
  --dry-run                     no writes, no installs, no downloads
  --non-interactive             never ask; defaults apply
  --yes-install                 allow the apt install in non-interactive mode
  --hf-token TOK                Hugging Face token (env HF_TOKEN also honored)
  --max-download-mib N          test hook: stop the transfer at N MiB
  -h, --help                    this text
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --quant) QUANT="$2"; shift 2 ;;
        --vram) VRAM="$2"; shift 2 ;;
        --context) CONTEXT="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --host) BIND="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --gpus) GPUS="$2"; shift 2 ;;
        --model-file) MODEL_FILE="$2"; shift 2 ;;
        --mmproj-file) MMPROJ_FILE="$2"; shift 2 ;;
        --no-vision) NO_VISION=1; shift ;;
        --model-dir) MODEL_DIR="$2"; shift 2 ;;
        --clone-dir) CLONE_DIR="$2"; shift 2 ;;
        --branch) BRANCH="$2"; shift 2 ;;
        --repo-url) REPO_URL="$2"; shift 2 ;;
        --cuda-arch) CUDA_ARCH="$2"; shift 2 ;;
        --full-clone) FULL_CLONE=1; shift ;;
        --full-build) FULL_BUILD=1; shift ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --skip-model) SKIP_MODEL=1; shift ;;
        --skip-download) SKIP_DOWNLOAD=1; shift ;;
        --no-start) NO_START=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --non-interactive) NI=1; shift ;;
        --yes-install) YES_INSTALL=1; shift ;;
        --hf-token) HF_TOKEN="$2"; shift 2 ;;
        --max-download-mib) MAX_DL_MIB="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

trap 'echo; echo "[abort] interrupted" >&2; exit 6' INT

# --- small helpers ----------------------------------------------------------
step() { printf '\n== %s ==\n' "$1"; }
say()  { printf '  %s\n' "$1"; }
ok()   { printf '  [ok]   %s\n' "$1"; }
warn() { printf '  [warn] %s\n' "$1"; }
fail() { printf '  [FAIL] %s\n' "$1" >&2; exit "${2:-1}"; }

force_missing() {  # force_missing NAME -> 0 if the hook forces NAME missing
    [ -n "${SETUP_WIZARD_FORCE_MISSING:-}" ] || return 1
    case ",${SETUP_WIZARD_FORCE_MISSING}," in
        *,$(echo "$1" | tr '[:upper:]' '[:lower:]'),*) return 0 ;;
        *) return 1 ;;
    esac
}

# confirm PROMPT [default y|n] -> returns 0/1
confirm() {
    local prompt="$1" def="${2:-y}" a
    if [ "$NI" = 1 ]; then
        [ "$def" = "y" ]
        return $?
    fi
    printf '  %s [%s] ' "$prompt" "$([ "$def" = "y" ] && echo Y/n || echo y/N)"     # the capital is what Enter means
    read -r a || a=""
    a="${a:-$def}"
    case "$a" in y|Y|yes|YES|'') return 0 ;; *) return 1 ;; esac
}

# ask_choice "Question" DEFAULT KEY1 KEY2 ... -> echoes the chosen key.
# The menu prints go to stderr (>&2) so a $(...) call captures ONLY the final
# selection echoed to stdout; on stdout the user would never see the menu
# (PR #16 fix, preserved). The explicit DEFAULT (SDD D19) fixes the old first-key
# default, which made the model menu's interactive default qwen38 while the
# non-interactive default was qwen36 - the two disagreed.
ask_choice() {
    local q="$1" def="$2"; shift 2
    local keys=("$@") local i a dno=1
    if [ "$NI" = 1 ]; then echo "$def"; return; fi
    for i in "${!keys[@]}"; do
        printf '    %d) %s%s\n' "$((i+1))" "${keys[$i]}" "$( [ "${keys[$i]}" = "$def" ] && echo ' (default)' )" >&2
        [ "${keys[$i]}" = "$def" ] && dno=$((i+1))
    done
    while :; do
        printf '  %s (1-%d, default %d) ' "$q" "${#keys[@]}" "$dno" >&2
        read -r a || a=""
        a="${a:-$dno}"   # empty/EOF returns the marked default (a key NAME would not match the case patterns)
        if [[ "$a" =~ ^[0-9]+$ ]] && [ "$a" -ge 1 ] && [ "$a" -le "${#keys[@]}" ]; then
            echo "${keys[$((a-1))]}"; return
        fi
        for k in "${keys[@]}"; do
            [ "$a" = "$k" ] && { echo "$k"; return; }
        done
        printf '  (choose a number or one of: %s)\n' "${keys[*]}" >&2
    done
}

# --- model table (SDD 4.5; links verified 2026-11-04, Q5_K_XL 2026-11-05) ----
# SDD D19: flat over (model, quant); the Default entries are the files the
# recipe rows were measured on. MI_IDX indexes this flat list.
# SDD D23 (2026-11-09): entry 7 is Apex-35B-V1.0 Q5_K_M (qwen35moe, 1 MTP layer); its size and the
# resolve-endpoint Content-Length were checked against the Hugging Face API (25,347,532,640 bytes).
# The Q6_K_L build was entry 8 and was removed on 2026-11-09.
# SDD D36 (2026-12-08): entries 8-10 (and 11, the Q8_K_XL build of 2026-12-11) are Qwen4-35B-A3B (qwen4exp). Each build is two files in a folder of its repo;
# M_FILES holds the first (the one the server is given), M_MORE_FILES the rest, M_HF_DIRS the folder. Sizes read from
# the Hugging Face tree API on 2026-12-08 (the second file is the same in the three builds).
M_KEYS=(qwen38 qwen36 flint qwen38 qwen36 qwen36 apex35 qwen4 qwen4 qwen4 qwen4)
M_QUANTS=(q4k_m q4k_m q5k_xl q5k_xl q5k_xl q8k_xl q5k_m q4k_m q4k_xl iq4_xs q8k_xl)
M_REPOS=('unsloth/Qwen3.8-27B-GGUF' 'unsloth/Qwen3.6-35B-A3B-GGUF' 'unsloth/flint-GGUF' 'unsloth/Qwen3.8-27B-GGUF' 'unsloth/Qwen3.6-35B-A3B-GGUF' 'unsloth/Qwen3.6-35B-A3B-MTP-GGUF' 'Apexintelligence-AI/Apex-35B-V1.0-GGUF' 'unsloth/Qwen4-35B-A3B-GGUF' 'unsloth/Qwen4-35B-A3B-GGUF' 'unsloth/Qwen4-35B-A3B-GGUF' 'unsloth/Qwen4-35B-A3B-GGUF')
M_FILES=('Qwen3.8-27B-UD-Q4_K_M.gguf' 'Qwen3.6-35B-A3B-UD-Q4_K_M.gguf' 'flint-UD-Q5_K_XL.gguf' 'Qwen3.8-27B-UD-Q5_K_XL.gguf' 'Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf' 'Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf' 'Apex-35B-V1.0-Q5_K_M.gguf' 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf' 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf' 'Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf' 'Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf')
M_HF_DIRS=('' '' '' '' '' '' '' 'UD-Q4_K_M' 'UD-Q4_K_XL' 'UD-IQ4_XS' 'UD-Q8_K_XL')
M_MORE_FILES=('' '' '' '' '' '' '' 'Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf' 'Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf' 'Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf' 'Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf')
M_SIZES_GIB=(15.4 20.6 27.9 19.4 24.7 36.4 23.6 32.8 33.8 29.8 58.0)
M_SIZES_GIB_INT=(16 21 28 20 25 37 24 33 34 30 58)
M_KINDS=('dense hybrid' 'MoE' 'SWA MoE' 'dense hybrid' 'MoE' 'MoE + MTP' 'MoE + MTP' 'MoE' 'MoE' 'MoE' 'MoE')
M_DIRS=("$HOME/models/qwen-3.8" "$HOME/models/qwen-3.6" "$HOME/models/flint" "$HOME/models/qwen-3.8" "$HOME/models/qwen-3.6" "$HOME/models/qwen-3.6" "$HOME/models/apex" "$HOME/models/qwen4/UD-Q4_K_M" "$HOME/models/qwen4/UD-Q4_K_XL" "$HOME/models/qwen4/UD-IQ4_XS" "$HOME/models/qwen4/UD-Q8_K_XL")
M_DEFAULTS=(1 1 1 0 0 0 1 0 1 0 0)
# VOD-6: the vision projector of each entry (same repo as the model file; sizes read from the Hugging
# Face tree API on 2026-11-09). Empty = no projector published (flint is text-only; SDD D27).
M_MMPROJ=('mmproj-BF16.gguf' 'mmproj-BF16.gguf' '' 'mmproj-BF16.gguf' 'mmproj-BF16.gguf' 'mmproj-BF16.gguf' 'mmproj-Apexintelligence-AI_Apex-35B-V1.0-bf16.gguf' 'mmproj-BF16.gguf' 'mmproj-BF16.gguf' 'mmproj-BF16.gguf' 'mmproj-BF16.gguf')
M_MMPROJ_BYTES=(931146432 902822624 0 931146432 902822624 902822528 902822560 902822144 902822144 902822144 902822144)
M_MMPROJ_REPOS=('' '' '' '' '' '' 'bartowski/Apexintelligence-AI_Apex-35B-V1.0-GGUF' '' '' '' '')   # empty = the model's own repo

# vision_offered: is vision offered for the chosen model entry and recipe row? Needs a projector in the
# table and a recipe that does not carry --mmproj itself (the MTP / draft rows are included since D27: the
# owner's own Q8_K_XL MTP command ran with a projector). Uses MI_IDX and R_FLAGS. Pure: returns 0 (offered) / 1.
vision_offered() {
    [ -n "${M_MMPROJ[$MI_IDX]}" ] || return 1
    case " $R_FLAGS " in *' --mmproj '*) return 1 ;; esac
    return 0
}

mi() {  # mi KEY [QUANT] | NUM -> sets MI_IDX or exits 1 (SDD D19)
    local n=${#M_KEYS[@]} choose="choose qwen38, qwen36, flint, apex35, qwen4, or 1-${#M_KEYS[@]}"
    if [[ "$1" =~ ^[1-9][0-9]*$ ]] && [ "$1" -le "$n" ]; then MI_IDX=$(( $1 - 1 )); return 0; fi
    case "$1" in
        qwen38|qwen36|flint|apex35|qwen4)
            local k="$1" i q="${2:-}" avail=''
            for i in "${!M_KEYS[@]}"; do
                [ "${M_KEYS[$i]}" = "$k" ] || continue
                if [ -z "$q" ]; then
                    [ "${M_DEFAULTS[$i]}" = 1 ] && { MI_IDX=$i; return 0; }
                elif [ "${M_QUANTS[$i]}" = "$q" ]; then MI_IDX=$i; return 0; fi
                avail="$avail ${M_QUANTS[$i]}"
            done
            if [ -z "$q" ]; then
                fail "unknown model '$k' ($choose)" 1
            else
                fail "no '$q' build for $k (available:$avail)" 1
            fi ;;
        *) fail "unknown model '$1' ($choose)" 1 ;;
    esac
}

# --- recipe table (SDD 4.6; rows verbatim from the measured commands) -------
# recipe_exact MODEL VRAM CTX QUANT -> sets R_ID, R_FLAGS, R_BIND, R_MEASURED,
# R_NOTE, R_ENV, R_DEVICE; returns 1 if that exact row is not measured (SDD D21:
# rows are keyed on the quant too). recipe_for adds the default-quant fallback.
recipe_exact() {
    R_ID=''; R_FLAGS=''; R_BIND=''; R_MEASURED=''; R_NOTE=''; R_ENV=''; R_DEVICE=''
    R_AS_MEASURED=0   # 1 = the flag completion adds no D22 flags to this row (SDD D36)
    local m="$1" v="$2" c="$3" q="$4"
    if [ "$m" = qwen38 ] && [ "$v" = full ] && [ "$c" = 262k ] && [ "$q" = q4k_m ]; then
        R_ID=R1; R_BIND=127.0.0.1
        R_FLAGS='-c 262144 -ctk q5_0 -ctv q5_0 -fa on -np 1 -t 16 --no-warmup --lm-prefill-host-layers 0-37 --lm-decode-stream dynamic --lm-decode-slots 2 --lm-prefill --spec-type draft-mtp --spec-draft-p-min 0.6 --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-mtp-defer -ctkd q5_0 -ctvd q5_0 -lv 4'
        R_MEASURED='PP 1093.25 t/s, TG 14.95 t/s (owner 2026-10-29, RTX 5090 24 GiB)'
        R_ENV='LLAMA_FATTN_GQA8=1 LLAMA_CUDA_INPUT_BATCH=1'
        return 0
    fi
    if [ "$m" = qwen38 ] && [ "$v" = 16g ] && [ "$c" = 262k ] && [ "$q" = q4k_m ]; then
        R_ID=R2; R_BIND=127.0.0.1
        R_FLAGS='-c 262144 -ctk q5_0 -ctv q5_0 -fa on -np 1 -t 16 --no-warmup --lm-prefill-host-layers 0-63 --lm-decode-stream dynamic --lm-decode-slots 2 --lm-prefill --spec-type draft-mtp --spec-draft-p-min 0.6 --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-mtp-defer -ctkd q5_0 -ctvd q5_0 -lv 4'
        R_MEASURED='PP 1007.87 t/s, TG 9.96 t/s (owner 2026-10-29, RTX 5090 24 GiB)'
        R_ENV='LLAMA_FATTN_GQA8=1 LLAMA_CUDA_INPUT_BATCH=1'
        return 0
    fi
    if [ "$m" = qwen38 ] && [ "$v" = 8g ] && [ "$c" = 128k ] && [ "$q" = q4k_m ]; then
        R_ID=R3; R_BIND=127.0.0.1
        R_FLAGS='-c 128000 -ctk q4_0 -ctv q4_0 -fa on -np 1 -t 16 --no-warmup --lm-prefill-host-layers 0-63 --lm-decode-stream dynamic --lm-decode-slots 2 --lm-prefill --lm-prefill-bf16 --lm-prefill-prearm always -lv 4'
        R_MEASURED='PP 36.95 t/s, TG 9.92 t/s (owner 2026-10-29, RTX 5090 24 GiB)'
        R_ENV='LLAMA_FATTN_GQA8=1 LLAMA_CUDA_INPUT_BATCH=1'
        R_NOTE='--lm-prefill-bf16 was added later (D38) and is not measured on this row. On a card of compute capability 6.1 or lower the wizard also adds int8 attention, and an earlier check on dense Qwen3.8 found that this pair changed one of 8 greedy continuations: remove --lm-prefill-bf16 if answers look off'
        return 0
    fi
    if [ "$m" = flint ] && [ "$v" = full ] && [ "$c" = 262k ] && [ "$q" = q5k_xl ]; then
        R_ID=R4; R_BIND=0.0.0.0
        R_FLAGS='-c 262144 -ctk q5_0 -ctv q5_0 -fa on -np 1 --hybrid-moe -fitt 16 --lm-prefill --lm-prefill-ckpt-chunk 24 -b 262000 -ub 2048 --lm-prefill-ubatch 2048 --hybrid-moe-prefill-ubatch 0 --lm-prefill-slots 3 -lv 4 --lm-prefill-copy-piece 64'
        R_MEASURED='PP 2422.94 t/s, TG 53.80 t/s (owner 2026-11-02, RTX 5090 24 GiB)'
        R_ENV='LLAMA_FATTN_GQA8=1 LLAMA_CUDA_INPUT_BATCH=1'
        return 0
    fi
    if [ "$m" = qwen36 ] && [ "$v" = full ] && [ "$c" = 262k ] && [ "$q" = q8k_xl ]; then
        R_ID=R5; R_BIND=0.0.0.0
        R_FLAGS='-c 262144 -ctk q5_0 -ctv q5_0 -fa on -np 1 --hybrid-moe -fitt 16 --lm-prefill --lm-prefill-ckpt-chunk 24 -b 65536 --lm-prefill-ubatch 2048 --lm-prefill-segment 65536 --hybrid-moe-prefill-ubatch 0 --lm-prefill-slots 3 -lv 4 --spec-type draft-mtp --spec-draft-p-min 0.1 --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-mtp-defer -ctkd q5_0 -ctvd q5_0 --mtp-draft-vocab 32768 --lm-prefill-fuse --no-warmup'
        R_DEVICE=auto
        R_MEASURED='PP 3600 t/s @50k, 2350 t/s @200k; TG 77 t/s @50k, 66 t/s @200k (owner, GTX 5090 Laptop, Windows)'
        R_ENV='LLAMA_FATTN_GQA8_MAXROWS=4 LLAMA_FATTN_GQA8=1 LLAMA_CUDA_INPUT_BATCH=1 LLAMA_FATTN_TILE_Q8QK=1'
        R_NOTE='needs the MTP build of this quant (unsloth/Qwen3.6-35B-A3B-MTP-GGUF). Measured on Windows with one MoE model only; Linux and other models are not measured with these flags'
        return 0
    fi
    if [ "$m" = qwen36 ] && [ "$v" = 16g ] && [ "$c" = 262k ] && [ "$q" = q8k_xl ]; then
        R_ID=R6; R_BIND=0.0.0.0
        R_FLAGS='-c 262144 -ctk q5_0 -ctv q5_0 -fa on -np 1 --hybrid-moe -fitt 8 --lm-prefill --lm-prefill-ckpt-chunk 24 -b 32768 --lm-prefill-ubatch 2048 --lm-prefill-segment 32768 --hybrid-moe-prefill-ubatch 0 --lm-prefill-slots 3 -lv 4 --spec-type draft-mtp --spec-draft-p-min 0.1 --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-mtp-defer -ctkd q5_0 -ctvd q5_0 --mtp-draft-vocab 32768 --lm-prefill-fuse'
        R_DEVICE=auto
        R_MEASURED='PP 2000 t/s, TG 51 t/s @200k (owner, GTX 5090 Laptop, Windows)'
        R_ENV='LLAMA_FATTN_GQA8_MAXROWS=4 LLAMA_FATTN_GQA8=1 LLAMA_CUDA_INPUT_BATCH=1 LLAMA_FATTN_TILE_Q8QK=1'
        R_NOTE='needs the MTP build of this quant (unsloth/Qwen3.6-35B-A3B-MTP-GGUF). Measured on Windows with one MoE model only; Linux and other models are not measured with these flags'
        return 0
    fi
    if [ "$m" = qwen36 ] && [ "$v" = 8g ] && [ "$c" = 262k ] && [ "$q" = q4k_m ]; then
        R_ID=R7; R_BIND=0.0.0.0
        R_FLAGS='-c 262144 -ctk q5_0 -ctv q5_0 -fa on -np 1 --hybrid-moe -fitt 16 --lm-prefill --lm-prefill-ckpt-chunk 24 -b 32768 -ub 512 --lm-prefill-ubatch 2048 --hybrid-moe-prefill-ubatch 0 --lm-prefill-slots 2 -lv 4 --lm-prefill-segment 16384 --lm-prefill-bf16 --lm-prefill-free-sched'
        R_DEVICE=auto
        R_MEASURED='PP 590 t/s, TG 33 t/s @20k (owner, GTX 1070 8 GiB, Windows)'
        R_ENV='LLAMA_FATTN_GQA8_MAXROWS=4 LLAMA_FATTN_GQA8=1 LLAMA_CUDA_INPUT_BATCH=1 LLAMA_FATTN_TILE_Q8QK=1'
        R_NOTE='measured at 20k context on an 8 GiB card, Windows, one MoE model only; the row is 262k context as the owner ran the command. --lm-prefill-free-sched was added to the owner command (D29): on an 8 GiB card the KV cache of a 160k+ token prompt leaves the layer-major pass too little room, and this lets it take back the 1 GiB compute buffer meanwhile (measured with two GTX 1070 instances, 2 x 262k prompts: prefill 2x; the single-card 262k run is not measured). --lm-prefill-bf16 was added later (D38); the speed figures are from before it'
        return 0
    fi
    if [ "$m" = qwen36 ] && [ "$v" = 16g ] && [ "$c" = 262k ] && [ "$q" = q4k_m ]; then
        R_ID=R8; R_BIND=127.0.0.1
        R_FLAGS='-c 262144 -ctk q5_0 -ctv q5_0 -fa on -np 1 --hybrid-moe --lm-prefill --lm-prefill-canonical --lm-prefill-fuse --lm-prefill-prearm auto --lm-prefill-ubatch 2048 --lm-prefill-segment 32768 -b 32768 --hybrid-moe-prefill-ubatch 0 -fitt 16000 --ctx-checkpoints 32'
        R_MEASURED='G42 canonical: TG 3.0-3.7x stock, PP 3.65-4.11x stock (docs/guide/USAGE.md, build s53)'
        R_ENV='LLAMA_FATTN_GQA8=1 LLAMA_CUDA_INPUT_BATCH=1'
        R_NOTE='measured on Qwen3.6-35B-A3B-MTP-UD-Q4_K_S; the wizard offers the closest HF file, Q4_K_M (SDD D13). Kept as R8 (the former R6)'
        return 0
    fi
    # SDD D23: the owner's running command for Apex-35B (the R5 shape, MTP head used). Measured by this
    # repo on 2026-11-09 with Apex-35B-V1.0-Q5_K_S.gguf, a file the wizard does not offer. No row env.
    if [ "$m" = apex35 ] && [ "$v" = full ] && [ "$c" = 262k ] && [ "$q" = q5k_m ]; then
        R_ID=R9; R_BIND=0.0.0.0
        R_FLAGS='-c 262144 -ctk q5_0 -ctv q5_0 -fa on -np 1 --hybrid-moe -fitt 16 --lm-prefill --lm-prefill-ckpt-chunk 24 -b 65536 --lm-prefill-ubatch 2048 --lm-prefill-segment 65536 --hybrid-moe-prefill-ubatch 0 --lm-prefill-slots 3 -lv 4 --spec-type draft-mtp --spec-draft-p-min 0.1 --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-mtp-defer -ctkd q5_0 -ctvd q5_0 --mtp-draft-vocab 32768 --lm-prefill-fuse --no-warmup'
        R_DEVICE=auto
        R_MEASURED='TG ~100-110 tok/s (600-token greedy reply), PP ~3,900 t/s on a 20.7k-token prompt (2026-11-09, RTX 5090 Laptop 24 GiB, Windows, on Apex-35B-V1.0-Q5_K_S.gguf)'
        R_NOTE='measured on Apex-35B-V1.0-Q5_K_S.gguf, NOT on the offered Q5_K_M (same architecture qwen35moe, 41 blocks with 1 MTP layer; the offered file carries the blk.40.nextn tensors, GGUF header read 2026-11-09). Windows only, one MoE family'
        return 0
    fi
    # SDD D36: Qwen4-35B-A3B. The builds the two rows were measured on (UD-Q3_K_XL, UD-Q8_K_XL) are not the three the
    # wizard offers, so every offered quant takes the same row and the note says what was measured.
    if [ "$m" = qwen4 ] && [ "$v" = full ] && [ "$c" = 262k ] && qwen4_quant "$q"; then
        R_ID=R11; R_BIND=0.0.0.0; R_AS_MEASURED=1
        R_FLAGS='-c 262144 -np 1 -ctk q5_0 -ctv q5_0 --hybrid-moe -fitt 32 --lm-prefill'
        R_DEVICE=auto
        R_MEASURED='10-turn agent replay 46.3 s in all, tool results of 0.5k to 20k tokens (2026-12-07, RTX 5090 Laptop 24 GiB, Windows, UD-Q8_K_XL)'
        R_NOTE='measured on UD-Q8_K_XL, Windows; the Q4 and IQ4 builds use this row without a measurement of their own; Linux with a large card is not measured; the KV cache is q5_0 (owner decision 2026-12-14; the replay above ran with q8_0; on UD-Q4_K_XL q5_0 has the same speed and a next-token KL against f16 of 0.0142 nats against 0.0109 for q8_0; -ctk q8_0 -ctv q8_0 goes back; with the pml-b274 download the wizard writes q8_0, that build has no q5 kernels); in builds of 2026-12-14 or later decode reads only the keys Qwen4 selects from the cache (+14% at 100k, +26% at 200k tokens with q8_0, RTX 5090 Laptop; LLAMA_FATTN_DECODE_SPARSE=0 turns it off)'
        return 0
    fi
    if [ "$m" = qwen4 ] && [ "$v" = 8g ] && [ "$c" = 262k ] && qwen4_quant "$q"; then
        R_ID=R10; R_BIND=0.0.0.0; R_AS_MEASURED=1
        R_FLAGS='-c 262144 -ctk q5_0 -ctv q5_0 -fa on -np 1 --hybrid-moe -fitt 16 --hybrid-moe-prefill-ubatch 0 --lm-prefill --lm-prefill-ubatch 2048 --lm-prefill-slots 2 --lm-prefill-segment 16384 --lm-prefill-bf16 --lm-prefill-free-sched --lm-prefill-ckpt-chunk 24 --lm-prefill-prearm always --fattn-head-tile -b 32768 -ub 512 -lv 4'
        R_DEVICE=auto
        R_ENV='LLAMA_FATTN_PASCAL_SPARSE=1'
        R_MEASURED='a 200k-token prompt read at 490 t/s on one card without smaller batches (UD-Q4_K_M); decode 23 t/s up to 100k and 15 t/s past 200k (UD-Q3_K_XL, f32 slab) (2026-12-08, GTX 1070 8 GiB, Linux)'
        R_NOTE='the 200k prefill was measured with the bf16 slab on UD-Q4_K_M on one card; decode and the two-card sessions on UD-Q3_K_XL (28.8 GiB) with the f32 slab; 30 GiB of system RAM. Windows is not measured'
        return 0
    fi
    return 1
}

qwen4_quant() { case "$1" in q4k_m|q4k_xl|iq4_xs|q8k_xl) return 0 ;; esac; return 1; }

# multi_card_row ID -> 0 when the row was measured with one server instance per card (SDD D30, D36)
multi_card_row() { case "$1" in R7|R10) return 0 ;; esac; return 1; }

# SDD D36: with two or more cards R10 takes the short-turn flags that were measured with two instances (a layer-major pass
# from 400 new tokens, a 4-token tail batch). The pass is prepared after every request, as in every MoE row (SDD D44). Edits R_FLAGS.
card_count_flags() {
    [ "$R_ID" = R10 ] && [ "${GPU_COUNT:-1}" -ge 2 ] || return 0
    R_FLAGS="${R_FLAGS/--lm-prefill-ckpt-chunk 24 --lm-prefill-prearm always/--lm-prefill-min 400 --lm-prefill-ckpt-chunk 4 --lm-prefill-prearm always}"
}

# recipe_for MODEL VRAM CTX [QUANT] -> recipe_exact, else the model's default-quant
# row (R_QUANT_FALLBACK=1; the caller warns). Sets R_QUANT to the quant of the row.
recipe_for() {
    local m="$1" v="$2" c="$3" q="${4:-}" dq
    R_QUANT_FALLBACK=0
    R_CLASS_FALLBACK=0
    if recipe_exact "$m" "$v" "$c" "$q"; then R_QUANT="$q"; return 0; fi
    dq=$(default_quant "$m")
    if [ -n "$dq" ] && [ "$dq" != "$q" ] && recipe_exact "$m" "$v" "$c" "$dq"; then
        R_QUANT="$dq"; R_QUANT_FALLBACK=1; return 0
    fi
    # SDD D24: a MoE model with no row of its own at 8g takes the shared 8g MoE profile
    if [ "$m" != qwen4 ] && is_moe_model "$m" && moe_class_row "$v" "$c"; then
        R_CLASS_FALLBACK=1; return 0
    fi
    return 1
}

is_moe_model() {  # is_moe_model KEY -> 0 when any table entry of the model says MoE (SDD D24)
    local i
    for i in "${!M_KEYS[@]}"; do
        if [ "${M_KEYS[$i]}" = "$1" ]; then
            case "${M_KINDS[$i]}" in *MoE*) return 0 ;; esac
        fi
    done
    return 1
}

# moe_class_row VRAM CTX -> loads the shared 8g MoE profile (SDD D24): EVERY MoE model, whatever its name
# and whether or not it was benchmarked, takes the owner's 8 GiB GTX 1070 row (R7, qwen36 q4k_m) at 8g.
# Other VRAM targets keep their per-model rows. Sets R_QUANT to the row's own quant.
moe_class_row() {
    [ "$1" = 8g ] || return 1
    recipe_exact qwen36 8g "$2" q4k_m || return 1
    R_QUANT=q4k_m
    return 0
}

default_quant() {  # default_quant MODEL -> the model's default-quant (SDD D19)
    local i
    for i in "${!M_KEYS[@]}"; do
        if [ "${M_KEYS[$i]}" = "$1" ] && [ "${M_DEFAULTS[$i]}" = 1 ]; then echo "${M_QUANTS[$i]}"; return 0; fi
    done
    return 1
}

recipe_avail() {  # recipe_avail MODEL -> prints the available rows (all quants)
    local m="$1" v c q seen=' '
    say "no measured recipe for $m / $VRAM / $CONTEXT / ${QUANT:-default quant} - available rows for $m:"
    for v in full 16g 8g; do
        for c in 262k 128k; do
            for q in q4k_m q5k_xl q8k_xl q5k_m q4k_xl iq4_xs; do
                if recipe_exact "$m" "$v" "$c" "$q"; then
                    case "$seen" in *" $R_ID "*) continue ;; esac
                    seen="$seen$R_ID "
                    printf '    %-3s %-5s %-6s %-7s %s\n' "$R_ID" "$v" "$c" "$([ "$m" = qwen4 ] && echo any || echo "$q")" "$R_MEASURED"
                fi
            done
        done
    done
    # SDD D24: every MoE model also has the shared 8g profile
    if [ "$m" != qwen4 ] && is_moe_model "$m" && moe_class_row 8g 262k; then
        printf '    %-3s %-5s %-6s %-7s %s\n' "$R_ID" 8g 262k 'any MoE' "(shared 8g profile of every MoE model) $R_MEASURED"
    fi
}

# --- step 1: environment check (SDD 4.1) ------------------------------------
ENV_BAD=()
GPU_LINE=''

ver_ge() {  # ver_ge A B  (A and B like "4.2" or "2.43.0")
    local a1 a2 b1 b2
    a1=${1%%.*}; a2=${1#*.}; a2=${a2%%.*}
    b1=${2%%.*}; b2=${2#*.}; b2=${b2%%.*}
    [ "$a2" = "$1" ] && a2=0
    [ "$b2" = "$2" ] && b2=0
    if [ "$a1" -gt "$b1" ] 2>/dev/null; then return 0; fi
    [ "$a1" -eq "$b1" ] 2>/dev/null && [ "$a2" -ge "$b2" ] 2>/dev/null
}

check_env() {
    step 'Environment check'
    ENV_BAD=()

    # git >= 2.30
    if force_missing git; then
        ENV_BAD+=(git); say '    git          MISSING'
    else
        if git --version >/dev/null 2>&1; then
            local gv; gv=$(git --version 2>/dev/null | sed 's/^git version //')
            if ver_ge "$gv" 2.30; then
                say "    git          OK   ($gv)"
            else
                ENV_BAD+=(git); say "    git          TOO-OLD ($gv, need >= 2.30)"
            fi
        else
            ENV_BAD+=(git); say '    git          MISSING'
        fi
    fi

    # cmake >= 4.2
    if force_missing cmake; then
        ENV_BAD+=(cmake); say '    cmake        MISSING'
    else
        if command -v cmake >/dev/null 2>&1; then
            local cv; cv=$(cmake --version 2>/dev/null | head -1 | sed 's/^cmake version //')
            if ver_ge "$cv" 4.2; then
                say "    cmake        OK   ($cv)"
            else
                ENV_BAD+=(cmake); say "    cmake        TOO-OLD ($cv, need >= 4.2)"
            fi
        else
            ENV_BAD+=(cmake); say '    cmake        MISSING'
        fi
    fi

    # CUDA toolkit
    if force_missing cuda; then
        ENV_BAD+=(cuda); say '    cuda         MISSING'
    else
        local cv=''
        if command -v nvcc >/dev/null 2>&1; then
            cv=$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -1)
            [ -n "$cv" ] && say "    cuda         OK   (nvcc $cv)"
        fi
        if [ -z "$cv" ]; then
            local d
            for d in /usr/local/cuda*; do
                [ -x "$d/bin/nvcc" ] || continue
                cv=$("$d/bin/nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -1)
                [ -n "$cv" ] && say "    cuda         OK   (nvcc $cv at $d)" && break
            done
        fi
        [ -z "$cv" ] && { ENV_BAD+=(cuda); say '    cuda         MISSING (nvcc not found, no /usr/local/cuda*)'; }
    fi

    # gcc >= 9 / g++
    if force_missing gcc; then
        ENV_BAD+=(gcc); say '    gcc          MISSING'
    else
        if command -v gcc >/dev/null 2>&1 && command -v g++ >/dev/null 2>&1; then
            local gvv; gvv=$(gcc --version 2>/dev/null | head -1 | awk '{print $NF}')
            if ver_ge "$gvv" 9.0; then
                say "    gcc          OK   (gcc $gvv, g++ present)"
            else
                ENV_BAD+=(gcc); say "    gcc          TOO-OLD (gcc $gvv, need >= 9)"
            fi
        else
            ENV_BAD+=(gcc); say '    gcc          MISSING'
        fi
    fi

    # nvidia-smi (GPU + driver): fatal if missing, never auto-installed
    if force_missing nvidia-smi; then
        ENV_BAD+=(nvidia-smi); say '    nvidia-smi   MISSING'
    else
        if command -v nvidia-smi >/dev/null 2>&1; then
            GPU_LINE=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -1)
            if [ -n "$GPU_LINE" ]; then
                say "    nvidia-smi   OK   ($GPU_LINE)"
            else
                ENV_BAD+=(nvidia-smi); say '    nvidia-smi   PRESENT-BUT-ERROR (nvidia-smi failed)'
            fi
        else
            ENV_BAD+=(nvidia-smi); say '    nvidia-smi   MISSING'
        fi
    fi

    # RAM (warn only)
    local ram_gib=0 mt
    mt=$(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo 2>/dev/null)
    [ -n "$mt" ] && ram_gib="$mt"
    if [ "$ram_gib" -ge 48 ]; then
        say "    ram          OK   ($ram_gib GiB >= 48 GiB recommended for MoE host experts)"
    else
        say "    ram          LOW  ($ram_gib GiB, >= 48 GiB recommended for MoE host experts)"
    fi

    # print bad summary
    local b
    for b in "${ENV_BAD[@]:-}"; do
        [ -n "$b" ] || continue
        case "$b" in
            nvidia-smi)
                warn 'no NVIDIA GPU/driver found. Install the driver first: https://www.nvidia.com/Download/index.aspx'
                ;;
        esac
    done
}

# --- step 2: install missing tools (apt; SDD 4.2) ---------------------------
install_missing() {
    local todo=() b
    for b in "${ENV_BAD[@]:-}"; do
        [ -n "$b" ] || continue
        [ "$b" = nvidia-smi ] && continue   # driver: never auto-installed
        case "$b" in git|cmake|cuda|gcc) todo+=("$b") ;; esac
    done
    [ ${#todo[@]} -eq 0 ] && return 0
    step 'Install missing tools (apt)'
    local pkgs=()
    for b in "${todo[@]}"; do
        case "$b" in
            git)   pkgs+=(git) ;;
            cmake) pkgs+=(cmake) ;;
            gcc)   pkgs+=(build-essential) ;;
            cuda)  pkgs+=(nvidia-cuda-toolkit) ;;
        esac
    done
    local line='sudo apt install -y '"$(printf '%s ' "${pkgs[@]}")"
    say "$line"
    if [ "$DRY_RUN" = 1 ]; then say '(dry-run: nothing installed)'; return 0; fi
    if ! confirm 'Install now?' y; then
        warn 'manual equivalents:'
        say '  git:            sudo apt install git'
        say '  cmake:          sudo apt install cmake'
        say '  build-essential: sudo apt install build-essential'
        say '  cuda toolkit:   sudo apt install nvidia-cuda-toolkit   (or the NVIDIA CUDA repo: https://developer.nvidia.com/cuda-downloads)'
        say '  then re-run this wizard.'
        fail 'user declined install; missing tools remain' 2
    fi
    [ "$NI" = 1 ] && [ "$YES_INSTALL" != 1 ] && fail 'non-interactive install requires --yes-install' 2
    sudo apt-get update -y
    sudo apt install -y "${pkgs[@]}"
    hash -r
    check_env
    local still=0
    for b in "${ENV_BAD[@]:-}"; do
        [ -n "$b" ] || continue
        [ "$b" = nvidia-smi ] && continue
        warn "after install: $b still missing"
        still=1
    done
    [ "$still" = 1 ] && fail 'a required tool is still missing after the install attempt; see the table above' 2
    # distro CUDA toolkit version gate (SDD 4.2): the fork's Linux build was
    # measured on CUDA 12.8; distro toolkits older than 12 need the NVIDIA repo.
    if command -v nvcc >/dev/null 2>&1; then
        local cv; cv=$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]*\).*/\1/p' | head -1)
        if [ -n "$cv" ] && [ "$cv" -lt 12 ]; then
            fail "distro CUDA toolkit is $cv (< 12). Add the NVIDIA CUDA repo: https://developer.nvidia.com/cuda-downloads (the fork's Linux build was measured on CUDA 12.8, see docs/guide/LINUX-PASCAL.md)" 2
        fi
    fi
    ok 'install complete; environment re-checked'
}

# --- step 3: repository (SDD 4.3, decision D8) ------------------------------
get_repo_root() {
    local src="${BASH_SOURCE[0]:-}"
    if [ -n "$src" ] && [ -f "$src" ]; then
        local d; d=$(cd "$(dirname "$src")" && pwd)
        [ -d "$d/third_party/llama.cpp" ] && { echo "$d"; return; }
        d=$(cd "$d" 2>/dev/null && pwd)
        while [ -n "$d" ] && [ "$d" != / ]; do
            [ -d "$d/third_party/llama.cpp" ] && { echo "$d"; return; }
            d=$(dirname "$d")
        done
    fi
    return 1
}

invoke_clone() {
    step 'Repository'
    local in_repo
    if [ -z "$CLONE_DIR" ]; then
        # no explicit target: running inside the repo means nothing to clone
        if in_repo=$(get_repo_root); then
            ok "already inside a checkout: $in_repo (clone skipped)"
            REPO="$in_repo"
            return 0
        fi
        CLONE_DIR="$HOME/poormansllama"
        say "no --clone-dir given; using default $CLONE_DIR"
    fi
    REPO="$CLONE_DIR"
    if [ -e "$REPO" ] && [ -n "$(ls -A "$REPO" 2>/dev/null)" ]; then
        # reuse a valid existing checkout so a re-run (different model, same
        # day or later) works; anything else is still refused. Valid = a git
        # repo whose origin is this wizard's repo URL (D58, ported from
        # setup.ps1: strip a trailing .git, lowercase, trim slashes). '.git'
        # is a FILE in a git worktree or submodule checkout, so test -e like
        # setup.ps1's Test-Path, not -d (SDD D41).
        if [ -e "$REPO/.git" ]; then
            local origin onorm unorm
            origin=$(git -C "$REPO" remote get-url origin 2>/dev/null)
            onorm=$(printf '%s' "$origin" | sed -e 's/\.git$//' -e 's#/*$##' | tr '[:upper:]' '[:lower:]')
            unorm=$(printf '%s' "$REPO_URL" | sed -e 's/\.git$//' -e 's#/*$##' | tr '[:upper:]' '[:lower:]')
            if [ -n "$onorm" ] && [ "$onorm" = "$unorm" ]; then
                ok "reusing existing checkout: $REPO"
                return 0
            fi
        fi
        fail "clone target $REPO exists and is not empty (use --clone-dir to pick another)" 1
    fi
    local args=(clone)
    [ "$FULL_CLONE" = 0 ] && args+=(--depth 1)
    args+=(--branch "$BRANCH" "$REPO_URL" "$REPO")
    if [ "$DRY_RUN" = 1 ]; then say "(dry-run: git ${args[*]} )"; return 0; fi
    # No 'set -o pipefail' in this script, so 'git … | sed' reports sed's exit
    # status, not git's (measured 2026-11-04: a failed --branch clone printed
    # [ok] and the fallback below never ran). Capture the output, test $?
    # directly (decision D59).
    local clone_out rc
    clone_out=$(git "${args[@]}" 2>&1)
    rc=$?
    [ -n "$clone_out" ] && printf '%s\n' "$clone_out" | sed 's/^/  /'
    if [ "$rc" -ne 0 ]; then
        if [ "$BRANCH" != "main" ]; then
            # the requested branch is not published (e.g. in-flight work): fall
            # back to the remote default branch; the flag-capability check
            # below refuses to emit a row the resulting binary cannot run.
            warn "clone of branch '$BRANCH' failed (not on the remote?); falling back to the remote default branch"
            rm -rf "$REPO"
            args=(clone)
            [ "$FULL_CLONE" = 0 ] && args+=(--depth 1)
            args+=("$REPO_URL" "$REPO")
            clone_out=$(git "${args[@]}" 2>&1)
            rc=$?
            [ -n "$clone_out" ] && printf '%s\n' "$clone_out" | sed 's/^/  /'
            [ "$rc" -ne 0 ] && fail "git clone failed (branch: $BRANCH)" 1
        else
            fail "git clone failed" 1
        fi
    fi
    # An incomplete tree must not reach the build step (loud failure).
    [ -d "$REPO/third_party/llama.cpp" ] || fail "clone at $REPO is incomplete (third_party/llama.cpp missing)" 1
    ok "cloned -> $REPO (branch: $BRANCH or remote default)"
}

check_row_flags() {
    # $1 exe, $2 flags, $3 row id: every --flag of the row must appear in
    # 'llama-server --help', or the emitted script can never run
    local exe=$1 flags=$2 row=$3
    [ -x "$exe" ] || { say "(flag check skipped: $exe not built yet)"; return 0; }
    local help tok missing=()
    help=$("$exe" --help 2>&1)
    for tok in $flags; do
        case "$tok" in --*) ;; *) continue ;; esac
        case "$help" in *"$tok"*) ;; *) missing+=("$tok") ;; esac
    done
    if [ ${#missing[@]} -gt 0 ]; then
        fail "binary does not support row $row flags: ${missing[*]} — rebuild from a branch that contains them, or pick another row" 1
    fi
    ok "binary supports all $row row flags"
}

# --- step 4: build (SDD 4.4, decisions D9/D10) ------------------------------
# --- D22: row-flag completion -------------------------------------------------
# The wizard's one place that changes what a row emits, beyond the D11/D17
# substitutions (model path, bind, port, device index). Pure over the row:
# the same (flags, env, compute cap) always gives the same output, so the
# same-day byte-identical re-run (SDD AC-2) still holds.
detect_gpu_arch() {
    # D22: compute capability of the card the run will use (nvidia-smi's
    # first line, the D12/D17 convention) as 'M.m'. SETUP_WIZARD_GPU_CC
    # overrides for testing (SETUP_WIZARD_FORCE_MISSING is the precedent).
    # Returns 1 when unavailable; the caller then emits the row as measured.
    if [ -n "${SETUP_WIZARD_GPU_CC:-}" ]; then echo "$SETUP_WIZARD_GPU_CC"; return 0; fi
    local cc
    cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
    [[ "$cc" =~ ^[0-9]+\.[0-9]+$ ]] || return 1
    echo "$cc"
}

complete_row_flags() {
    # D22-B: every profile emits --lm-prefill-prearm always. An existing
    # occurrence (R3's 'always', R8's 'auto') is REPLACED, otherwise the
    # flag is appended - two occurrences would be a parse hazard.
    # D22-A: on Pascal and lower (compute cap <= 6.1) the pass's flash
    # attention takes the int8 Q.K^T tile (the flag is literally
    # setenv(LLAMA_FATTN_TILE_Q8QK,1) in the server, help: 'Same as
    # LLAMA_FATTN_TILE_Q8QK=1', target 'a GPU without fast FP16, such as
    # Pascal'). If the row's env already sets that env, the env is the
    # emitted config - it stays, and nothing is appended; otherwise the
    # flag is appended. AN APPROXIMATION (int8 Q per 32 values): the
    # caller prints a D22 note when the flag was added.
    # $1 flags, $2 row env (KEY=V ...), $3 compute cap ('' = unavailable), $4 = 1: vision, $5 = 1: keep the row as
    # measured (SDD D36: no D22 changes; the log settings and the vision flags still apply).
    # Echoes the completed flags; sets D22_ADDED_INT8=1 when the flag was
    # say goes to stderr: the caller runs this in a command substitution, so
    # the caller derives 'was the flag added' from the output itself.
    local f="$1" env="$2" cc="${3:-}" keep="${5:-0}" maj min
    if [ "$keep" != 1 ]; then
        case "$f" in
            *'--lm-prefill-prearm off'*)   f="${f/--lm-prefill-prearm off/--lm-prefill-prearm always}" ;;
            *'--lm-prefill-prearm always'*) f="${f/--lm-prefill-prearm always/--lm-prefill-prearm always}" ;;
            *'--lm-prefill-prearm auto'*)  f="${f/--lm-prefill-prearm auto/--lm-prefill-prearm always}" ;;
            *) f="$f --lm-prefill-prearm always" ;;
        esac
    fi
    # D34: every hybrid-MoE profile emits --hybrid-moe-slow-ms 10000 (ms: the engine logs a host expert request or DMA submission only
    # when it takes longer than 10 s, so the 'slow host request' warnings stay out of the console; an explicit value in the row is kept,
    # and a re-completed output does not gain a second copy). Dense rows have no expert-cache engine and are left alone.
    case " $f " in
        *' --hybrid-moe-slow-ms '*) ;;
        *' --hybrid-moe '*) f="$f --hybrid-moe-slow-ms 10000" ;;
    esac
    # D35: the same for the lean host leg: --hybrid-moe-lean-stall-ms 10000 (ms; the 'lean request' warnings stay out of the console,
    # log only). An explicit value in the row is kept, and a re-completed output gains no second copy.
    case " $f " in
        *' --hybrid-moe-lean-stall-ms '*) ;;
        *' --hybrid-moe '*) f="$f --hybrid-moe-lean-stall-ms 10000" ;;
    esac
    # D39: every hybrid-MoE profile emits --hybrid-moe-pool (the VRAM expert cache is one pool of expert units in a reserved address range,
    # and the layer-major pass takes its experts and its slot window from it instead of copying them per pass). An explicit occurrence in the
    # row is kept, and a re-completed output gains no second copy. Dense rows have no expert-cache engine and are left alone.
    case " $f " in
        *' --hybrid-moe-pool '*) ;;
        *' --hybrid-moe '*) f="$f --hybrid-moe-pool" ;;
    esac
    if [ "$keep" != 1 ] && [[ "$cc" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
        maj="${BASH_REMATCH[1]}"; min="${BASH_REMATCH[2]}"
        if [ "$maj" -lt 6 ] || { [ "$maj" -eq 6 ] && [ "$min" -le 1 ]; }; then
            local has_env=0 tok
            for tok in $env; do
                [ "$tok" = 'LLAMA_FATTN_TILE_Q8QK=1' ] && has_env=1
            done
            if [ "$has_env" -eq 1 ]; then
                say "row env already sets LLAMA_FATTN_TILE_Q8QK=1 (compute capability $cc); the env is the emitted config, no flag added" >&2
            else
                # already present (idempotence: a re-completed output must not
                # gain a second copy)
                case " $f " in *' --lm-prefill-attn-int8 '*) ;; *) f="$f --lm-prefill-attn-int8" ;; esac
            fi
        fi
    fi
    # VOD-6: $4 = 1 appends the vision flags, exactly once; $MMPROJ is defined by the emitted script next to
    # $MODEL (a path with spaces needs no quoting here). The row's own flags never carry --mmproj
    # (vision_offered refuses a row that does).
    if [ "${4:-0}" = 1 ]; then
        case "$f" in *'--mmproj-on-demand'*) ;; *) f="$f"' --mmproj "$MMPROJ" --mmproj-on-demand' ;; esac
    fi
    echo "$f"
}

detect_cuda_arch() {
    # nvidia-smi compute_cap -> CMAKE_CUDA_ARCHITECTURES entry (6.1 -> 61)
    local cc
    cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
    if [[ "$cc" =~ ^[0-9]+\.[0-9]+$ ]]; then
        echo "${cc%.*}${cc#*.}"
        return 0
    fi
    return 1
}

binary_fresh() {
    # $1 repo, $2 bin: true iff bin exists and no scanned source is newer
    [ -f "$2" ] || return 1
    local newer
    newer=$(find "$1/third_party/llama.cpp/src" "$1/third_party/llama.cpp/ggml" \
        "$1/third_party/llama.cpp/common" "$1/third_party/llama.cpp/tools/llama-server" \
        -type f \( -name '*.cpp' -o -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.hpp' \) \
        -newer "$2" 2>/dev/null | head -1)
    [ -z "$newer" ]
}

# SDD D31: the web UI of the server. The prebuilt UI archive the build downloads for the pinned version is no longer on the
# Hugging Face bucket (404), and the 'latest' archive it falls back to has a layout this engine's checker rejects, so a clean
# build died in the UI step ("UI: missing required asset(s)"). With npm the UI is built from this tree's own source
# (-DLLAMA_BUILD_UI=ON); without npm the server is built without the embedded UI (the API works). Either way the build no
# longer depends on the download. SETUP_WIZARD_NO_NPM=1 simulates a machine without npm (testing).
ui_cmake_flags() {
    if [ -z "${SETUP_WIZARD_NO_NPM:-}" ] && command -v npm >/dev/null 2>&1; then
        echo '-DLLAMA_BUILD_UI=ON -DLLAMA_USE_PREBUILT_UI=OFF'
    else
        echo '-DLLAMA_USE_PREBUILT_UI=OFF'
    fi
}
ui_cmake_note() {
    case "$(ui_cmake_flags)" in
        *LLAMA_BUILD_UI=ON*) say 'web UI: built from this tree'\''s source with npm (the prebuilt download is no longer available)' ;;
        *) warn 'web UI: npm not found - the server is built WITHOUT the embedded web UI (the API works). Install nodejs/npm and run the wizard again for the UI' ;;
    esac
}

invoke_build() {
    # SEQUENTIAL form (SDD D20): used for the --skip-model-without-model run
    # and for single-leg (build-only) phases. The parallel phase (step 5)
    # uses build_start + poll_download instead.
    step 'Build llama-server'
    local bin="$REPO/build/llama-cuda/bin/llama-server"
    if [ "$SKIP_BUILD" = 1 ]; then say '(skipped: --skip-build)'; BUILD_BIN="$bin"; return 0; fi
    if [ "$FULL_BUILD" != 1 ] && binary_fresh "$REPO" "$bin"; then
        ok "build skipped (binary newer than sources): $bin"
        BUILD_BIN="$bin"
        return 0
    fi
    local arch="$CUDA_ARCH"
    if [ -z "$arch" ]; then
        if ! arch=$(detect_cuda_arch); then
            fail 'could not detect the CUDA architecture from nvidia-smi; pass --cuda-arch NNN (e.g. 61 for Pascal, 89 for Ada; the LINUX-PASCAL build uses an explicit list)' 2
        fi
        say "detected CUDA arch: $arch"
    fi
    # one variable per statement: 'local a=$x b=$a' expands $a before it is set (set -u dies)
    local src="$REPO/third_party/llama.cpp"
    local bld="$REPO/build/llama-cuda"
    local log="$bld/setup-wizard-build.log"
    mkdir -p "$bld"
    local nproc; nproc=$(nproc 2>/dev/null || echo 4)
    if [ "$DRY_RUN" = 1 ]; then
        say "(dry-run: cmake -S $src -B $bld -DGGML_CUDA=ON -DLLAMA_LAYER_STREAMING=ON -DCMAKE_CUDA_ARCHITECTURES=$arch -DCMAKE_BUILD_TYPE=Release $(ui_cmake_flags))"
        say "(dry-run: cmake --build $bld --target llama-server --parallel $nproc)"
        BUILD_BIN="$bin"
        return 0
    fi
    ui_cmake_note
    # shellcheck disable=SC2046
    cmake -S "$src" -B "$bld" -DGGML_CUDA=ON -DLLAMA_LAYER_STREAMING=ON \
        -DCMAKE_CUDA_ARCHITECTURES="$arch" -DCMAKE_BUILD_TYPE=Release $(ui_cmake_flags) \
        2>&1 | tee "$log"
    if [ ${PIPESTATUS[0]} -ne 0 ]; then
        tail -50 "$log" | sed 's/^/    /'
        fail "cmake configure failed (full log: $log)" 4
    fi
    cmake --build "$bld" --target llama-server --parallel "$nproc" 2>&1 | tee -a "$log"
    if [ ${PIPESTATUS[0]} -ne 0 ]; then
        tail -50 "$log" | sed 's/^/    /'
        fail "build failed (full log: $log)" 4
    fi
    [ -f "$bin" ] || fail "build finished but $bin was not produced" 4
    ok "built $bin"
    BUILD_BIN="$bin"
}

# --- step 5: model (SDD 4.5) -------------------------------------------------
# an 8g card is not offered Q8 builds (36-58 GiB files; SDD D36 follow-up, 2026-12-11)
offered_indices() {  # offered_indices VRAM -> echoes the flat indices the wizard offers
    local i
    for i in "${!M_KEYS[@]}"; do
        if [ "$1" = 8g ] && [[ "${M_QUANTS[$i]}" == q8* ]]; then continue; fi
        echo "$i"
    done
}

refuse_q8_at_8g() {  # a Q8 build named with --model / --quant is refused on an 8g card
    if [ "$VRAM" = 8g ] && [[ "${M_QUANTS[$MI_IDX]}" == q8* ]]; then
        fail "${M_KEYS[$MI_IDX]} / ${M_QUANTS[$MI_IDX]} is a Q8 build, and an 8g profile is not offered Q8 builds: choose a Q4 or Q5 build, or --vram 16g or full" 1
    fi
}

pick_model() {
    if [ -n "$MODEL" ]; then
        if [ -n "$QUANT" ]; then mi "$MODEL" "$QUANT"; else mi "$MODEL"; fi
        refuse_q8_at_8g
        return 0
    fi
    local i j qtag dflt='' sel opts=() offered=()
    offered=($(offered_indices "$VRAM"))
    for i in "${offered[@]}"; do
        qtag="${M_QUANTS[$i]}"
        [ "${M_DEFAULTS[$i]}" = 1 ] || qtag="$qtag (alt)"
        opts+=("$(printf '%s: %s - %s, %s GiB [Q: %s]' "${M_KEYS[$i]}" "${M_KINDS[$i]}" "${M_FILES[$i]}" "${M_SIZES_GIB[$i]}" "$qtag")")
    done
    # the default is qwen4 Q4_K_XL (index 8; made the default 2026-12-11)
    for j in "${!offered[@]}"; do [ "${offered[$j]}" = 8 ] && dflt="${opts[$j]}"; done
    if [ "$NI" = 1 ]; then MI_IDX=8; return 0; fi
    sel=$(ask_choice 'Which model (and quant)?' "$dflt" "${opts[@]}")
    for j in "${!opts[@]}"; do
        [ "$sel" = "${opts[$j]}" ] && { MI_IDX=${offered[$j]}; return 0; }
    done
    fail "could not parse model choice '$sel'" 1
}

# model_missing DIR -> the files of the chosen entry that DIR does not have, one per line (SDD D36: split builds)
model_missing() {
    local f
    for f in ${M_FILES[$MI_IDX]} ${M_MORE_FILES[$MI_IDX]}; do
        [ -f "$1/$f" ] || echo "$f"
    done
}

model_url() {  # model_url FILE -> its download address in the chosen entry's repo
    echo "https://huggingface.co/${M_REPOS[$MI_IDX]}/resolve/main/${M_HF_DIRS[$MI_IDX]:+${M_HF_DIRS[$MI_IDX]}/}$1"
}

resolve_model_file() {
    # D20: settings phase - decides LOCAL_FILE (an existing local file) or
    # MODEL_FILE_TARGET (the table file to fetch in the parallel phase).
    # Nothing is downloaded here.
    local dir="$MODEL_DIR"
    [ -z "$dir" ] && dir="${M_DIRS[$MI_IDX]}"
    local file="$dir/${M_FILES[$MI_IDX]}"
    MODEL_FILE_TARGET=''
    if [ -n "$MODEL_FILE" ]; then
        [ -f "$MODEL_FILE" ] || fail "-model-file does not exist: $MODEL_FILE" 1
        LOCAL_FILE="$MODEL_FILE"
        ok "model: $LOCAL_FILE (--model-file)"
        return 0
    fi
    if [ -z "$(model_missing "$dir")" ]; then
        LOCAL_FILE="$file"
        ok "model: $LOCAL_FILE"
        return 0
    fi
    if [ -f "$file" ]; then
        say "model: $file is there, but not all of its parts; the rest is downloaded"
        LOCAL_FILE=''
        MODEL_FILE_TARGET="$file"
        return 0
    fi
    if [ ! -d "$dir" ]; then
        mkdir -p "$dir" || fail "cannot create model dir $dir" 1
    fi
    # offer other ggufs in the dir
    local others=() f
    for f in "$dir"/*.gguf; do
        [ -f "$f" ] && others+=("$f")
    done
    if [ ${#others[@]} -gt 0 ]; then
        say "no ${M_FILES[$MI_IDX]} in $dir, but found:"
        local i
        for i in "${!others[@]}"; do say "    $((i+1))) $(basename "${others[$i]}")"; done
        local a
        if [ "$NI" = 1 ]; then a='y'; else
            read -r -p '  use one of these (number), y to download the table file, or type a full path [y] ' a
            a="${a:-y}"
        fi
        if [[ "$a" =~ ^[0-9]+$ ]] && [ "$a" -ge 1 ] && [ "$a" -le ${#others[@]} ]; then
            LOCAL_FILE="${others[$((a-1))]}"
            return 0
        fi
        case "$a" in
            *.gguf) [ -f "$a" ] && { LOCAL_FILE="$a"; return 0; } ;;
        esac
        # fall through: download target
    fi
    LOCAL_FILE=''
    MODEL_FILE_TARGET="$file"
}

# --- parallel phase (SDD D20): build leg + download leg -------------------
# Both legs run in the background; poll_download() renders the combined
# status line (~1 s tick) and fails fast on the first hard failure. The
# download's resume/Range/verify logic is unchanged (curl -C -); the build
# keeps the documented cmake commands (D9 arch, D10 freshness checked by
# the caller before build_start is ever called).
build_start() {
    # one variable per statement: 'local a=$x b=$a' expands $a before it is
    # set and set -u dies (D44)
    local arch="$CUDA_ARCH"
    if [ -z "$arch" ]; then
        if ! arch=$(detect_cuda_arch); then
            fail 'could not detect the CUDA architecture from nvidia-smi; pass --cuda-arch NNN (e.g. 61 for Pascal, 89 for Ada; the LINUX-PASCAL build uses an explicit list)' 2
        fi
        say "detected CUDA arch: $arch"
    fi
    local src="$REPO/third_party/llama.cpp"
    local bld="$REPO/build/llama-cuda"
    BUILD_CFG_LOG="$bld/setup-wizard-cmake-configure.log"
    BUILD_BLD_LOG="$bld/setup-wizard-cmake-build.log"
    BUILD_RC1="$bld/setup-wizard-rc1.tmp"
    BUILD_RC2="$bld/setup-wizard-rc2.tmp"
    rm -f "$BUILD_RC1" "$BUILD_RC2"
    ui_cmake_note
    (
        # shellcheck disable=SC2046
        cmake -S "$src" -B "$bld" -DGGML_CUDA=ON -DLLAMA_LAYER_STREAMING=ON \
            -DCMAKE_CUDA_ARCHITECTURES="$arch" -DCMAKE_BUILD_TYPE=Release $(ui_cmake_flags) \
            > "$BUILD_CFG_LOG" 2>&1
        echo "$?" > "$BUILD_RC1"
        cmake --build "$bld" --target llama-server --parallel "$(nproc 2>/dev/null || echo 4)" \
            > "$BUILD_BLD_LOG" 2>&1
        echo "$?" > "$BUILD_RC2"
    ) &
    BUILD_PID=$!
    ok "build started (configure log: $BUILD_CFG_LOG, build log: $BUILD_BLD_LOG)"
}

build_wait() {
    # blocking collector: waits for the leg, checks both stage rcs, prints
    # the log tail and fails 4 on any stage failure (same tails as
    # invoke_build). Sets BUILD_BIN on success.
    local bld="$REPO/build/llama-cuda"
    local bin="$bld/bin/llama-server"
    wait "$BUILD_PID" 2>/dev/null
    [ -f "$BUILD_RC1" ] || fail 'cmake configure did not report an exit code (log: '$BUILD_CFG_LOG')' 4
    local rc1; rc1=$(head -1 "$BUILD_RC1")
    if [ "$rc1" != 0 ]; then
        tail -50 "$BUILD_CFG_LOG" | sed 's/^/    /'
        fail "cmake configure failed (exit $rc1; full log: $BUILD_CFG_LOG)" 4
    fi
    [ -f "$BUILD_RC2" ] || fail 'cmake build did not report an exit code (log: '$BUILD_BLD_LOG')' 4
    local rc2; rc2=$(head -1 "$BUILD_RC2")
    if [ "$rc2" != 0 ]; then
        tail -50 "$BUILD_BLD_LOG" | sed 's/^/    /'
        fail "build failed (exit $rc2; full log: $BUILD_BLD_LOG)" 4
    fi
    [ -f "$bin" ] || fail 'build finished but '$bin' was not produced' 4
    ok "built $bin"
    BUILD_BIN="$bin"
}

build_kill() {
    # fail-fast / Ctrl-C: take the whole cmake tree (make/ninja descendants)
    if [ -n "${BUILD_PID:-}" ]; then
        pkill -TERM -P "$BUILD_PID" 2>/dev/null
        kill -TERM "$BUILD_PID" 2>/dev/null
        sleep 1
        pkill -KILL -P "$BUILD_PID" 2>/dev/null
        kill -KILL "$BUILD_PID" 2>/dev/null
    fi
}

download_start() {  # download_start DIR FILE
    local dir="$1" name="$2"
    DL_FILE="$dir/$name"
    DL_PART="$DL_FILE.part"
    DL_URL=$(model_url "$name")
    DL_MAXBYTES=0
    [ "$MAX_DL_MIB" -gt 0 ] && DL_MAXBYTES=$(( MAX_DL_MIB * 1048576 ))
    if [ "$SKIP_DOWNLOAD" = 1 ]; then fail '--skip-download set but no local model found (expected '$DL_FILE')' 5; fi
    command -v curl >/dev/null 2>&1 || fail 'curl is required for the download (install it: sudo apt install curl; manual: '$DL_URL')' 5
    say "model: downloading $name (the model is ${M_SIZES_GIB[$MI_IDX]} GiB) from Hugging Face"
    say "$DL_URL"
    if [ -s "$DL_PART" ]; then
        say "resuming: $(( $(stat -c %s "$DL_PART" 2>/dev/null || echo 0) / 1048576 )) MiB already in .part"
    fi
    if [ "$DL_MAXBYTES" -gt 0 ]; then say "(test hook: --max-download-mib $MAX_DL_MIB, stopping at $MAX_DL_MIB MiB)"; fi
    local auth=()
    if [ -n "$HF_TOKEN" ]; then auth=(-H "Authorization: Bearer $HF_TOKEN"); say '(using HF token from --hf-token/HF_TOKEN; never printed)'; fi
    say 'downloading ... (Ctrl-C aborts; partial data is kept for resume)'
    # curl's stderr goes to a log: the combined status line is the console
    # presentation, and the progress meter must not interleave it (measured
    # 2026-11-06, d20-parallel: the meter interleaved with the status line).
    DL_ERRLOG="${DL_PART}.curl-err.log"
    curl -fL -C - --retry 3 --retry-delay 5 ${auth[@]+"${auth[@]}"} -o "$DL_PART" "$DL_URL" 2> "$DL_ERRLOG" &
    DL_CURL_PID=$!
    DL_RC=0
}

poll_download() {
    # combined status line (~1 s tick) + fail-fast. Returns 0 when the
    # transfer completed, 2 when the --max-download-mib test hook tripped
    # (LOCAL_FILE is the .part, D33 semantics), or exits the wizard on a
    # hard failure of either leg.
    local t0 got btxt rc1f rc2f
    rc1f="${BUILD_RC1:-}"; rc2f="${BUILD_RC2:-}"
    # rc1f/rc2f are empty on the download-only path (build_start never ran);
    # '${...:-}' keeps 'set -u' happy (measured 2026-11-06: a bare $BUILD_RC2
    # died the wizard mid-download and orphaned the curl).
    t0=$(date +%s)
    while :; do
        if [ -z "$rc1f" ] && [ -z "$rc2f" ]; then
            # download-only path: the build was fresh or -SkipBuild
            btxt='not running (fresh or -SkipBuild)'
        elif [ -n "$rc2f" ] && [ -f "$rc2f" ]; then
            btxt='done'
        elif [ -n "$rc1f" ] && [ -f "$rc1f" ]; then
            btxt="building (cmake --build) ... $(( ( $(date +%s) - t0 ) / 60 )) min"
        else
            btxt="configuring ... $(( ( $(date +%s) - t0 ) / 60 )) min"
        fi
        got=$(stat -c %s "$DL_PART" 2>/dev/null || echo 0)
        printf '\r  build: %s   |   model: %s MiB downloaded      ' "$btxt" "$(( got / 1048576 ))"
        # fail-fast: a cmake stage exited nonzero
        if [ -n "$rc1f" ] && [ -f "$rc1f" ] && [ "$(head -1 "$rc1f")" != 0 ]; then
            printf '\n'; kill "$DL_CURL_PID" 2>/dev/null; wait "$DL_CURL_PID" 2>/dev/null
            build_kill; build_wait
        fi
        if [ -n "$rc2f" ] && [ -f "$rc2f" ] && [ "$(head -1 "$rc2f")" != 0 ]; then
            printf '\n'; kill "$DL_CURL_PID" 2>/dev/null; wait "$DL_CURL_PID" 2>/dev/null
            tail -50 "$BUILD_BLD_LOG" | sed 's/^/    /'
            fail "build failed (exit $(head -1 "$rc2f"); full log: $BUILD_BLD_LOG); the download was stopped (re-run resumes the .part)" 4
        fi
        # the test hook cap
        if [ "$DL_MAXBYTES" -gt 0 ] && [ "$got" -ge "$DL_MAXBYTES" ]; then
            kill "$DL_CURL_PID" 2>/dev/null
            wait "$DL_CURL_PID" 2>/dev/null
            got=$(stat -c %s "$DL_PART" 2>/dev/null || echo 0)
            if [ "$got" -gt "$DL_MAXBYTES" ]; then truncate -s "$DL_MAXBYTES" "$DL_PART"; got=$DL_MAXBYTES; fi
            printf '\n'
            warn "test hook stopped transfer at $(( got / 1048576 )) MiB (the model is ${M_SIZES_GIB[$MI_IDX]} GiB)"
            say 'leaving .part in place to verify resume; NOT renaming to the final name.'
            LOCAL_FILE="$DL_PART"
            return 2
        fi
        # curl finished?
        if ! kill -0 "$DL_CURL_PID" 2>/dev/null; then
            wait "$DL_CURL_PID"
            DL_RC=$?
            break
        fi
        sleep 1
    done
    printf '\n'
    if [ "$DL_RC" -ne 0 ]; then
        [ -f "$DL_ERRLOG" ] && tail -10 "$DL_ERRLOG" | sed 's/^/    /'
        fail "download failed (curl exit $DL_RC; manual: $DL_URL; log: $DL_ERRLOG); re-run resumes the .part" 5
    fi
    return 0
}

download_finalize() {
    # integrity + rename (unchanged from the original download tail)
    local file="$DL_FILE" part="$DL_PART"
    local got; got=$(stat -c %s "$part" 2>/dev/null || echo 0)
    [ "$got" -gt 0 ] || fail 'download produced an empty file' 5
    # a file of identical size is verified byte-identical before rename
    if [ -f "$file" ]; then
        local a b
        a=$(sha256sum "$file" | awk '{print $1}')
        b=$(sha256sum "$part" | awk '{print $1}')
        if [ "$a" = "$b" ]; then rm -f "$file"; else fail 'existing file has a different sha-256; manual check needed' 5; fi
    fi
    mv "$part" "$file"
    ok "model ready: $file"
    LOCAL_FILE="$file"
}

download_model() {  # download_model DIR: every missing file of the entry, one after the other; 2 = the test hook stopped it
    local dir="$1" f rc
    for f in $(model_missing "$dir"); do
        download_start "$dir" "$f"
        poll_download
        rc=$?
        [ "$rc" = 0 ] || return "$rc"
        download_finalize
    done
    LOCAL_FILE="$dir/${M_FILES[$MI_IDX]}"
}

download_mmproj() {
    # VOD-6: fetch the vision projector with the model (same repo, curl -C - resume, token as for the
    # model), synchronously: it is 0.84 GiB, the combined status line is for the model. Nothing to do
    # without vision or when the file is there already.
    [ "$VISION" = 1 ] && [ -n "$MMPROJ_PATH" ] || return 0
    if [ -f "$MMPROJ_PATH" ]; then ok "projector: $MMPROJ_PATH"; return 0; fi
    local mm_repo="${M_MMPROJ_REPOS[$MI_IDX]:-${M_REPOS[$MI_IDX]}}"
    local url="https://huggingface.co/${mm_repo}/resolve/main/${M_MMPROJ[$MI_IDX]}"
    if [ "$DRY_RUN" = 1 ]; then
        say "(dry-run: not downloading the projector ${M_MMPROJ[$MI_IDX]} from ${mm_repo})"
        return 0
    fi
    [ "$SKIP_DOWNLOAD" = 1 ] && fail '--skip-download set but no local projector found (expected '"$MMPROJ_PATH"')' 5
    command -v curl >/dev/null 2>&1 || fail "curl is required for the download (install it: sudo apt install curl; manual: $url)" 5
    mkdir -p "$(dirname "$MMPROJ_PATH")" || fail "cannot create $(dirname "$MMPROJ_PATH")" 1
    say "projector: downloading ${M_MMPROJ[$MI_IDX]} ($(( ${M_MMPROJ_BYTES[$MI_IDX]} / 1048576 )) MiB) from Hugging Face"
    local auth=()
    if [ -n "$HF_TOKEN" ]; then auth=(-H "Authorization: Bearer $HF_TOKEN"); fi
    local part="$MMPROJ_PATH.part"
    curl -fL -C - --retry 3 --retry-delay 5 ${auth[@]+"${auth[@]}"} -o "$part" "$url" || fail "projector download failed (manual: $url); re-run resumes the .part" 5
    [ -s "$part" ] || fail 'projector download produced an empty file' 5
    mv "$part" "$MMPROJ_PATH"
    ok "projector ready: $MMPROJ_PATH"
}

wait_build() {
    # collect the build leg after the download finished (a download failure
    # has already exited 5 with the build killed)
    [ -n "${BUILD_PID:-}" ] || return 0
    build_wait
}

check_disk() {
    # SDD 4.1: disk >= model size + 15 GiB, confirm to proceed (default no)
    local dir="${1:-$LOCAL_FILE}"
    local need_gib=$(( ${M_SIZES_GIB_INT[$MI_IDX]} + 15 ))
    local avail_k
    avail_k=$(df --output=avail -k "$dir" 2>/dev/null | tail -1 | tr -d ' ')
    [ -z "$avail_k" ] && return 0
    local avail_gib=$(( avail_k / 1048576 ))
    if [ "$avail_gib" -lt "$need_gib" ]; then
        warn "disk has $avail_gib GiB free, the model plus build wants ~$need_gib GiB"
        if ! confirm 'proceed anyway?' n; then
            fail 'aborted: not enough disk space' 6
        fi
    fi
}

# --- GPU selection (SDD D30) -------------------------------------------------
# A machine with several cards: list them with their free memory, let the user pick the ones that have room, and build the
# command from the choice. One card -> --device CUDAn (as before); two or more -> --gpu-instances N: one complete server
# instance per card inside the one process (measured on 2 x GTX 1070, Linux; the 8g profile R7 only). --gpus LIST skips
# the menu. SETUP_WIZARD_GPUS replaces nvidia-smi for testing: lines "index|name|total MiB|free MiB".
gpu_table() {
    if [ -n "${SETUP_WIZARD_GPUS:-}" ]; then printf '%s\n' "$SETUP_WIZARD_GPUS"; return 0; fi
    nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader,nounits 2>/dev/null |
        awk -F', *' 'NF >= 4 { printf "%s|%s|%s|%s\n", $1, $2, $3, $4 }'
}

# MiB that must be free on a card for the row: 96% of the card size the row was measured on (the 8g run peaks at 7,801 MiB)
gpu_need_free() {
    case "$1" in full) echo 21626 ;; 16g) echo 9830 ;; 8g) echo 7864 ;; *) echo 0 ;; esac
}

# gpu_parse_selection INPUT VRAM: INPUT = card numbers separated by commas or spaces (3 or CUDA3), or 'all' (every card with room).
# Returns 0 and sets GPU_SEL (comma list, ascending) and GPU_COUNT; otherwise prints the reason to stderr and returns 1.
gpu_parse_selection() {
    local in="${1//,/ }" vram="$2" need tbl tok line free idx name tot picked=' '
    need=$(gpu_need_free "$vram"); tbl=$(gpu_table)
    [ -n "$tbl" ] || { echo '  (no GPU list: nvidia-smi unavailable)' >&2; return 1; }
    if [ "${in,,}" = all ]; then
        in=''
        while IFS='|' read -r idx name tot free; do
            [ -n "$idx" ] && [ "$free" -ge "$need" ] && in="$in $idx"
        done <<< "$tbl"
        [ -n "$in" ] || { echo "  (no card has $need MiB free)" >&2; return 1; }
    fi
    [ -n "${in// /}" ] || { echo '  (no card chosen)' >&2; return 1; }
    for tok in $in; do
        tok=${tok#CUDA}; tok=${tok#cuda}
        [[ "$tok" =~ ^[0-9]+$ ]] || { echo "  (not a card number: $tok)" >&2; return 1; }
        tok=$((10#$tok))
        line=$(printf '%s\n' "$tbl" | awk -F'|' -v i="$tok" '$1 != "" && $1 + 0 == i { print; exit }')
        [ -n "$line" ] || { echo "  (no GPU with number $tok)" >&2; return 1; }
        free=${line##*|}
        [ "$free" -ge "$need" ] || { echo "  (card $tok has only $free MiB free; the $vram row needs $need MiB)" >&2; return 1; }
        case "$picked" in *" $tok "*) continue ;; esac
        picked="$picked$tok "
    done
    GPU_SEL=$(printf '%s\n' $picked | sort -n | paste -sd, -)
    GPU_COUNT=$(printf '%s\n' $picked | grep -c .)
    return 0
}

# the card part of the server command line: '--gpu-instances N' for two or more chosen cards; for one card '--device CUDA0',
# because the script exports CUDA_VISIBLE_DEVICES=<card> (SDD D45) and the one visible card is CUDA0 inside the process
gpu_run_flags() {
    if [ "${GPU_COUNT:-1}" -ge 2 ]; then echo "--gpu-instances $GPU_COUNT"; else echo "--device CUDA0"; fi
}

# select_gpus VRAM: for a row that pins a card (R_DEVICE). --gpus wins, then --device; with 2+ cards in the machine and an
# interactive run the menu lists them. Non-interactive without --gpus keeps the automatic single-card pick (SDD D17).
# Sets GPU_SEL / GPU_COUNT / DEVICE (the first chosen card, which the D12 check and the one-card path read).
select_gpus() {
    local vram="$1" tbl n idx name tot free need mark def a
    if [ -n "$GPUS" ]; then
        gpu_parse_selection "$GPUS" "$vram" || fail "--gpus $GPUS: these cards cannot be used (see above)" 2
    elif [ -n "$DEVICE" ]; then
        return 0
    else
        tbl=$(gpu_table); n=$(printf '%s\n' "$tbl" | grep -c .)
        [ "$n" -ge 2 ] || return 0
        [ "$NI" = 1 ] && return 0
        need=$(gpu_need_free "$vram")
        def=$(resolve_gpu_index "$vram" 2>/dev/null)
        say "GPUs in this machine (free memory now; the $vram row needs $need MiB free on each card it uses):"
        while IFS='|' read -r idx name tot free; do
            [ -n "$idx" ] || continue
            if [ "$free" -ge "$need" ]; then mark='has room'; else mark="NOT ENOUGH free memory (needs $need MiB)"; fi
            printf '    %s) CUDA%s  %-26s %6s MiB free / %6s MiB   %s\n' "$idx" "$idx" "$name" "$free" "$tot" "$mark" >&2
        done <<< "$tbl"
        say 'run on: one number = one card (--device); several numbers (e.g. 0 1) or all = ONE llama-server process with one model context per card (--gpu-instances)'
        while :; do
            printf '  Cards (default %s) ' "$def" >&2
            read -r a || a=''
            a="${a:-$def}"
            gpu_parse_selection "$a" "$vram" || continue
            if [ "$GPU_COUNT" -ge 2 ] && ! multi_card_row "$R_ID"; then
                echo "  (several cards are offered for the 8g profile only; recipe $R_ID runs on one card)" >&2; continue
            fi
            break
        done
    fi
    if [ "$GPU_COUNT" -ge 2 ] && ! multi_card_row "$R_ID"; then
        fail "several cards (--gpus $GPUS) are measured for the 8g profile (recipes R7 and R10) only; the chosen recipe is $R_ID" 2
    fi
    DEVICE="${GPU_SEL%%,*}"
    if [ "$GPU_COUNT" -ge 2 ]; then
        say "cards CUDA${GPU_SEL//,/, CUDA}: one llama-server process (one port) with one model context per card (--gpu-instances $GPU_COUNT), $GPU_COUNT request slots in total, each card with its own context window"
        if [ "$R_ID" = R10 ]; then
            say 'measured with the Qwen4 UD-Q3_K_XL build on 2 x GTX 1070 (Linux): two agent sessions at once to 245k tokens each; the offered builds and Windows are not measured with several cards'
        else
            say 'measured with the qwen36 Q5_K_XL build on 2 x GTX 1070 (Linux): two requests at once decode ~48-57 tok/s together (one card: ~37-50), two 262k prompts at once fit; other models, quants and Windows are not measured with several cards'
        fi
        say 'needs a server build that has --gpu-instances (it is in this repository since pull request 34; an older checkout refuses the flag)'
    fi
}

# --- steps 6-8: recipe, emission, start (SDD 4.6/4.7) ------------------------
pick_recipe() {
    # D20: recipe selection is part of the settings phase (no step number).
    say 'recipe (measured rows only):'
    # SDD D19: the rows were measured on each model's Default quant; picking
    # the alt build runs the row's flags against a file nobody measured.
    if [ -z "$VRAM" ]; then
        VRAM=$(ask_choice 'VRAM target?' 'full' 'full' '16g' '8g')
    fi
    if [ -z "$CONTEXT" ]; then
        CONTEXT=$(ask_choice 'Context size?' '262k' '262k' '128k')
    fi
    if ! recipe_for "${M_KEYS[$MI_IDX]}" "$VRAM" "$CONTEXT" "${M_QUANTS[$MI_IDX]}"; then
        recipe_avail "${M_KEYS[$MI_IDX]}"
        fail 'no measured recipe for the chosen model/quant/VRAM/context (rows above are the available combinations; the wizard only emits measured rows)' 3
    fi
    # SDD D21/D19: a fallback row (the model's default quant) was measured on another file
    if [ "${R_CLASS_FALLBACK:-0}" = 1 ]; then
        # SDD D24: the shared 8g MoE profile, measured on another model
        warn "row $R_ID is the shared 8g profile of every MoE model (measured on qwen36 / $R_QUANT); applied to ${M_KEYS[$MI_IDX]} / ${M_QUANTS[$MI_IDX]} (${M_FILES[$MI_IDX]}) - its speed/VRAM numbers are for the measured model"
        # SDD D25 (2026-11-09): the owner's own run of this model through the shared profile
        if [ "${M_KEYS[$MI_IDX]}" = apex35 ] && [ "${M_QUANTS[$MI_IDX]}" = q5k_m ] && [ "$VRAM" = 8g ]; then
            say "measured on ${M_FILES[$MI_IDX]} with this row (owner, 8 GiB card, Linux): prompt 51,885 tokens at 537.42 t/s (96.5 s), 1,400 generated tokens at 30.88 t/s (32.39 ms per token)"
        fi
    elif [ "$R_QUANT" != "${M_QUANTS[$MI_IDX]}" ]; then
        warn "row $R_ID was measured on quant $R_QUANT; you chose ${M_QUANTS[$MI_IDX]} (${M_FILES[$MI_IDX]}) - its speed/VRAM numbers are for $R_QUANT"
    fi
    say "recipe $R_ID: $R_MEASURED"
    [ -n "$R_NOTE" ] && say "note: $R_NOTE"
    # SDD D30: which cards (menu with the free memory of each, or --gpus / --device)
    if [ -n "$R_DEVICE" ]; then select_gpus "$VRAM"; elif [ -n "$GPUS" ]; then warn "--gpus is ignored: recipe $R_ID does not pin a card"; fi
    card_count_flags
    if [ "${M_KEYS[$MI_IDX]}" = qwen4 ] && [ -z "$MODEL_FILE" ]; then
        local ram_gib
        ram_gib=$(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo 2>/dev/null)
        [ -n "$ram_gib" ] && [ "$ram_gib" -lt "${M_SIZES_GIB_INT[$MI_IDX]}" ] && \
            warn "this build is ${M_SIZES_GIB[$MI_IDX]} GiB and the machine has $ram_gib GiB of RAM: the server will read parts of the model from disk while it runs (not measured)"
    fi
    # D12: warning only, threshold by VRAM target. D17: device-pinned rows
    # check the card they will actually use, not nvidia-smi's first line.
    local gpu_mib need=0 card='a 24 GiB card' gpu_line="$GPU_LINE"
    if [ -n "$R_DEVICE" ]; then
        local dev; dev=$(resolve_gpu_index "$VRAM")
        local mibs; mibs=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null)
        local sel; sel=$(echo "$mibs" | sed -n "$((dev + 1))p")
        [ -n "$sel" ] && gpu_line="$sel"
    fi
    gpu_mib=$(echo "$gpu_line" | sed -n 's/^[^,]*,\s*\([0-9,]*\)\s*MiB.*/\1/p' | tr -d ',')
    case "$VRAM" in
        full) need=22528 ;;
        16g)  need=10240 ;;
        8g)   need=8192 ;;
    esac
    if multi_card_row "$R_ID"; then card='an 8 GiB card (GTX 1070)'; fi
    if [ -n "$gpu_mib" ] && [ "$gpu_mib" -gt 0 ] && [ "$gpu_mib" -lt "$need" ]; then
        warn "GPU has $gpu_mib MiB; row $R_ID was measured on $card (SDD D12: warning only, the server's memory guard fails loudly)"
    fi
}

# SDD D17: CUDA index for device-pinned rows (R5/R7). --device N (DEVICE)
# wins; otherwise auto: full -> largest card, 16g/8g -> smallest card at or
# above the row minimum (10240/8192 MiB), else the smallest card (the D12
# warning then fires). Pure: echoes the index (the --device option wins).
# NOTE: no global cache - callers invoke it via $(...) subshells, where
# global assignments would die with the subshell (measured 2026-11-05).
resolve_gpu_index() {
    local vram="$1"
    if [ -n "$DEVICE" ]; then echo "$DEVICE"; return 0; fi
    local need=0
    case "$vram" in 16g) need=10240 ;; 8g) need=8192 ;; esac
    local rows
    rows=$(nvidia-smi --query-gpu=index,memory.total --format=csv,noheader 2>/dev/null)
    if [ -z "$rows" ]; then
        say 'nvidia-smi unavailable; pinning --device CUDA0 (override with --device N)' >&2
        echo 0; return 0
    fi
    local count=0 largest='' largest_mib=0 smallest='' smallest_mib=0 fit='' fit_mib=0
    local idx mib
    while IFS=',' read -r idx mib; do
        idx=${idx//[!0-9]/}; mib=${mib//[!0-9]/}
        [ -z "$idx" ] && continue
        count=$((count + 1))
        if [ -z "$largest" ] || [ "$mib" -gt "$largest_mib" ] || { [ "$mib" -eq "$largest_mib" ] && [ "$idx" -lt "$largest" ]; }; then largest=$idx; largest_mib=$mib; fi
        if [ -z "$smallest" ] || [ "$mib" -lt "$smallest_mib" ] || { [ "$mib" -eq "$smallest_mib" ] && [ "$idx" -lt "$smallest" ]; }; then smallest=$idx; smallest_mib=$mib; fi
        if [ "$need" -gt 0 ] && [ "$mib" -ge "$need" ] && { [ -z "$fit" ] || [ "$mib" -lt "$fit_mib" ] || { [ "$mib" -eq "$fit_mib" ] && [ "$idx" -lt "$fit" ]; }; }; then fit=$idx; fit_mib=$mib; fi
    done <<< "$rows"
    local pick=0 why=''
    if [ "$count" -gt 1 ]; then
        if [ "$vram" = full ]; then pick=$largest; why="largest card, ${largest_mib} MiB"
        elif [ -n "$fit" ]; then pick=$fit; why="smallest card >= ${need} MiB, ${fit_mib} MiB"
        else pick=$smallest; why="smallest card, ${smallest_mib} MiB (below the row minimum)"; fi
        # >&2: the index goes to stdout for command substitution (D17)
        say "multi-GPU system: pinning --device CUDA$pick ($why; override with --device N)" >&2
    else
        pick=$largest
    fi
    echo "$pick"
}

git_short() {
    local h
    h=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null | head -1)
    [ -n "$h" ] || h='unknown'
    echo "$h"
}

emit_run_script() {
    step 'Emit run-server.sh'
    local bind="$BIND"
    [ -z "$bind" ] && bind="$R_BIND"
    [ -z "$PORT" ] && PORT=8090   # D22: the settings phase normally fills PORT; this keeps the emitter self-contained
    local out="$REPO/run-server.sh" last="$REPO/run-server.last.sh"
    local log="$REPO/build/llama-cuda/server-$R_ID.log"
    # --dry-run writes nothing (found 2026-12-17: the move ran in a dry-run too and took run-server.sh away)
    if [ -f "$out" ] && [ "$DRY_RUN" != 1 ]; then mv "$out" "$last"; say "previous run-server.sh saved as run-server.last.sh"; fi
    local secnote=''
    if [ "$bind" = '0.0.0.0' ]; then
        secnote="# NOTE: this recipe binds 0.0.0.0 (measured that way). If you do not need the server on
# the network, change --host 0.0.0.0 to --host 127.0.0.1 (see docs/guide/USAGE.md section 5)."
    fi
    local note=''
    [ -n "$R_NOTE" ] && note="# NOTE: $R_NOTE"
    local gs; gs=$(git_short)
    local date; date=$(date +%F)
    {
        echo '# run-server.sh - generated by setup.sh on '$date
        echo "# Recipe $R_ID (measured: $R_MEASURED)"
        echo "# Model: $LOCAL_FILE"
        echo "# Wizard: $gs  |  regenerate: ./setup.sh"
        [ -n "$note" ] && echo "$note"
        [ -n "$secnote" ] && echo "$secnote"
        case "$R_ID" in
        R5|R6|R7|R9|R10) echo "# The measured command of this recipe had --hybrid-moe-prefill-free-all (a pass threw the expert cache away); the wizard removed it, so experts on the card are kept and reused, and the pass is prepared after every request (SDD D44). Add the flag to go back." ;;
    esac
    case "$R_ID: ${R_FLAGS_OUT:-$R_FLAGS} " in
            R11:*) ;;
            *' -ctk q5_0 '*) echo "# KV cache: q5_0, the wizard default (SDD D43). The speeds in this recipe's measured line were taken with q8_0; to go back, replace q5_0 with q8_0 in the command below." ;;
        esac
        case " ${R_FLAGS_OUT:-$R_FLAGS} " in
            *' --hybrid-moe-pool '*) echo '# --hybrid-moe-pool was added by the wizard (SDD D39); the measured command of this recipe did not have it. Delete it from the command below to go back to expert copies per pass.' ;;
        esac
        echo
        echo 'set -u'
        echo 'set -o pipefail'
        echo "EXE=\"$BUILD_BIN\""
        echo "MODEL=\"$LOCAL_FILE\""
        if [ "$VISION" = 1 ]; then
            echo "MMPROJ=\"$MMPROJ_PATH\""
            echo '# vision (not part of the measured row): --mmproj-on-demand keeps the projector (~0.84 GiB) in host RAM and on the GPU only while a request'\''s images are encoded (docs/plans/vision-on-demand-results.md). For a text-only server remove `--mmproj "$MMPROJ" --mmproj-on-demand` below.'
            case "$R_ID:${M_KEYS[$MI_IDX]}" in *:qwen36|*:apex35) ;; R10:qwen4) echo '# vision on Qwen4 had a short check only (2 x GTX 1070, Linux, UD-Q3_K_XL: one photo read correctly, alone and after a 24k-token prompt). Other builds and cards: the first image request is the test.' ;; *) echo '# vision on this model is NOT measured: --mmproj-on-demand was measured on Qwen3.6-35B-A3B only (apex35 shares its architecture). The first image request on this model is the test; to go back to text only, remove the two vision flags below.' ;; esac
        fi
        echo "PORT=$PORT"
        echo "LOG=\"$log\""
        # SDD D28: a default cap on the length of one response. -n is the limit for a request that names none of its own
        # (a request that sends max_tokens overrides it); a recipe that already sets -n keeps its own.
        local has_predict=0
        has_predict_flag "${R_FLAGS_OUT:-$R_FLAGS}" && has_predict=1
        if [ "$has_predict" = 0 ]; then
            echo '# max new tokens per response (-n) for a request that sets no max_tokens of its own: 65000. Raise it here if you need longer answers.'
            echo 'MAX_TOKENS=65000'
        fi
        # SDD D28 (reasoning budget): a default cap on the thinking tokens of one response. --reasoning-budget is the server's default for a request that names no reasoning_budget_tokens of its own.
        echo '# reasoning budget (--reasoning-budget) for a request that sets no reasoning_budget_tokens of its own: 12000. Raise it here if you need more thinking tokens.'
        echo 'REASONING_BUDGET=12000'
        if [ -n "$R_ENV" ]; then
            echo "# env (row $R_ID, verbatim): $R_ENV"
            echo "export $R_ENV"
        fi
        if [ -n "$R_DEVICE" ] && [ "${GPU_COUNT:-1}" -ge 2 ]; then
            echo "# GPUs chosen in the wizard (SDD D30): CUDA${GPU_SEL//,/, CUDA}. --gpu-instances $GPU_COUNT runs one complete server instance on each of the first $GPU_COUNT visible cards; the numbers are nvidia-smi's (PCI bus order); -np is per instance."
            echo 'export CUDA_DEVICE_ORDER=PCI_BUS_ID'
            echo "export CUDA_VISIBLE_DEVICES=$GPU_SEL"
        elif [ -n "$R_DEVICE" ]; then
            # SDD D45: one card. --device alone only picks the card the model goes on; the CUDA backend still starts on every
            # card it can see and keeps a context of ~84 MiB on each (measured: GTX 1070, nvidia-smi). CUDA_VISIBLE_DEVICES
            # hides the other cards; the index is nvidia-smi's, so the order is set to PCI bus order.
            local one_card; one_card=$(resolve_gpu_index "$VRAM")
            echo "# One card (SDD D45): CUDA_VISIBLE_DEVICES=$one_card hides the other cards from the server, so it keeps no CUDA context on them (--device alone leaves ~84 MiB on each). The number is nvidia-smi's (PCI bus order); inside the process this card is CUDA0, hence --device CUDA0. To run on another card change the number here."
            echo 'export CUDA_DEVICE_ORDER=PCI_BUS_ID'
            echo "export CUDA_VISIBLE_DEVICES=$one_card"
        fi
        echo 'mkdir -p "$(dirname "$LOG")"'
        local flags="${R_FLAGS_OUT:-$R_FLAGS}"
        [ -n "$R_DEVICE" ] && flags="$flags $(gpu_run_flags)"
        [ "$D22_ADDED_INT8" = 1 ] && echo '# D22: --lm-prefill-attn-int8 was ADDED for this card (compute capability <= 6.1, Pascal or lower): the pass flash attention takes the int8 Q.K^T tile, an approximation of the exact kernel (see the help text of --lm-prefill-attn-int8). Remove it for exact arithmetic.'
        local n_arg=''
        local reasoning_arg='--reasoning-budget "$REASONING_BUDGET" '
        if [ "$has_predict" = 0 ]; then
            echo 'echo "max new tokens per response: $MAX_TOKENS (-n). Edit MAX_TOKENS at the top of this script if you need more (a request that sets max_tokens itself overrides it)."'
            n_arg='-n "$MAX_TOKENS" '
        fi
        echo 'echo "reasoning budget: $REASONING_BUDGET (--reasoning-budget). Edit REASONING_BUDGET at the top of this script if you need more thinking tokens (a request that sets reasoning_budget_tokens itself overrides it)."'
        echo "\"\$EXE\" -m \"\$MODEL\" --host $bind --port \"\$PORT\" $n_arg$reasoning_arg$flags 2>&1 | tee \"\$LOG\""
        echo
        echo '# stop: Ctrl-C in this console.  Health: curl http://127.0.0.1:'"$PORT"'/health'
        echo '# Pong test (USAGE.md section 5):'
        echo '# curl http://127.0.0.1:'"$PORT"'/v1/chat/completions -H "Content-Type: application/json" \'
        echo "#   -d '{\"model\":\"qwen3.6-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly one word: pong\"}],\"max_tokens\":64,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}'"
    } > /tmp/.run-server.sh.out.$$
    if [ "$DRY_RUN" = 1 ]; then
        say '(dry-run: would write '$out')'
        sed 's/^/    /' /tmp/.run-server.sh.out.$$
        rm -f /tmp/.run-server.sh.out.$$
        return 0
    fi
    mv /tmp/.run-server.sh.out.$$ "$out"
    chmod +x "$out"
    ok "wrote $out"
}

start_server_now() {
    local script="$REPO/run-server.sh"
    if [ "$NO_START" = 1 ]; then say '(not starting: --no-start)'; return 0; fi
    if [ "$DRY_RUN" = 1 ]; then say '(dry-run: not starting)'; return 0; fi
    if confirm 'Start the server now?' n; then
        say 'starting server (Ctrl-C stops it here and in the server)...'
        bash "$script"
        local rc=$?
        [ "$rc" -ne 0 ] && warn "server exited with code $rc (log tail below)"
        local log="$REPO/build/llama-cuda/server-$R_ID.log"
        [ -f "$log" ] && tail -10 "$log" | sed 's/^/    /'
        return 0
    fi
    ok 'done. Run it any time with: bash ./run-server.sh'
}

# SDD D28: does a flag string already set the per-response token limit (-n / --n-predict / --predict)? Pure: returns 0 / 1.
has_predict_flag() {
    case " $1 " in *' -n '*|*' --n-predict '*|*' --predict '*|*' -n='*|*' --n-predict='*|*' --predict='*) return 0 ;; esac
    return 1
}

# --- main --------------------------------------------------------------------
echo
echo '  poormansllama setup wizard (Linux)'
echo

# D20: Ctrl-C in the parallel phase must stop both legs; the .part stays for
# resume. (The terminal already signals the whole process group; this is the
# safety net for the build subshell's children.)
on_interrupt() {
    [ -n "${BUILD_PID:-}" ] && { kill "$BUILD_PID" 2>/dev/null; pkill -P "$BUILD_PID" 2>/dev/null; }
    [ -n "${DL_CURL_PID:-}" ] && kill "$DL_CURL_PID" 2>/dev/null
    printf '\n'
    fail '[aborted by user]' 6
}
trap on_interrupt INT TERM

# EXIT net: if the wizard dies MID-DOWNLOAD for any reason (an internal error,
# a refusal, Ctrl-C handled elsewhere), the background curl must not be left
# orphaned (measured 2026-11-06: a set -u death left curl running for 97 s).
cleanup_download() {
    if [ -n "${DL_CURL_PID:-}" ] && kill -0 "$DL_CURL_PID" 2>/dev/null; then
        kill "$DL_CURL_PID" 2>/dev/null
    fi
}
trap cleanup_download EXIT

check_env
if [ ${#ENV_BAD[@]} -gt 0 ]; then
    install_missing
    check_env
fi
for b in "${ENV_BAD[@]:-}"; do
    [ -n "$b" ] || continue
    if [ "$b" = nvidia-smi ]; then
        warn 'no NVIDIA GPU/driver found. Install the driver first: https://www.nvidia.com/Download/index.aspx'
        fail 'NVIDIA driver/GPU required (not auto-installed)' 2
    fi
done

invoke_clone

if [ -n "$MODEL_FILE" ] && [ -z "$MODEL" ] && { [ "$SKIP_MODEL" != 1 ] || [ -n "$MODEL" ]; }; then
    : # MODEL_FILE without MODEL is refused below unless the no-ask shape holds
fi
if [ "$SKIP_MODEL" = 1 ] && [ -z "$MODEL" ]; then
    # AC-5 shape: env + clone + build only, nothing to ask. Sequential build:
    # there is no download leg to run in parallel with.
    invoke_build
    ok "done: environment + repository + build (model/recipe steps skipped: --skip-model without --model)"
    ok "next: re-run with --model qwen38|qwen36|flint|apex35|qwen4 to pick a recipe and emit run-server.sh"
    exit 0
fi
if [ -n "$MODEL_FILE" ] && [ -z "$MODEL" ]; then
    fail '--model-file requires --model (qwen38|qwen36|flint|apex35|qwen4) for recipe selection' 1
fi

# --- settings (SDD D20): every question BEFORE the heavy work --------------
step 'Settings (asked before the build and the download)'
# the VRAM target is asked before the model: it decides which builds are offered (an 8g card gets no Q8 build)
if [ -z "$VRAM" ]; then
    VRAM=$(ask_choice 'VRAM target?' 'full' 'full' '16g' '8g')
fi
pick_model
if [ "$SKIP_MODEL" = 1 ]; then
    LOCAL_FILE="${MODEL_DIR:-${M_DIRS[$MI_IDX]}}/${M_FILES[$MI_IDX]}"
    warn "--skip-model: assuming the model is at $LOCAL_FILE (not checked)"
else
    resolve_model_file
    # disk check needs the model size; it runs here, before the download
    check_disk "${MODEL_DIR:-${M_DIRS[$MI_IDX]}}"
fi
pick_recipe

# D22-C: the server port, asked with the other settings (before the heavy
# work). Default 8090; an explicit --port skips the question.
if [ -z "$PORT" ]; then
    if [ "$NI" = 1 ]; then
        PORT=8090
    else
        local_port=''
        while :; do
            printf '  Server port? ' >&2
            read -r local_port || local_port=''
            local_port="${local_port:-8090}"
            if [[ "$local_port" =~ ^[0-9]+$ ]] && [ "$local_port" -ge 1 ] && [ "$local_port" -le 65535 ]; then
                PORT="$local_port"; break
            fi
            printf '  (port must be a number 1-65535; got %s)\n' "$local_port" >&2
        done
    fi
fi

# VOD-6: vision support. The projector is fetched from the SAME Hugging Face repo as the model file and
# the emitted command gets --mmproj "$MMPROJ" --mmproj-on-demand (the projector then sits in host RAM
# and on the GPU only while a request's images are encoded). Default yes; --no-vision suppresses the
# question; --mmproj-file uses a local projector.
VISION=0
MMPROJ_PATH=''
if [ -n "$MMPROJ_FILE" ]; then
    [ "$NO_VISION" = 1 ] && fail '--mmproj-file and --no-vision contradict each other' 1
    vision_offered || fail "--mmproj-file: vision is not offered for ${M_KEYS[$MI_IDX]} / recipe $R_ID (no projector is published for this model, or the recipe already carries --mmproj)" 1
    [ -f "$MMPROJ_FILE" ] || fail "--mmproj-file does not exist: $MMPROJ_FILE" 1
    VISION=1
    MMPROJ_PATH="$MMPROJ_FILE"
    ok "vision: $MMPROJ_FILE (--mmproj-file)"
elif vision_offered && [ "$NO_VISION" != 1 ]; then
    if [ "$SKIP_MODEL" = 1 ]; then
        say 'vision: skipped with --skip-model (no download; pass --mmproj-file to use a local projector)'
    elif confirm "Vision support? Also fetches the projector ${M_MMPROJ[$MI_IDX]} ($(( ${M_MMPROJ_BYTES[$MI_IDX]} / 1048576 )) MiB) from ${M_MMPROJ_REPOS[$MI_IDX]:-${M_REPOS[$MI_IDX]}}$([ -n "${M_MMPROJ_REPOS[$MI_IDX]}" ] && echo " (a separate repo: the model's own repo publishes none)" || echo " (the model's repo)"); it is parked in host RAM between image requests" y; then
        VISION=1
        mm_dir="${MODEL_DIR:-${M_DIRS[$MI_IDX]}}"
        [ -n "$MODEL_FILE" ] && mm_dir="$(dirname "$MODEL_FILE")"
        MMPROJ_PATH="$mm_dir/${M_MMPROJ[$MI_IDX]}"
        if [ -f "$MMPROJ_PATH" ]; then ok "projector: $MMPROJ_PATH"; else say "projector: $MMPROJ_PATH (downloaded in the parallel phase)"; fi
    else
        say 'vision: off - the server will not accept images (run the wizard again to add it)'
    fi
elif [ -n "${M_MMPROJ[$MI_IDX]}" ] && ! vision_offered; then
    say 'vision: not offered for this recipe (it already carries --mmproj)'
elif [ -z "${M_MMPROJ[$MI_IDX]}" ] && [ "$NO_VISION" != 1 ] && [ -z "$MMPROJ_FILE" ]; then
    say "vision: not available for ${M_KEYS[$MI_IDX]} (no vision projector is published for it; pass --mmproj-file to use your own)"
fi

# D22-A/B: complete the row's flags (pure; see complete_row_flags). The
# compute capability is for the card the run will use; on failure the row
# is emitted as measured (the int8 tile is a performance approximation, not
# a correctness requirement).
GPU_CC=''
if GPU_CC=$(detect_gpu_arch); then
    say "card compute capability: $GPU_CC"
else
    say 'compute capability unavailable (nvidia-smi); the row flags stay as measured (no D22 additions)'
fi
R_FLAGS_OUT=$(complete_row_flags "$R_FLAGS" "$R_ENV" "$GPU_CC" "$VISION" "$R_AS_MEASURED")
# the note is about the flag being ADDED (the subshell above cannot set
# globals): present in the output and absent from the measured row
D22_ADDED_INT8=0
case "$R_FLAGS_OUT" in *'--lm-prefill-attn-int8'*)
    case "$R_FLAGS" in *'--lm-prefill-attn-int8'*) ;; *) D22_ADDED_INT8=1 ;; esac ;;
esac

# --- parallel phase (SDD D20): build leg and download leg ------------------
BUILD_BIN="$REPO/build/llama-cuda/bin/llama-server"
build_needed=1
if [ "$SKIP_BUILD" = 1 ]; then
    build_needed=0
    say '(skipped: --skip-build)'
elif [ "$FULL_BUILD" != 1 ] && binary_fresh "$REPO" "$BUILD_BIN"; then
    build_needed=0
    ok "build skipped (binary newer than sources): $BUILD_BIN"
fi

if [ "$DRY_RUN" = 1 ]; then
    # dry-run: no processes. Same command text as the sequential build.
    if [ "$build_needed" = 1 ]; then
        if [ -z "$CUDA_ARCH" ]; then
            if ! CUDA_ARCH=$(detect_cuda_arch); then CUDA_ARCH='? (nvidia-smi unavailable)'; fi
            say "detected CUDA arch: $CUDA_ARCH"
        fi
        say "(dry-run: cmake -S $REPO/third_party/llama.cpp -B $REPO/build/llama-cuda -DGGML_CUDA=ON -DLLAMA_LAYER_STREAMING=ON -DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH -DCMAKE_BUILD_TYPE=Release $(ui_cmake_flags))"
        say "(dry-run: cmake --build $REPO/build/llama-cuda --target llama-server --parallel $(nproc 2>/dev/null || echo 4))"
    fi
    if [ -n "$MODEL_FILE_TARGET" ]; then
        say '(dry-run: not downloading)'
        for f in $(model_missing "$(dirname "$MODEL_FILE_TARGET")"); do say "(dry-run: would fetch $(model_url "$f"))"; done
        # the emitted script must name the file the real run would produce
        LOCAL_FILE="$MODEL_FILE_TARGET"
    fi
    download_mmproj          # VOD-6: in a dry run it only announces the projector download
elif [ "$build_needed" = 1 ] && [ -n "$MODEL_FILE_TARGET" ]; then
    step 'Build + download (in parallel; Ctrl-C keeps the .part for resume)'
    build_start
    download_model "${MODEL_DIR:-${M_DIRS[$MI_IDX]}}"
    prc=$?
    if [ "$prc" = 0 ]; then
        download_mmproj      # VOD-6: the projector follows the model while the build leg keeps running
    fi
    # prc = 2: test-hook cap tripped, LOCAL_FILE is the .part (D33 semantics)
    wait_build
elif [ "$build_needed" = 1 ]; then
    # no download leg: build sequentially in the foreground (live output)
    invoke_build
    download_mmproj          # VOD-6: the projector, when vision is on and the file is not there yet
else
    # build fresh/skipped; download only (no combined line needed)
    if [ -n "$MODEL_FILE_TARGET" ]; then
        step 'Download model (Hugging Face; Ctrl-C keeps the .part for resume)'
        download_model "${MODEL_DIR:-${M_DIRS[$MI_IDX]}}"
    fi
    download_mmproj          # VOD-6
fi

check_row_flags "$BUILD_BIN" "${R_FLAGS_OUT:-$R_FLAGS}" "$R_ID"
emit_run_script
start_server_now

ok 'wizard finished'
exit 0
