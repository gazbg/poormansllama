#!/usr/bin/env bash
# One GPU arm of the unified-expert-pool runs, under the GPU mutex wrapper, with the server binary named in the command so that the verdict records it.
# Usage (from the repository root): tools/pool/arm.sh TAG BIN_DIR WAIVE PYTHON_ARGS...
#   BIN_DIR  side-copied binary directory that the arm's config points at (build/pool/bin-new)
#   WAIVE    1: pass -AllowUnprovenanced (a binary built before the current sources, e.g. the baseline); 0: require a certified arm
set -u
tag=$1; bin=$2; waive=$3; shift 3
exe="${bin//\//\\}\\llama-server.exe"
cmd="$exe --version >nul 2>&1 & python $*"
extra=()
if [ "$waive" = "1" ]; then extra+=(-AllowUnprovenanced); fi
mkdir -p build/pool/logs
pwsh -NoProfile -File tools/with-gpu-lock.ps1 -VerdictTag "$tag" "${extra[@]}" -Command "$cmd" > "build/pool/logs/$tag.log" 2>&1
rc=$?
echo "$tag exit $rc"
tr -d '\000' < "build/pool/logs/$tag.log" | grep -E "Verdict:|PROVENANCE GATE|REFUS|Traceback|Error" | head -8
exit $rc
