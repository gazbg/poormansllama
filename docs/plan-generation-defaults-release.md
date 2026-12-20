# Plan: generation defaults 65000 / reasoning budget 12000 + release

Status: done 2026-12-20 (defaults commit 7a53b28a; pml-b318 tag 82c84a8b published, public download SHA-256 verified; GPU occupied throughout, no GPU testing) (approved in chat 2026-12-20; GPU occupied — no GPU testing).

## Goal
- Every run-script generation emits `-n` default **65000** and `--reasoning-budget 12000`
  (editable `$maxTokens`/`$reasoningBudget`, `MAX_TOKENS`/`REASONING_BUDGET`).
- Publish a new Windows x64 CUDA 12.3 release from the commit containing the change.

## Tasks
1. `setup.ps1` + `setup.sh` generators: 65536 -> 65000; add reasoning-budget variable,
   notice, and launch flag (always, independent of the recipe-owns-its-`-n` rule).
2. Tracked hand-written `run-server-qwen4.sh`; refresh local generated
   `run-server.ps1`, `run-server-q5*.ps1`, `run-server-q8*.ps1` in place (git-ignored;
   `.last.*` backups untouched).
3. `tools/setup-wizard/test-d28.{ps1,sh}`: 65000 + reasoning-budget checks; run both (host-only).
4. Docs: `docs/SETUP.md`, D28 row in `docs/setup-wizard-sdd.md`, `docs/currentstate.md` entry.
5. Commit defaults change (build number becomes 318). Build
   `tools/release/build-windows-cuda12.ps1`, package as `pml-b318`, verify
   `--version` with `CUDA_VISIBLE_DEVICES=-1` (no GPU).
6. Pin `setup.ps1` `$script:RELEASE` to pml-b318, write `docs/release/pml-b318.md`
   (GPU smoke explicitly not run), commit pin, tag `pml-b318`, push, `gh release create`,
   verify public download SHA-256.

## Acceptance
- test-d28.ps1 and test-d28.sh pass; grep shows no 65536/16000 generation default left
  in generators or tracked run scripts.
- Release zip built from the defaults commit; `--version` prints build 318;
  `gh release view pml-b318` exists and its asset hash matches the pin.
- No GPU workload run (GPU taken by another process).
