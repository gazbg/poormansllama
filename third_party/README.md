# third_party

## llama.cpp (vendored)

`third_party/llama.cpp/` is a plain copy of the llama.cpp fork used by this
project. It is not a submodule and has no nested `.git`, so the repo can be
cloned and built on its own.

| Item | Value |
|---|---|
| Upstream base | ggml-org/llama.cpp `04b569142da23d91beca090a99098d592d3f3c80` = tag `b10488` (2026-08-18), found 2026-10-30 by file-hash matching with `tools/find-upstream-base.py`: 3,403 of 3,488 vendored files of commit `6dae153` are byte-identical to it. Machine-readable copy: `third_party/UPSTREAM_BASE` |
| Synced to | **b13010** (`3bf411934ca8e79759b8dd676dfdf0cf6aad3f73`, 2026-12-05): second upstream sync, one merge from b12004 (adds `qwen4exp`); the tree is that upstream tag plus the fork delta (190 files, +72,002 / -573, Qwen4 layer-major included). The first sync (2026-10-30, to b12004) and this one are recorded in `docs/plans/upstream-sync-plan.md` (sections 9 and 10). The rows below describe the OLD state before the first sync |
| Fork snapshot | `36f0ae09028b524b30d37807de330d2e2f7409e9`, a commit of the old nested checkout (commit `6dae153` here). This row used to be called the upstream base; the id is NOT on ggml-org (a fetch by id is refused). It is upstream b10488 plus the August-September fork work, with no per-commit history |
| Fork tip | `f0a247e6991dfc0d5257d576683666771eea0035`, branch `research/layer-residency` in the old nested checkout (commit `cfa2fc4` here) |
| Fork delta | 26 commits, replayed on top of the fork snapshot with `git am` under `third_party/llama.cpp/`. Against the true upstream base the whole fork is 148 files, +58,337 / -314 (100 added, 48 modified; measured 2026-10-30 at HEAD `0a7a0f4`) |
| Tree check | `git rev-parse HEAD:third_party/llama.cpp` is `2aa0d3fc13fa3f2c7fd9ed71ba0b363b33571958` after the Qwen4 layer-major commit on the 2026-12-05 sync (scratch-repo branch `sync/q1`). Earlier: `ecde2a5dccf52c5c5b9c9516c483eaa0af9bb647` (the sync itself), `1cdf9871302ceba73058af8e10e6c791d342dd35` after the b12004 sync (branch `sync/w6`), `34c4eee80a925ad0b82db6750332347a5ad1bb9c` (= `f0a247e69^{tree}`) before it |
| Extra fork commit | `optimizaionV1` commit `f732b73c7` is kept as `archive/llama-optimizaionV1` (commit `b1963ad`) |

Changes to the vendored tree belong in this repo's commits. Upstream pull
requests and pushes are not part of this layout.
