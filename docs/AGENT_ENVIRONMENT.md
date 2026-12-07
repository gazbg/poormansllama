# Agent Environment and Dependency Guide

Status: verified 2026-08-18 by the environment-inventory task T-Q38LS-01.

This file is the canonical source of environment facts for this workspace. Do
not invent tool or model facts in source code or plans; record them here first.
Update this file when the machine, toolchain, or model artifact changes.

## Semantic-QA smoke tier (T-GPLR-07)

The runner-side semantic-QA tooling lives in `tools/semantic-qa/`:
`gen-needle-prompt.py` (deterministic needle prompts, exact token counts) and
`check-answer.py` (programmatic grader, self-test included). The 512-token
anchor needs `QWEN36_MODEL` set to the current Qwen3.6-35B-A3B GGUF path and
every GPU rung wrapped in `tools/with-gpu-lock.ps1`. Runner invocation details
and known caveats (TG budget >= ~65 tokens for the 5-item answer, single-ubatch
PP workaround for the tail-ubatch gap, checker parses mixed runner logs) are
recorded in `docs/currentstate.md` under T-GPLR-07 and in the T-GPLR-07 task
contract in `docs/plans/generic-prefill-layer-residency-plan.md`.

## Host

| Item | Value (observed) |
| --- | --- |
| OS | Microsoft Windows 11 Pro, build 10.0.26200.9168 |
| CPU | AMD Ryzen 9 9955HX 16-Core Processor |
| RAM | 66,234,945,536 bytes (~61.7 GiB) |
| Shell for tooling | Git Bash (POSIX syntax; never cmd.exe syntax) |
| Disk | C: on an MSI M461 2TB NVMe SSD (BusType NVMe, ~1863 GB); 432 GiB free at inventory time. Drive model observed 2026-09-07 via Get-PhysicalDisk. |
| Disk sequential read (measured 2026-09-07, 21.39 GB Qwen3.6 GGUF, 64 MiB reads) | 7,745 MB/s buffered (file-cache warm); 2,728 MB/s unbuffered qd1 (FILE_FLAG_NO_BUFFERING, cache bypassed). The ~52 MB/s effective page-in seen in 262K PP runs is mmap fault-path overhead, not a device limit. |
| Windows token privileges (probed 2026-09-09 via C:\Windows\System32\whoami.exe /priv, <host>\<user>, session 1, non-elevated) | NO SeLockMemoryPrivilege (VirtualLock will fail ERROR_ACCESS_DENIED); SeIncreaseWorkingSetPrivilege present but Disabled; no SeIncreaseQuotaPrivilege. Consequence: T-GPLR-09's working-set-raise + VirtualLock residency path cannot run under the current token without a Local Security Policy change ("Lock pages in memory"). |

## GPU and CUDA

| Item | Value (observed) |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5090 (WDDM), Bus 00000000:01:00.0 |
| VRAM | 24,463 MiB total |
| Driver / KMD | 610.74 |
| CUDA UMD | 13.3 |
| Toolkit (nvcc) | CUDA 13.2, V13.2.51, release 13.2 |
| Compute mode | Default (shared); a foreign process may occupy VRAM/cycles |

GPU sharing: at inventory time a foreign process `deepseek_v4.exe` (not owned
by this workspace) held ~12,359 MiB VRAM and ~55% GPU util. The layer-streaming
runner must treat the GPU as shared and report `run_start` facts per run; it
must never claim exclusive GPU ownership. VRAM measurements in this guide
therefore use the physical total, and per-run telemetry records observed free
VRAM at `run_start`.

## Toolchain

| Item | Value (observed) |
| --- | --- |
| CMake | 4.2.3 |
| C/C++ compiler | Microsoft Visual Studio Build Tools (vcvars64), VS 2022 and VS 18 both installed; invoked through CMake's VS generator |
| Build generator | CMake default MSVC generator (VS). Use forward slashes in `-D` tool-path values. |
| ninja | not installed; do not rely on it |
| Python | 3.13.14 (no numpy; GGUF metadata was read with a dependency-free parser) |
| gcc / cl on PATH | not present in Git Bash; do not call them directly |

## Model Artifact

| Item | Value (observed) |
| --- | --- |
| Path | `C:/Models/ALL/other/qwen-3.8/Qwen3.8-27B-UD-Q6_K_XL.gguf` |
| Byte size | 25,924,152,384 (~25.92 GB) |
| GGUF version | 3 |
| Quantization version | 2 |
| `general.architecture` | `qwen35` |
| `general.name` | Qwen3.8-27B |
| `general.file_type` | 14. In this llama.cpp revision `llama_ftype_name(14)` prints "Q4_K - Small" (`LLAMA_FTYPE_MOSTLY_Q4_K_S`); this is a legacy label and does NOT describe the actual quant mix. |
| Tensor count | 866 |

Actual per-tensor quants (ggml enum of this tree: F32=0, Q8_0=8, Q5_K=13,
Q6_K=14): `output.weight` Q8_0, `token_embd.weight` Q6_K, `blk.*.attn_qkv`
and `blk.*.ffn_down` Q8_0, `blk.*.ffn_gate`/`ffn_up` Q6_K,
`blk.*.ssm_alpha`/`ssm_beta` Q5_K, 1-D tensors (`*_norm`, `ssm_a`, `ssm_dt`)
F32, `ssm_conv1d` F32. This is the "UD Q6_K_XL" (Unsloth Dynamic) scheme:
a per-tensor dynamic mix, not a single uniform Q6_K.

### Qwen3.5 hybrid hyperparameters (from GGUF header)

| Key | Value |
| --- | --- |
| `qwen35.block_count` | 65 (64 trunk + 1 MTP/nextn layer) |
| `qwen35.embedding_length` | 5120 |
| `qwen35.context_length` | 262144 |
| `qwen35.attention.head_count` | 24 |
| `qwen35.attention.head_count_kv` | 4 |
| `qwen35.attention.key_length` / `value_length` | 256 / 256 |
| `qwen35.attention.layer_norm_rms_epsilon` | 1e-6 |
| `qwen35.ssm.conv_kernel` | 4 |
| `qwen35.ssm.inner_size` | 6144 |
| `qwen35.ssm.state_size` | 128 |
| `qwen35.ssm.time_step_rank` | 48 |
| `qwen35.ssm.group_count` | 16 |
| `qwen35.full_attention_interval` | 4 |
| `qwen35.rope.dimension_count` | 64 |
| `tokenizer.ggml.model` | gpt2 |
| recurrent layers | not stored; loader default: layer `il` recurrent when `(il+1) % 4 != 0` (layers 0,1,2 recurrent; 3 full-attn; repeats every 4) |

### Per-layer package byte sizes (from GGUF tensor offsets, dependency-free parse; byte sizes are ground truth regardless of quant labels)

| Item | Bytes |
| --- | --- |
| Static weights (`token_embd`, `output_norm`, `output`) | 2,393,825,280 (~2.394 GB) |
| Largest recurrent layer package (e.g. layer 0) | 364,022,656 (~364.0 MB) |
| Largest full-attention layer package (e.g. layer 3) | 352,380,928 (~352.4 MB) |
| Four-slot window (3 recurrent + 1 full-attn) | ~1.444 GB |
| MTP layer (`blk.64`) | excluded from the streaming window (out of scope) |

Recurrent layer package = 14 tensors (`attn_gate`, `attn_norm`, `attn_qkv`,
`ffn_down`, `ffn_gate`, `ffn_up`, `post_attention_norm`, `ssm_a`, `ssm_alpha`,
`ssm_beta`, `ssm_conv1d`, `ssm_dt`, `ssm_norm`, `ssm_out`). Full-attention
layer package = 11 tensors (`attn_k`, `attn_k_norm`, `attn_norm`,
`attn_output`, `attn_q`, `attn_q_norm`, `attn_v`, `ffn_down`, `ffn_gate`,
`ffn_up`, `post_attention_norm`).

## Capacity Preflight Inputs (recorded, not a VRAM-fit claim)

Physical VRAM 24,463 MiB. A minimal session budget for the four-slot
experiment is approximately: static 2.394 GB + slots 1.444 GB + KV cache
(16 full-attn layers x 4 KV heads x 256 dim x 2 bytes x 2 tensors x n_ctx)
+ Gated DeltaNet recurrent state (~0.16 GB) + graph/compute work buffers.
Whether the exact runner allocation fits is measured at `run_start` by the
runner's preflight; this table only fixes the input sizes. If a foreign
process occupies VRAM, preflight reports required vs available and aborts
loudly (no CPU fallback).

## Verified Qwen3.6 MoE Acceptance Artifact (T-GPLR-00, 2026-09-04)

Inventory produced by `llama-layer-streaming.exe --inspect-model` (host-only:
returns before `llama_backend_init()`, no CUDA device enumeration, GGUF parsed
with `no_alloc`; no tensor data read). Full JSON:
`build/llama-cuda/q36-moe-inventory.json`.

| Item | Value (observed) |
| --- | --- |
| Path | `C:/Models/ALL/other/qwen-3.6/Qwen3.6-35B-A3B-MTP-UD-Q4_K_S.gguf` |
| Byte size | 21,388,319,008 (~21.39 GB) |
| GGUF version / alignment / data offset | 3 / 32 / 10,991,392 |
| `general.architecture` | `qwen35moe` (vendored support present: `LLM_ARCH_QWEN35MOE` in `src/llama-arch.cpp`, `src/models/qwen35moe.cpp`, 40-layer -> `LLM_TYPE_35B_A3B`) |
| `general.name` | Qwen3.6-35B-A3B |
| Tensor count | 753 |
| `qwen35moe.block_count` | 41 (40 trunk + 1 MTP/nextn block) |
| `qwen35moe.nextn_predict_layers` | 1 |
| `qwen35moe.expert_count` | 256 |
| `qwen35moe.expert_used_count` | 8 |
| `qwen35moe.embedding_length` | 2048 |
| `qwen35moe.attention.head_count_kv` | 2 |
| `qwen35moe.attention.key_length` / `value_length` | 256 / 256 |
| `qwen35moe.full_attention_interval` | 4 |
| `qwen35moe.ssm.*` | conv 4, state 128, inner 4096, group 16, time_step_rank 32 |
| `qwen35moe.context_length` | 262144 |
| Tensor types (ggml `ggml_type_name`) | f32 368, q8_0 259, q4_K 120, q6_K 4, bf16 2 |
| Total tensor-data bytes | 21,377,327,616 |

Byte classes (every tensor assigned exactly once; completeness enforced):

| Class | Bytes |
| --- | --- |
| static (`token_embd` 540,344,320 + `output` 417,177,600 + `output_norm` 8,192) | 957,530,112 |
| per-trunk-layer non-expert total | 1,597,483,520 |
| - attention (attn_q/k/v/output + q/k norms) | 289,689,600 |
| - recurrent (attn_qkv, attn_gate, ssm_*) | 1,089,231,360 |
| - router (`ffn_gate_inp`) | 83,886,080 |
| - shared expert (`ffn_*_shexp`, `ffn_gate_inp_shexp`) | 134,021,120 |
| - dense ffn | 0 |
| - layer norms (`attn_norm`, `post_attention_norm`) | 655,360 |
| routed-expert banks (40 trunk layers x 3 `*_exps` tensors) | 18,327,011,328 |
| MTP block non-nextn tensors (blk.40 weights incl. its expert bank) | 486,365,184 |
| MTP nextn tensors (blk.40.nextn.*) | 8,937,472 |

Per-layer expert-bank packages: 37 layers at 452,984,832 B; layers 34, 38, 39
at 522,190,848 B (largest = 522,190,848 B, layer 34; their `ffn_down_exps`
carry the q6_K tensors 220,200,960 B each vs the q4_K 150,994,944 B used by
the other layers - Unsloth dynamic per-tensor mix). Full dense-style layer
package max = 563,962,624 B.

Runtime byte classes at context capacity 262,144 (derived from metadata; graph/
input, activation, workspace and CUDA-context bytes remain unknown until
runtime preflight):

| Class | Bytes |
| --- | --- |
| Q8_0 K/V (10 attention layers x 2 x row(512, q8_0)=544 x 262,144) | 2,852,126,720 |
| Gated DeltaNet recurrent state (30 layers x (r 24,576 + s 524,288) x F32) | 65,863,680 |
| full model + KV + state | 24,295,318,016 |
| bounded 1-slot (static + per-layer + largest expert bank + KV + state) | 5,995,194,880 |
| bounded 2-slot | 6,517,385,728 |

Capacity finding (measured 2026-09-04): physical VRAM 25,650,855,936 B
(`nvidia-smi memory.total`, RTX 5090). `full_model_plus_runtime` (24,295,318,016 B)
is BELOW the physical total by ~1.36 GB - raw weight+KV+state bytes alone would
fit. Observed free VRAM at `run_start` was 22,922,919,936 B (2026-08-21), and
CUDA context, activations, graphs, workspaces, and the always-resident static +
per-layer non-expert classes are not yet in the above sum, so real full
residency is not expected to fit; the inventory nevertheless reports
`require_sub_full_budget: true`. T-GPLR-04 must therefore enforce and report an
explicit residency budget below the full-model size rather than claim an
accidental out-of-core result.


## Vendored Dependency

| Item | Value |
| --- | --- |
| Tree | `third_party/llama.cpp` (private fork; no upstream-facing work) |
| HEAD at inventory | `04b569142da23d91beca090a99098d592d3f3c80` |
| Qwen3.5 support | present: `LLM_ARCH_QWEN35` in `src/llama-arch.cpp`, `src/models/qwen35.cpp`, delta-net base in `src/models/delta-net-base.cpp`, `src/llama-memory-recurrent.h` |

## lean-ctx MCP shell environment (observed 2026-09-18; root cause and fix
closed in addenda C-E)

The lean-ctx MCP server's `ctx_shell` tool runs PowerShell 7 with a **stripped**
child environment: `PATHEXT` is absent (PowerShell reports only `.CPL`, the
suffix it appends itself), `COMSPEC` is empty, and user-level registry variables
(`OLLAMA_HOST`, `OneDrive`, `LEAN_CTX_PROFILE`, `HF_TOKEN`, ...) are not visible
to it. `PATH` and `TEMP` do survive. Both `PATHEXT` and `COMSPEC` are set
correctly at the user and machine level (addendum A), so they are dropped on the
way into the MCP child rather than missing from Windows. Registry edits cannot
reach a running MCP child, and a relaunch does not restore them (addendum B).

Consequence in that pre-fix state: extension-less command names did not resolve
inside `ctx_shell`. `git`, `python`, `cmake` and `node` all failed with "is not
recognized as a name of a cmdlet, function, script file, or executable program".
PowerShell cmdlets, `ctx_read` / `ctx_search` / `ctx_tree`, and the lean-ctx CLI
path (`lean-ctx -c "git status"`) were unaffected — the CLI inherits the normal
shell environment.

Workaround used until 2026-09-18 09:29 (**retired as of addendum E**): pass the
two missing variables on every `ctx_shell` call. The payload did not persist
between calls, and there is no `.lean-ctx.toml` knob for it (the config schema
has no shell-environment key).

```json
"env": {
  "PATHEXT": ".COM;.EXE;.BAT;.CMD;.VBS;.VBE;.JS;.JSE;.WSF;.WSH;.MSC;.PY;.PYW;.CPL",
  "COMSPEC": "C:\\Windows\\system32\\cmd.exe"
}
```

Payload mechanics (probed 2026-09-18): the payload is merged into the shell
process environment for that call only. Arbitrary new names are forwarded
(`FOO=bar`, `OLLAMA_HOST=http://probe.invalid`, `XYZ=1` all arrived), so it is
not a name allowlist, but the `LEAN_CTX_*` namespace is stripped (`LEAN_CTX_TEST`
never arrived), which means the payload cannot set lean-ctx's own configuration
variables. Any `PATHEXT` value arrives verbatim with `;.CPL` appended by
PowerShell (`.ZZZ` -> `.ZZZ;.CPL`), so a bare `PATHEXT=[.CPL]` reading means the
inherited value was empty, not that something set it to `.CPL`. Setting the
variable in-shell does not work either: a `$env:PATHEXT = ...` assignment is
refused as a mis-split command fragment (lean-ctx splits the line at `;` and
gates the fragments), and `Set-Item` is refused as a destructive verb.

Related lean-ctx shell-policy facts observed in the same session: commands whose
first token is `$env:VAR` and commands starting with a quoted absolute
executable path are rejected by the shell allowlist ("not in the shell
allowlist ... the entire command was rejected"), `git.exe` is not allowlisted
even though `git` is, and inline interpreter evaluation (`python -c ...`) is
blocked by policy. Relaunching the client does not restore `PATHEXT`: the
falsifier was run on 2026-09-18 and failed to falsify (addendum B below
supersedes the bash-inheritance guess this passage originally made). The
per-call `env` payload is the permanent route, not a temporary one.

Addendum A (2026-09-18, registry change): the owner set both values at the
**user** level (`PATHEXT(User)` = `.COM;.EXE;.BAT;.CMD;.VBS;.VBE;.JS;.JSE;.WSF;.WSH;.MSC;.PY;.PYW;.CPL`,
`COMSPEC(User)` = `C:\Windows\system32\cmd.exe`); machine-level `PATHEXT` and
`COMSPEC` were already correct. Re-checked in place: `ctx_shell` still reports
`PATHEXT=[.CPL]`, `COMSPEC=[]` and `git` still does not resolve, because an MCP
child's environment is fixed when the process is spawned -- a registry write
cannot reach a running session.

**Addendum B -- decisive test run and closed (2026-09-18 09:14).** The relaunch
happened and was Windows-native: `explorer.exe` (10816) -> `Freebuff.exe`
(11588, started 09:09:48) -> `bun.exe` (13460) -> `lean-ctx.exe` (13984, the MCP
server, 09:12:29) -> `pwsh`. The registry fix was recorded at 09:09:16 (commit
`e2139b3`), so the running app post-dates it. Probe:

```powershell
Write-Output ('PATHEXT=[' + $env:PATHEXT + ']'); git --version; python --version; cmake --version | Select-Object -First 1
```

Result: `PATHEXT=[.CPL]`, `COMSPEC=[]`, and `git`, `python`, `cmake` all
unresolved -- the falsifier failed to falsify, so the MCP-server launch path
drops these variables. Localization probes in the same session:

| Probe | Reading |
| --- | --- |
| MCP child env (pwsh) | `BASH_ENV`, `MSYSTEM`, `SHELL`, `TERM` all empty; `PATH` registry-shaped (Python313, CUDA 13.2, Vulkan SDK, Azure CLI; `C:\Program Files\Git\cmd` listed twice; 2 empty entries); `PATHEXT` 4 bytes = `.CPL`; `COMSPEC` empty |
| App's own shell tool (`run_terminal_command`, Git Bash) | `PATHEXT` full, `COMSPEC` set, `OLLAMA_HOST=127.0.0.1:11434` -- the app process environment is healthy |
| lean-ctx CLI run from that shell (`lean-ctx -c ...`) | `PATHEXT` full, `COMSPEC` set, `OLLAMA_HOST=127.0.0.1:11434`, `git` resolves |

Verdict: the strip is specific to the app's MCP-server spawn -- the app's own
shell tool and a CLI lean-ctx started from it both inherit the registry-merged
environment -- so it is not bash heritage, not a missing registry value, and not
fixable by a relaunch. Superseded reading: the original "bash-flavored `PATH`
with duplicated msys2 dirs and `BASH_ENV`" note came from the pre-relaunch
session; the post-relaunch MCP child carries no bash markers at all.

Root cause (2026-09-18, read from the desktop app's bundled code, not guessed):
the app spawns MCP servers through the MCP TypeScript SDK's
`StdioClientTransport`, whose Windows `DEFAULT_INHERITED_ENV_VARS` allowlist is
exactly `APPDATA`, `HOMEDRIVE`, `HOMEPATH`, `LOCALAPPDATA`, `PATH`,
`PROCESSOR_ARCHITECTURE`, `SYSTEMDRIVE`, `SYSTEMROOT`, `TEMP`, `USERNAME`,
`USERPROFILE`, `PROGRAMFILES`. `PATHEXT` and `COMSPEC` are not on it, which is
why precisely that set survives and every user-level variable does not. The spawn
is `{ ...getDefaultEnvironment(), ...serverParams.env }`, so a per-server `env`
map in the registration is layered **on top of** the allowlist.

Registration and fix route: the app's global MCP registry is
`~/.agents/mcp.json` (read by `McpConfigStore`; the app's own "Connectors" flow
writes the same file). Its stdio entry schema is
`{ type: "stdio", command, args, cwd, env: Record<string,string> }`, and the
`lean-ctx` entry already carries `"env": {}`, so adding `PATHEXT` and `COMSPEC`
there is *expected* to fix `ctx_shell` without a per-call payload -- expected, not
verified: it needs a server restart plus re-approval before it can be observed.
Values must be literal; `$NAME` references resolve only `HOME`, `PATH`, `SHELL`,
`USER`, `LANG`, `TMPDIR` (or a stored credential binding), so `"$PATHEXT"` is
rejected as a missing binding. Caveat: `launchHash` covers the sorted `env` *key
names*, so adding keys invalidates the approval recorded in
`~/.freebuff/mcp.json` and the server must be re-approved in the app (including
tool re-approval) before it runs; later changes to a key's *value* do not.
The per-project `<project>/.freebuff/settings.json` is **not** an MCP registry --
its only recognized key is `startupScript`.

Applied (2026-09-18, owner-directed): the `lean-ctx` entry in
`~/.agents/mcp.json` now carries

```json
"env": {
  "PATHEXT": ".COM;.EXE;.BAT;.CMD;.VBS;.VBE;.JS;.JSE;.WSF;.WSH;.MSC;.PY;.PYW;.CPL",
  "COMSPEC": "C:\\Windows\\system32\\cmd.exe"
}
```

Backup: `~/.agents/mcp.json.bak-20260918`; only that one block differs, the
other four servers are untouched, and the file still parses as JSON with LF
endings. The edit invalidates the stored approval: the old launch hash
`sha256:134d74c75cbb10e6f3cf95355390d5d89a22fde61b628cd76ca88f08e1e1b804`
reproduces the **pre-edit** fingerprint exactly (empty `envNames`, `cwd: null`)
when recomputed independently from the bundled code, and the new hash is
`sha256:08805d91db7a492ac5b69fd60ef5ae2406c183e830433c41d3036288846f6dbe`.
So `lean-ctx` must be re-approved in the app (tool list included) and the MCP
server restarted before `ctx_shell` can be re-tested. Verification: run the
addendum B probe **without** an `env` payload -- full `PATHEXT`, non-empty
`COMSPEC` and a resolving `git` mean the per-call payload can be retired. Until
that reading exists, the payload stays the supported route.

**Addendum C -- re-approval did not take effect; the no-payload probe is still
unrun (2026-09-18 09:24).** The restarted Freebuff session (`bun.exe` PID 22144,
parent `Freebuff.exe` 20516, started 09:21:06 -- 75 s *after* the 09:19:51 config
edit) still exposes no `ctx_shell`. The blocker is upstream of the environment
question: the agent's MCP client does not know the server at all (`No MCP server
named "lean-ctx" is configured`; only `context7` and `wigolo` tools are
reachable) because the edited entry sits in the app's `awaiting_launch_approval`
state, so it is never spawned.

| Observation (2026-09-18) | Reading |
| --- | --- |
| `~/.freebuff/mcp.json` (approval sidecar) `lean-ctx` record | `enabled: true`, `launchHash: sha256:134d74c7...`, `manifestHash: sha256:90e2b18...`, `generation: 2` |
| That file's mtime | 2026-09-10 18:22:36 -- never written on 2026-09-18, so no approval was recorded today (`context7` and `wigolo` stand at `generation: 3`) |
| `~/.agents/mcp.json` mtime | 2026-09-18 09:19:51 (the env-block edit; `mcp.json.bak-20260918` is identical apart from that block) |
| lean-ctx processes | one only: `lean-ctx.exe` PID 17548, `proxy start --port=4444`, started 08:59:40, parent 19260 -- not an app-spawned MCP server; no MCP child exists |

All four launch hashes reproduce in the app's own runtime
(`<app>/resources/bun/bun.exe`, bun 1.4.2, using the shipped `canonical4` and
`launchHash` from `<app>/resources/orchestrator/orchestrator.js`):

```text
context7           (envNames [])                              -> sha256:7298f7c2... (equals stored)
wigolo             (envNames [WIGOLO_LLM_MODEL, WIGOLO_LLM_PROVIDER]) -> sha256:fe238bef... (equals stored)
lean-ctx pre-edit  (envNames [])                              -> sha256:134d74c7... (equals stored approval)
lean-ctx as edited (envNames [COMSPEC, PATHEXT])              -> sha256:08805d91... (live config)
```

The stored approval is therefore exactly the **pre-edit** fingerprint while the
live config hashes to `08805d91`, and the shipped gate turns that mismatch into
the observed behavior:

```js
statusOf(r, state) { if (r.approval.launchHash !== r.launchHash) return "awaiting_launch_approval"; ... }
```

Servers in that status are excluded from the available set (same file:
`... entry.status !== "awaiting_launch_approval" ...`), and
`approveLaunchAndDiscover(serverId)` is the flow that records the new hash. The
entry is registered correctly but unapproved, so none of this says anything yet
about the environment payload.

The step the fix depends on is verified in the same bundle -- the stdio spawn
merges the per-server env map onto the inherited allowlist,
`env: { ...getDefaultEnvironment2(), ...this._serverParams.env }`, with
`DEFAULT_INHERITED_ENV_VARS2` (win32) exactly `APPDATA, HOMEDRIVE, HOMEPATH,
LOCALAPPDATA, PATH, PROCESSOR_ARCHITECTURE, SYSTEMDRIVE, SYSTEMROOT, TEMP,
USERNAME, USERPROFILE, PROGRAMFILES`.

State of the PATHEXT question: **open, now localized to approval.** The per-call
`env` payload stays the supported route. After the owner approves `lean-ctx` in
the app (expected to write `launchHash: sha256:08805d91...` and bump that
record's `generation`), re-run the addendum B probe with **no** `env` payload:
a full `PATHEXT`, non-empty `COMSPEC` and a resolving `git` retire the payload; a
`.CPL`/empty reading keeps it.

**Addendum D -- the approval landed and the MCP server is running, but
`ctx_shell` was left off the tool allowlist (2026-09-18 09:27).** The owner
completed both approval steps and the record changed exactly as predicted:

| Item | Before | After (sidecar written 09:26:17) |
| --- | --- | --- |
| `lean-ctx` `launchHash` | `sha256:134d74c7...` | `sha256:08805d91...` (equals the live config hash) |
| `lean-ctx` `manifestHash` | `sha256:90e2b18...` | `sha256:81b9864b...` |
| `lean-ctx` `generation` | 2 | 4 (one bump per step: launch, then tools) |
| `~/.freebuff/mcp.json` mtime | 2026-09-10 18:22:36 | 2026-09-18 09:26:17 |

An app-spawned MCP child appeared at 09:26:02: `lean-ctx.exe` PID 5412, parent
`bun.exe` 22144 (the orchestrator) -- distinct from the long-lived
`lean-ctx.exe` PID 17548 (`proxy start --port=4444`, parent 19260). The observed
sequence matches the shipped code: `approveLaunch` writes `{enabled: false,
launchHash, manifestHash: null, generation: prev + 1}`, discovery spawns the
server through `pool.listTools`, and `approveTools` then writes the discovered
manifest with `enabled: true` and one more generation bump.

Two obstacles remain, and neither is an environment question. First, the
approval stored a **selective tool allowlist** -- 10 of the 18 manifest tools
(`ctx_callgraph`, `ctx_delta`, `ctx_expand`, `ctx_explore`, `ctx_glob`,
`ctx_overview`, `ctx_read`, `ctx_search`, `ctx_tree`, `ctx_url_read`). Excluded
are `ctx_call`, `ctx_compose`, `ctx_execute`, `ctx_graph`, `ctx_knowledge`,
`ctx_patch`, `ctx_session` and **`ctx_shell`** -- that is, all three tools whose
manifest entries carry `destructiveHint: true` (`ctx_execute`, `ctx_patch`,
`ctx_shell`), so the approval default omits destructive tools. `ctx_shell` must
be switched on in the lean-ctx tool approval before any agent can run the probe.
Second, a running agent session's MCP server set and tool list are fixed when the
session starts, so a session begun before the approval still answers `No MCP
server named "lean-ctx" is configured`.

The same bundle enforces both limits at call time. `isToolCallable(approval,
status, toolName, snapshotGeneration)` refuses unless `launchHash` and
`manifestHash` are set, `approval.generation === snapshotGeneration` (the session
holds a generation snapshot, so a session begun before an approval or tool-list
change cannot call that server's tools), the status is not `disabled` / `error` /
`auth_required` / `awaiting_launch_approval` / `awaiting_tools_approval`, and
`allowedTools.includes(toolName)`. The tool-search path skips a tool outright
when `allowed !== null && !allowed.includes(tool.name)`, so a tool left off the
allowlist is unreachable from both directions.

The no-payload probe therefore needs **both** an approved `ctx_shell` and a
**new session** (fresh chat) -- not another launch approval, and not necessarily
an app restart. Expected reading, from the code-verified merge above: full
`PATHEXT`, non-empty `COMSPEC`, and `git`, `python`, `cmake` all resolving; a
`.CPL`/empty reading would instead falsify the
`{ ...getDefaultEnvironment2(), ...serverParams.env }` merge.

Probe-tooling note (observed, mechanism unexplained): through the app's own
`run_terminal_command` tool a PowerShell one-liner containing `$_` came back
mangled -- `PATH` text spliced into the command line,
`x86 : The term 'x86' is not recognized ...` after
`powershell -NoProfile -Command "... Where-Object { $_.ProcessName -match ... }"`.
The same facts were obtained without `$_`, e.g.
`powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name like '%lean-ctx%'\" | Format-List ProcessId,ParentProcessId,CreationDate,CommandLine"`;
plain `Write-Output` one-liners are unaffected.

**Addendum E -- the no-payload probe passes; the per-call payload is retired,
and a new cwd finding replaces it (2026-09-18 09:29-09:31).** With the remaining
lean-ctx tools approved (`allowedTools` 18/18, `generation` 5, sidecar written
09:28:19) and **no `env` payload**, the addendum B probe reads:

```text
PATHEXT=[.COM;.EXE;.BAT;.CMD;.VBS;.VBE;.JS;.JSE;.WSF;.WSH;.MSC;.PY;.PYW;.CPL]
COMSPEC=[C:\Windows\system32\cmd.exe]
OLLAMA_HOST=[]
git version 2.53.0.windows.1
Python 3.13.14
cmake version 4.2.3
```

That is the addendum C/D prediction confirmed: `{ ...getDefaultEnvironment2(),
...serverParams.env }` delivers the configured values. The control reading
settles provenance -- `OLLAMA_HOST` (a user-level variable absent from the
inherited allowlist) is still empty, so `PATHEXT` and `COMSPEC` arrived from the
per-server `env` map rather than from broad environment inheritance. A second
call (fresh call, still no payload) reproduces it as the steady state:
`PATHEXT_len=67`, `COMSPEC=[C:\Windows\system32\cmd.exe]`, `OLLAMA_HOST=[]`. 67
is exactly the length of the configured string, so the value arrives verbatim;
the earlier "`;.CPL` is always appended" note is superseded -- it describes an
*empty* inherited value, for which PowerShell supplies its own `.CPL`, whereas a
value already ending in `;.CPL` is not extended.

The per-call `env` payload is therefore **retired**. Keep the command above as the
regression check if the environment changes again.

Allowlist note from the same calls: `where.exe` is not allowlisted (`git.exe`
already was not), and a blocked segment rejects the whole pipeline before
execution -- `where.exe git` returned `[BLOCKED — DO NOT RETRY] ... [pipeline:
segment 4/5 blocked ... no part of the pipeline ran]`. Use `Get-Command git` or
simply run `git`.

New finding, which replaces the old obstacle: lean-ctx's *detected project root*
is `C:\Users\<user>` (the MCP server's own working directory), so every call that
has to *infer* the root resolves to the home directory. `ctx_shell` therefore
starts in `C:\Users\<user>`, an explicit `cwd` aimed at this repository is
refused, and `ctx_tree` with no `path` refuses `.`:

```text
[cwd: requested path rejected by project-root jail (path escapes project root:
C:/Development/AI/qwen38GZI (root: C:/Users/<user>). lean-ctx could not detect
your project automatically. ... lean-ctx doctor --fix) — ran in . instead]
```

```text
ERROR: refusing to scan '.' — it resolves to a broad or privacy-protected
directory (C:\Users\<user>). Pass a specific project directory as `path`.
```

The cause is visible in the shipped spawn spec: a stdio entry without `cwd` gets
`cwd: value2.cwd ?? env2.HOME ?? homedir()`, and the `lean-ctx` entry declares no
`cwd`, so the server runs in `$HOME` and lean-ctx infers `$HOME` as the project.

Scope of the limitation (all measured in the same session): absolute paths work
-- `ctx_read path=C:/Development/AI/qwen38GZI/AGENTS.md` read that file, and
`ctx_tree path=C:/Development/AI/qwen38GZI depth=1` listed the repository -- and
`ctx_shell` reaches the repository through command-level flags rather than cwd:
`git -C C:/Development/AI/qwen38GZI log --oneline -2` and
`git -C C:/Development/AI/qwen38GZI status --short` both ran and returned this
worktree's state. The jail therefore bites only when a call must infer the root
(`ctx_shell` cwd; any `ctx_*` call with `path` omitted). Optional fix if rootless
calls matter: declare `"cwd"` on the `lean-ctx` entry in `~/.agents/mcp.json`
(changes the launch hash, so it costs another launch + tool approval) or repair
detection lean-ctx-side (`lean-ctx doctor --fix`, which writes outside this
repository). Whether this repository's own `.lean-ctx.toml` profile is honored
while the detected root is `$HOME` is untested.





**Addendum F — the lean-ctx shell's environment is narrower than the app's terminal, and two commands are not allowlisted (2026-09-18).**
Measured while building and testing through `ctx_shell`:

| Observation | Reading |
| --- | --- |
| `cmake --build <CUDA build dir>` inside `ctx_shell` | FAILS: `CUDA 13.2.targets(609,9): error : The CUDA Toolkit directory '' does not exist` (project `ggml-cuda.vcxproj`) |
| The same build in the app's terminal (default tool) | succeeds, repeatedly |
| `CUDA_PATH` in the app's terminal | `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2` (with `CUDA_PATH_V13_2`) |
| `CMakeCache.txt` after the failed `ctx_shell` configure | CUDA still resolved to v13.2 (`CUDAToolkit_NVCC_EXECUTABLE`, `CUDAToolkit_BIN_DIR`, `CUDA_CUDART`) — the cache was NOT damaged |
| `ctest --test-dir ... -R ...` inside `ctx_shell` | BLOCKED: `'ctest' is not in the shell allowlist. This is a permanent restriction, not a transient error.` (`where.exe` behaves the same) |
| `powershell -NoProfile -File tools/run-*-locked.ps1` inside `ctx_shell` | BLOCKED the same way: `'powershell' is not in the shell allowlist.` — this is what blocks launching a mutex-held arm through `ctx_shell`; the app's terminal launches them (as it always has) |

Cause of the CUDA failure: the MSBuild CUDA build customization resolves
`CudaToolkitDir` from the `CUDA_PATH` environment variable at BUILD time, so a
build in a shell that inherits no `CUDA_PATH` fails regardless of what CMake
found at configure time. The MCP child's environment is built from a 12-name
allowlist plus that server's declared `env` (Addendum E), and `CUDA_PATH` is not
on the allowlist — the same narrowing that motivated the `PATHEXT`/`COMSPEC`
declaration, now with a second consequence.

Working route, no config change: pass it per call, e.g.
`ctx_shell(command="cmake --build C:/.../build/llama-cuda --config Release --target <t>", env={"CUDA_PATH": "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.2", "CUDA_PATH_V13_2": "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.2"})`.
The durable route is declaring `CUDA_PATH` in the lean-ctx `env` map, which costs
a launch re-approval (Addendum C). SUPERSEDED for CTest by Addendum G below:
`ctest` and `powershell` are now permitted, owner-approved, and both run through
`ctx_shell` in-tree.

Long-running work through `ctx_shell` works well and is the right shape here:
`run_in_background: true` returns a `job_id`; `background_action: "status"`
returns accrued output (large output is firewalled out-of-band into an archive
id with head/tail inline); `background_action: "cancel"` stops it. A detached job
keeps running up to `timeout_ms` (max 3600000) after the ~110 s foreground cap.
**These mechanics are consolidated, with the absolute-path and no-unconditional-
sleep rules, in "Detached runs and waiting" below — read that section before
launching anything long.**

**Addendum G — the allowlist is name-exact, a project `.lean-ctx.toml` cannot
reach `ctx_shell`, and trust is pinned to file contents (2026-09-18, measured).**
Resolved the T-GPLR-36 arm-launch blocker properly, by direct probes:

| Observation | Reading |
| --- | --- |
| `ctx_shell: powershell.exe -NoProfile -Command "echo ok"` | **permitted, ran** — `powershell.exe` was already in the global extra list |
| `ctx_shell: powershell ...` (bare) | **BLOCKED** — `'powershell' is not in the shell allowlist` |
| `ctx_shell: ctest --version` and `ctest.exe --version` | **both BLOCKED** |
| `lean-ctx trust status` (from the repo) | `untrusted`, *withholding 2 security-sensitive override(s): shell_allowlist_extra, rules_scope* |
| `lean-ctx trust --list` | this workspace WAS trusted 2026-09-15 — the `.lean-ctx.toml` edit in commit `6235003` invalidated it |

**(1) Matching is name-exact.** The gate resolves the command's first token
literally, so an allowlist entry for `powershell.exe` does NOT admit
`powershell`, and `cmake`/`git`/`python` being built in does not imply `ctest`.
Either spell the permitted name in the command (`powershell.exe -File ...`) or
allowlist the name you actually invoke.

**(2) A project allowlist reaches the CLI/hook path but NEVER the MCP tools.**
This is the non-obvious one. The MCP server resolves its workspace to `$HOME`
(Addendum E), `$HOME` has no `.lean-ctx.toml`, so the `ctx_shell` gate reads only
`~/.config/lean-ctx/config.toml`. Measured after editing and trusting the
project file: `lean-ctx -c "ctest --version"` run from the repo cwd **ran, exit
0** (`ctest version 4.2.3`) and `lean-ctx -c "powershell ..."` ran, while the same
commands through `ctx_shell` stayed BLOCKED. The two paths report different
command counts from the same machine (`lean-ctx allow --list`: 229 from the repo
vs 226 from `$HOME`). Consequence: for `ctx_shell`, allowlist the name in the
GLOBAL config; keep the project file only for the CLI/hook path.

**(3) `lean-ctx trust` is pinned to file CONTENTS, and a comment-only edit
breaks it.** Adding a comment line to `.lean-ctx.toml` flipped the workspace
back to `untrusted, withholding shell_allowlist_extra, rules_scope`; re-running
`lean-ctx trust <path>` restored it. Treat every future edit of that file as
requiring a re-trust, and remember a withheld key fails SILENTLY (the setting
simply does not apply) — `lean-ctx trust status` is the check.

**(4) Key semantics.** `shell_allowlist_extra` APPENDS; `shell_allowlist`
REPLACES the built-in ~226-entry list; `lean-ctx allow <cmd>...` appends to the
global extras. Disabling the gate (`shell_security = "off"`) gives up the gate
for every call and is not done.

**Applied, owner-approved:** `lean-ctx allow powershell ctest ctest.exe` (global,
additive; config `C:\Users\<user>\.config\lean-ctx\config.toml`, extras now
`powershell.exe, rg, -n, -C, powershell, ctest, ctest.exe`), plus the same key in
this repo's now-trusted `.lean-ctx.toml` for the CLI path. It took effect with NO
MCP/daemon restart, as its own output claimed. Verified end-to-end: `ctx_shell`
`powershell -NoProfile -Command "echo ..."` and `ctest --version` both ran, and
`ctest --test-dir C:/Development/AI/qwen38GZI/build/llama-cuda -C Release -R
"route-topk|host-mem"` passed **2/2** (tests #49, #50) from inside `ctx_shell`.

**Arm launches through `ctx_shell` are now VERIFIED end to end (2026-09-18).**
`tools/smoke-gpu-lock-ctxshell.ps1` exists for exactly this question: one mutex
hold, the smallest REAL CUDA workload (a few prefill tokens and a few TG rounds
on the MoE vehicle), strict `--check-telemetry` on its own trace, exit 0 = chain
healthy. Launched as a detached background job from `ctx_shell`
(`run_in_background: true` returns a job id; poll with
`background_action: "status"`), it completed **exit 0**, arm 13.7 s in an 18 s
job, and its log is self-describing: `CUDA_PATH=[]` and `CUDA_PATH_V13_2=[]` in
that shell, then `ggml_cuda_init: found 1 CUDA devices ... RTX 5090 Laptop GPU,
compute capability 12.0`, `Waiting/Acquired/Released GPU mutex
Global\AI-GPU-EXCLUSIVE-v1`, `check-telemetry: OK (1005 events, 4 slots)`,
monitoring summary (`phase pp : 512 tokens, 95.736 tok/s`; `phase tg : 8 tokens,
10.712 tok/s`; `peak VRAM: 5713.56 MiB`), TG text written, and the GPU back to
0 MiB with no stray compute process. Trace
`build/llama-cuda/gpu-smoke-ctxshell.jsonl` (320 `rowset_fetch` = 40 layers x 8
rounds, 0 refusals), log `build/llama-cuda/gpu-smoke-ctxshell.log`.

What that settles, precisely: **CUDA_PATH is needed to BUILD an arm, not to RUN
one** (addendum F's failure was the MSBuild CUDA target; the exe resolves its own
DLLs). Two limits of this evidence, stated so it is not over-read: the job lasted
18 s, so it does NOT test survival past the ~110 s foreground cap (detached
builds demonstrated that separately), and a smoke arm proves CONNECTIVITY only —
never a performance number and never any arm's behaviour at a real shape. Real
arms stay on the `tools/run-*-locked.ps1` wrappers. One unexplained observation
worth remembering: `--pp-tokens 64` was passed and the runner still reported
`phase pp : 512 tokens`, i.e. it took the prompt file whole rather than capping
prefill at the flag — the smoke arm's PP length is the prompt's, not the flag's.

**Related, found by the same run:** this build tree uses a multi-config
generator, so `ctest` without `-C Release` reports both tests **Not Run** with
`Test not available without configuration. (Missing "-C <config>"?)` — exit 1,
which is a usage error, not a test failure. Always pass `-C Release`; the same
applies to `ctest -R "layer-streaming"`, whose model-backed `-run` targets also
fail without `Q38LS_MODEL_PATH` set.

**Addendum H — lean-ctx MCP tool ergonomics, measured 2026-09-18 (working with the
MCP tools as the primary interface).** Five facts that change how a search or a
read should be trusted here:

1. **`ctx_search` SKIPS LARGE FILES SILENTLY, and still prints "0 matches".**
   `docs/currentstate.md` (7,091 lines, 557,144 B) was the "1 large files skipped"
   note in every search result — it was never scanned. **RESOLVED the same day: that file was
   SPLIT (see "Where current state lives" below), so the EXAMPLE is now historical — but the
   CAP and the misleading-zero semantics are not, and any future file over it behaves the same
   way. A host-only guard now checks for it before it can bite again:
   `python tools/check-doc-sizes.py` (see "Where current state lives" below).** Measured: the pattern
   `ROW-CACHE A/B ON THE HONEST STREAM` returns no matches although that heading is
   in the file, and passing `path` to that file directly does NOT lift it (still
   "0 matches in 0 files"). Workaround, verified: `ctx_shell` +
   `grep -n "<pattern>" <absolute path>`, which found the line immediately.
   **CAUSE, ESTABLISHED 2026-09-18 — and it is NOT configurable:** the cap is
   COMPILED INTO THE BINARY. There is no `LCTX_*` environment override for it: the
   complete set the installed binary contains (`lean-ctx-bin/bin/lean-ctx.exe`, 104 MB,
   Rust) is `LCTX_MAX_READ_BYTES` (ctx_read/ctx_edit, default 4 MB),
   `LCTX_MAX_MULTI_READ_BYTES`, `LCTX_MAX_SHELL_BYTES`, `LCTX_CONTEXT_BUDGET`,
   `LCTX_DEBUG`, `LCTX_MODEL`/`LCTX_MODEL_PRICING_JSON`, the rate limits, the delta
   and degradation knobs, and `LEAN_CTX_ARCHIVE_MAX_FILES` (archive CAPACITY, not a
   search size) — and the published configuration reference lists no search-size key
   either. So "just raise the limit" is NOT available in this installation.
   **The threshold VALUE cannot be read from the binary**: a compiled integer is
   binary data, not an ASCII string, so grepping for `512000` returns 0 and proves
   nothing. Web research reports 512,000 bytes, consistent with this repo's two data
   points but not independently confirmed here.
   **SECOND REPRODUCTION (same session):** `ctx_search "THREE TASKS CLOSED"` scoped to
   `docs/` returned *0 matches in 24 files (1 large files skipped)* for a string added
   to `docs/currentstate.md` minutes earlier.
   **SCOPE — ONE FILE, NOT THE REPO (measured):** `docs/currentstate.md` is 557,144 B
   (skipped), while the next largest tracked file,
   `docs/plans/generic-prefill-layer-residency-plan.md`, is 174,707 B and searches
   normally (1 hit for `T-GPLR-44`, reporting "scanned 9"). Everything else is smaller,
   so exactly one document is affected and any plan to shrink it should aim WELL UNDER
   the cap, not at it.
   **Consequence: a `ctx_search` zero is NOT evidence whenever the answer could
   live in `docs/currentstate.md`** — the canonical state file is exactly the
   place a stale claim hides. Cross-check with grep before concluding "nothing
   references X".
2. **No `path` means the scan is refused**, not silently mis-rooted: `.` resolves
   to `$HOME` (addendum E) and the call errors with *refusing to scan '.' — it
   resolves to a broad or privacy-protected directory*. Always pass an absolute
   repo `path`.
3. **`ctx_read` on a project file INJECTS THE RULES**: the full `AGENTS.md`
   ("Rules in scope for this file") is appended to the payload — ~4k tokens in
   this repo — and truncates the result when the budget runs out. Cause:
   `rules_scope = "both"` in `.lean-ctx.toml`. Not a defect, a cost to know before
   reading many files; the key is security-sensitive and pinned to the file's
   contents, so changing it needs `lean-ctx trust` again.
4. **`ctx_search` regex is line-based and case-sensitive**: a pattern cannot span
   a line break, so a phrase split across two lines will not match however it is
   written, and `AMBI` does not match `ambiguous`.
5. **`ctx_patch` returns a RECEIPT**: every successful edit reports preimage and
   postimage `blake3`, byte counts, mtime, and a bounded redacted diff — so an
   edit's identity is recorded rather than asserted. Its errors are specific: a
   wrong `old_string` guess came back naming the CRLF endings and the nearest
   matching line.

6. **`ctx_shell` is PowerShell, and its allowlist validates EACH
   `;`-separated segment's first token.** Two failure modes, both measured:
   `2>/dev/null` is parsed as a redirect to the path `/dev/null` (resolved as
   `C:\dev\null`), so the command errors and prints **nothing at all** — an empty
   result that reads exactly like "no matches found", which is how a stale
   citation appeared not to exist in this repository until the same grep was
   re-run without the redirect. And `ls -la` fails because `ls` is
   `Get-ChildItem` with different flags. A one-liner dense with `$` variables and
   backticks is also split into fragments whose first token is no longer a binary,
   and the whole call is then hard-blocked (`<file>.md is not in the shell
   allowlist`). **Keep `ctx_shell` commands single-purpose, and never treat an
   empty result as evidence until the command is known to have run.**

Working rule that follows: `ctx_search` for orientation across the tree, but treat
its zero as provisional (fact 1); `rg` for anything that might sit in a large file or
span lines; `ctx_read mode="lines:N-M"` for a window; and `ctx_patch` for edits.
Measured 2026-09-18: the native `code_search` tool is WORKING AGAIN (its earlier
`uv_spawn` ENOENT failure is gone — it found `T-GPLR-44` at plan line 2633), and
`rg` 15.0.0 is on PATH at `~/.kimi-code/bin/rg` with `rg` already in the global
ctx_shell allowlist extras. So `rg` is the COMPLETE, non-truncating search and
`ctx_search` is the CONVENIENT, incomplete one — pick accordingly, and prefer `rg`
whenever the answer could be in `docs/currentstate.md`.

## Where current state lives (resplit 2026-09-24)

`docs/currentstate.md` remains the canonical current-state record, but it no longer
holds every historical entry. The initial split on 2026-09-18 moved entries
through 2026-09-16 into five contiguous shards after the file reached 557,144 B
and became invisible to `ctx_search` (addendum H, fact 1). The 2026-09-24
resplit applied the same rule to the entries added since then, and the 2026-10-02
and 2026-10-10 resplits repeated it as the live file grew back over the band.

| Part | Where | Size after resplit |
| --- | --- | --- |
| Recent dated entries (2026-09-23 .. 2026-09-24) | `docs/currentstate.md` | 25 entries |
| Historical entries (2026-08-18 .. 2026-09-22) | `docs/currentstate/*.md` (11 shards) | 11.3-147.0 KB each |
| Derived index of archived entries | `docs/currentstate.md` | 196 rows |
| Live non-entry state ("Known gaps / risks", "Blocked / escalated") | `docs/currentstate.md` | bottom |
| Complete live file after resplit | `docs/currentstate.md` | 149,123 B |

Rules that follow:

- **New entries go at the top of the `Recent entries` block** in `docs/currentstate.md`.
  A later resplit may move OLD entries, but it never edits entry text in place.
- **Find an older entry by its derived index row**, which gives
  `<date> -- <shard>:<line> -- <entry>`. `rg` across `docs/currentstate/` is the
  better tool when the date is unknown.
- **Both splits are mechanically recorded.** The initial proof remains in
  `docs/currentstate/archive-manifest.json`: it reconstructs the original 557,144 B
  file byte-for-byte (`8d1c5e1be349f3e4b85540a695b24f68851b86cdbaf6db701a269a2c9d2c7ea4`).
  The latest resplit is `docs/currentstate/resplit-manifest-2026-10-10.json`: it records
  the 402,485 B pre-resplit LF source hash
  (`896b4a83f9fdffe3375013172df85b3ed2aac35e871c7c3fbc4ffb734faebcea`),
  all 100 dated entry-body hashes, the six new per-day shard bodies, and the
  disposition of the generated organization/index block.
- **Verify from disk, not from memory:**
  `python tools/resplit-currentstate.py --verify` re-hashes the five pre-existing
  shards, every new shard body and every apply-time entry body, checks that the
  live Recent entries remain present and ordered, and re-derives every index row
  from the shard files. The tool is wired into every non-GPU host suite.
- **A failed apply can be rebuilt from the committed pre-split source:**
  `python tools/resplit-currentstate.py --repair-from-git --git-ref <ref>` is allowed
  only when the failed manifest's source hash matches that committed blob. This was
  used once during the 2026-09-24 split after verification caught a dated-addendum
  recognition bug and inconsistent trailing-blank hashing; the repaired result
  passed before any acceptance claim.
- **When a shard or the live file approaches the cap**, split again by the same
  method and add a new manifest. Never reorder or silently reword existing entries.
- **The cap is guarded, not remembered.** `tools/check-doc-sizes.py` (host-only, about a second,
  no GPU and no mutex) scans every tracked text file and FAILS LOUDLY (exit 1) when one reaches
  the fail band, naming the file, its size as a percentage of the band, and the split remedy.
  It runs automatically for the host-only suites in `tools/run-tests.ps1` (`-Suite host`,
  `-Suite telemetry`), so the routine host validation covers it; standalone it is
  `python tools/check-doc-sizes.py --top 10`. The band is a CALIBRATION to the measured bracket
  (174,707 B proven NOT skipped; 557,144 B proven skipped), never a verified cap value:
  `--warn`/`--fail` override it, `--strict` makes a warning fail, and `--selftest` exercises the
  classification boundaries with negative controls (7/7 cases, including exactly-at-threshold).
  A file in the FAIL band is to be treated as ALREADY invisible to `ctx_search`; the remedy is
  the same verbatim split, not a bigger search.

The same convention was applied to the executable plan on 2026-09-20: before its
split `docs/plans/generic-prefill-layer-residency-plan.md` held all 20 task
blocks (274,413 B, 57.2% of the fail band); the 18 closed blocks moved VERBATIM
to `docs/plans/generic-prefill-layer-residency-archive.md` (221,619 B on disk)
and the live file keeps only in-progress/draft blocks (55,984 B on disk; LF
committed sizes differ under autocrlf) plus the index of
archived blocks. `docs/plans/archive-manifest.json` records the mechanical
split — including BOTH sha256 forms (worktree CRLF and git blob LF, which
differ under `core.autocrlf`) — and `python tools/split-gplr-plan.py --verify`
re-proves the byte-exact reconstruction from disk any time. RESPLIT
2026-09-21: once the live file grew with new closures, that first verify went
historical (it hashes the pre-split original). The NEXT and future splits are
`python tools/resplit-gplr-plan.py`: --apply moves newly-closed blocks to the
archive VERBATIM and rebuilds the live header's archived-block index;
--verify re-proves the CURRENT state byte-exactly against
docs/plans/resplit-manifest-2026-09-21.json. Closed task blocks
are never edited in place: a closure appends its RESULT in the live file, and
the block moves on the NEXT split. Search across the archive with `rg`, same
rule as the currentstate shards.

2026-10-10 resplit (current, and the first cut since the 2026-10-02 one). The
2026-09-25 cutoff had grown back to 504,027 B on disk, so the cut moved to
2026-10-03: 51 entries (2026-09-25, 2026-10-01, 2026-10-02) moved VERBATIM into
`docs/currentstate/2026-09-25.md` (17,639 B), `2026-10-01.md` (42,896 B) and
`2026-10-02.md` (266,625 B, the 38-entry day that dominated the file). The live
file is 173,416 B on disk (171,620 B LF) with 18 live entries and a 281-row
derived index. `--verify` PASSES: 13 pre-existing shards byte-exact, 3 new shard
bodies exact, 69 entries hash-exact. Record:
`docs/currentstate/resplit-manifest-2026-10-10.json`.

Two deviations were required by this cut and are recorded here so they are not
re-derived as defects:

1. Two STRAY entries had been appended BELOW the risk tail by the earlier
   damage/restore. One is a `2026-09-24` heading whose separator is an em dash
   ("Nested engine rebuild and host-suite provenance recheck"), which
   `DATE_HEADING_RE` cannot match because that regex requires a colon, so it was
   never treated as an entry and rode along as body text. The other is a
   colon-form `T-GPLR-07 CUDA SEMANTIC-QA SMOKE TIER PASS (50/512)`, which
   `parse_entries` DOES match even though it sits in the verbatim tail -- so ANY
   cut would have tried to regenerate `docs/currentstate/2026-09-24.md` from it
   and collided. The colon-form live copy was dropped (byte-identical copies
   already survive in that shard) and the em-dash block was moved verbatim into
   it, which is why neither appears in the live file now.
2. That shard was itself carrying the SAME `T-GPLR-07` entry TWICE (17 headings,
   16 unique entries) -- more residue of the same episode -- and was deduped to
   16 unique entries, then took the em-dash block back to 17. Consequence, stated
   plainly: the 2026-10-02 manifest body hash for `2026-09-24.md` no longer holds,
   so that manifest verifies only up to the point this cut was applied. The
   method already allows a pass to go historical; this is the first time it did
   so by a deliberate dedupe rather than by a later resplit.

**Known cosmetic defect, NOT fixed:** `shard_header()` used to hardcode the
2026-09-24 resplit date and the 2026-09-24 manifest name into every new shard,
so shards generated by the 2026-10-02 run point at the wrong manifest. It is now
derived from `RESPLIT_DATE`/`MANIFEST`, but the shards already written keep the
stale line. The header sits above `HEADER_LINES` and is excluded from the body
hash, so this is cosmetic and never affected `--verify`.

## GPU busy gate in with-gpu-lock.ps1 (contention defense, 2026-09-21)

The GPU mutex `Global\AI-GPU-EXCLUSIVE-v1` is cooperative: it excludes only
projects that acquire it. A non-conforming project can hold VRAM and run
compute DURING a mutex-held arm and poison it - uniformly-inflated
per-layer compute with normal transfer ratios, teardown `cudaFree` OOM
(exit 0xc0000409). Measured 2026-09-21: deepseek_v4.exe held ~16.5 GiB during
a mutex-held host suite (two fixtures crashed, both PASS on a free-GPU rerun),
and the same signature contaminated the recorded 200k remeasure (the
"+67.4 s rebuild-OFF pass-2 excess" was withdrawn as confounded in T-GPLR-50).

The wrapper therefore probes `nvidia-smi --query-compute-apps` and behaves as
follows:

- **Pre-run (after acquiring the mutex):** any visible compute process first
  gets a grace window (`-BusyGraceSeconds`, default 30 s) - a pre-existing
  holder usually tears down once it loses the mutex - then the wrapper
  **refuses to run with exit 125** naming the process, unless the caller
  passes `-AllowBusy` (which runs and says so in a warning).
- **Post-run:** the probe runs again after the command exits. A process that
  ARRIVED during the run did not exist at the pre-check; it is caught here
  and the verdict is annotated.
- **Verdict fields:** `gpu_pre_run` and `gpu_post_run` carry
  `clean`, `probe-unavailable` (nvidia-smi missing/errored - the run proceeds
  UNVERIFIED rather than blocking), or `"<pid> <exe-name>; ..."`; `refused_busy`
  is set on the exit-125 path.
- **Provenance fields (added 2026-09-22, additive - the fields above keep their
  names, values and meanings):** `tag` and `tag_source` (`explicit` when the
  caller passed `-VerdictTag`, `derived` when the wrapper derived it from the
  command), `gpu_probe_source` (`nvidia-smi` for a real query, `stub` when
  `GPU_BUSY_PROBE_CMD` drove it - a stubbed probe is NOT evidence about the
  card), and `gpu_pre_status` / `gpu_post_status`, which spell the same evidence
  as a fixed vocabulary: `clean` | `busy` | `unavailable` | `not-probed`.
  `not-probed` is what a run that ended before the probe (mutex timeout, busy
  refusal) records: ABSENCE, never a default of `clean`.
- **A probe that cannot be TAKEN is never recorded as `clean`:** a non-zero
  nvidia-smi exit OR output that is nonempty but carries no parseable row (a
  dropped `--format` flag, a driver banner, a changed output shape) both mean
  `probe-unavailable` / `unavailable`, and the run proceeds UNVERIFIED rather
  than blocking. Until 2026-09-22 the unparseable case was reported as `clean`,
  which made a probe that answered nothing indistinguishable from an idle card
  in every wrapped arm's verdict.
- **Exit code 125** is reserved for the busy refusal (PASS/FAIL/TIMEOUT are
  unchanged).

### Which TREE and which BINARY a verdict describes (`fields.provenance`)

Every verdict written through `tools/arm-verdict.ps1` (dot-source it) carries
`fields.provenance`, because a verdict that cannot name the revision its binary
was built from stops describing anything the moment someone edits a source.
Measured 2026-09-22: a control arm passed at 16:28 against the 16:07 build, the
engine sources were edited at 16:31:13, the tree was rebuilt at 16:31:58, and
nothing in the record noticed - the verdict held an exe hash and no consumer
compared it to anything. Note the exe hash is the WEAKER anchor of the two: the
streaming code lands in `llama.dll`, and a relink churns the exe hash while the
engine is unchanged.

| field | meaning |
|---|---|
| `source_scope`, `source_root`, `source_head` | which engine tree, and its nested HEAD |
| `source_digest` | SHA-256 prefix over HEAD + the full content diff of tracked changes + the CONTENT of untracked files. Content, not mtimes: reverting an edit returns the earlier digest |
| `source_changed_tracked` / `_untracked`, `source_newest_change_path/_utc` | what moved, and the newest change |
| `source_changed_paths` (+ `_truncated`) | a bounded manifest (50) of the changed / untracked paths, so the checker can NAME what drifted instead of only reporting that something did |
| `binary_exe`, `binary_exe_sha`, `streaming_lib_sha`, `modules`, `binary_dir`, `binary_built_utc` | the binary the command names - its exe plus the `llama.dll` / `ggml*.dll` beside it |
| `sources_newer_than_binary`, `sources_newer_detail` | newest changed source vs the NEWEST artifact of the build: catches "edited but not rebuilt" |
| `origin` | `launch` / `post-run` (the wrapper, before and after the command) or `verdict-write` (any other writer) |
| `provenance_delta.source_changed_during_run` / `binary_changed_during_run` | the tree or the binary moved WHILE the arm ran |

- **Where it is captured** is not only the wrapper: the arm drivers write their
own verdicts for their own tags (measured: `gplr53-a4-pin.verdict.json` carries
none of the wrapper's fields), and those are the arm verdicts the record cites.
The capture therefore lives in `Write-ArmVerdict`, and an arm's binary is found
from the run's own `<tag>.started` marker - which already records the arm's
command - so **no driver needed a change**. A writer that names no binary
records `binary_state=not-supplied`: absence, never a guess.
- **Nothing here blocks a run.** A capture that cannot be taken is recorded as
data (`source_state` = `not-a-repo` | `git-missing` | `missing` | `error`, with
`source_error` text), and the arm proceeds exactly as before.
- **`tools/source-revision.ps1`** owns the digest and the decision rule
(`Get-ArmProvenance`, `Format-ArmProvenance`, `Compare-ArmProvenance`);
`. tools/source-revision.ps1` to use them. It neutralises
`$ErrorActionPreference` around its git calls on purpose: PowerShell 5.1 turns a
native command's stderr into a TERMINATING error under `Stop`, which made
`git rev-parse` outside a repository abort the capture instead of reporting
`not-a-repo`.
- **`tools/check-arm-provenance.ps1`** is the reader: `-Dir <dir> -Tag <tag>` or
`-Verdict <file>`, `-Json` for machine output, `-Selftest` for the host-only
fixtures (registered in the host suite as `[arm-provenance]`).

| exit | verdicts | meaning |
|---|---|---|
| 0 | `CURRENT` | the arm still describes this tree, and the binary it ran is unchanged |
| 1 | `STALE-SOURCES`, `SOURCES-NEWER-THAN-BINARY`, `SOURCES-CHANGED-DURING-RUN`, `BINARY-CHANGED-DURING-RUN`, `STALE-BINARY` | do not quote this arm as current evidence |
| 2 | `NO-PROVENANCE`, `NO-VERDICT`, `CANNOT-EVALUATE`, `BINARY-UNKNOWN` | **NOT A PASS** - cannot certify is not "fine" |

Measured boundary: of the **101** verdicts saved in `build/llama-cuda/verdicts/`
before the mechanism landed, **0 certify (exit 0), 101 cannot-certify (exit 2),
0 stale** - nothing already recorded is retro-certifiable; a re-run is what
produces a certifiable verdict. As of 2026-09-22 one arm on hardware is
certifiable: the smoke's (`build/llama-cuda/gpu-smoke-arm.verdict.json`, head
`23e5d1b6e617`, digest `BC5E1BBE8D0B30A0`, `llama.dll 46628B7CDA8FAFA1`).

### The provenance GATE: binding at the launchers

A capture nothing requires is a suggestion, so the requirement lives where this
program's own arms launch. `Assert-ArmProvenance` (in `tools/arm-verdict.ps1`,
beside the verdict convention) takes `-Dir`, `-Tags` or `-SinceUtc`, `-Label`,
`-AllowUnprovenanced` and returns `$true` when the run may pass. Per arm it
requires: a `provenance` capture, `source_state=git` with a 16-hex digest,
`binary_state=hashed`, and none of the capture's own anomalies
(`sources_newer_than_binary`, `sources_changed_during_run`,
`binary_changed_during_run`).

- **Freshness vs the current tree is NOT this gate's business.** It stays the
checker's verdict and is printed here as a `NOTE`, because failing a run whose
evidence was sound when it was written would make an arm's exit code depend on a
concurrent actor.
- **An empty selection REFUSES.** A launcher that asks the gate about arms and
finds no verdicts has no evidence to certify; a gate that shrugs there is exactly
the silent pass the mechanism exists to remove.
- **Wired in:** both GPLR-53 drivers gate their own arms at exit and set exit
**10** on refusal (distinct from an arm FAIL `1` and from `124`/`125`); the
session launcher gates each step's tags, forwards `-AllowUnprovenanced` to the
drivers, and fails with the same `10`; the GPU smoke gates its arm before
writing its chain verdict and copies `arm_source_head` / `arm_source_digest` /
`arm_streaming_lib_sha` / `arm_binary_exe_sha` / `arm_provenance_complete` into
it. The gate re-scores nothing: an A4 arm's band and fields are untouched.
- **The escape is explicit and recorded:** `-AllowUnprovenanced` continues the run
and appends `WAIVED label=... arms=... note=...` to
`<verdictDir>/provenance-waivers.log`. It is never implied by a missing check.
- **The refusal path is proven host-only** in `tools/test-arm-verdict.ps1`
section 14 (16 cases): capture stripped -> refused; no binary identity ->
refused; binary predates sources -> refused; no verdict for a tag -> refused;
empty selection -> refused; waiver -> returns true AND writes the log; plus a
STATIC guard that all four call sites still contain the gate call (static on
purpose - a driver cannot be run host-only).
- **Sensitivity, measured and bounded:** the digest covers the whole nested tree,
while the staleness MTIME relation uses only compile-relevant paths
(`.c .cc .cpp .cxx .cu .cuh .h .hh .hpp .hxx .m .mm .s .asm .inc .cmake .def .rc`,
`CMakeLists.txt`, `Makefile`). Without that split, another actor's scratch
`.tmp-split/*.diff` read as "the binary predates its sources" for every arm. The
list is the one judgement call in the mechanism; change it and nothing else.

One measured caveat about sensitivity: the digest covers the WHOLE nested tree,
so any new file in it - including scratch - reads as drift. Observed live on
2026-09-22 while this mechanism was being written: the digest moved twice in an
hour and the rule correctly returned `STALE-SOURCES` naming
`.tmp-split/n.*.diff`, another actor's scratch files. That is the intended
error direction (refuse, then explain), and the path manifest is what makes the
explanation one line. If the noise becomes a problem, the refinement is to scope
the untracked set to build-relevant paths - a judgement about this tree, not a
mechanical edit.

Tests can stub the probe for host-only branch testing by setting
`GPU_BUSY_PROBE_CMD` to a command that prints nvidia-smi-compatible CSV
(pid, process_name[, used_memory]); the stub's non-zero exit means
probe-unavailable. The six branches (clean / busy-refuse / busy-allow /
probe-unavailable / busy-clears-in-grace / busy-appeared-post-run) are
validated under `build/gpu-gate-tests/` (`run-gate-cases.ps1` covers five;
the appeared-post-run case runs the real wrapper against a flipping stub).
`tools/test-arm-verdict.ps1` is the TRACKED and always-runnable form of this
coverage (the `build/gpu-gate-tests/` harness is the historical one): stubbed
probes, private per-case mutex names, and a verdict-contract section that fails
if the wrapper stops persisting the evidence it prints, if a pre-existing field
changes shape under a consumer, or if an untaken probe is recorded as clean. Its
single section that needs the REAL shared lock reports a SKIP - never a failure -
when another project holds it, so it is safe on a shared machine, and
`tools/run-tests.ps1 -Suite host` runs it as `[gpu-lock]`.
## Detached runs and waiting (convention, 2026-09-18)

How to start long work and how to find out what happened to it, without
watching it. Consolidates the detached-job facts that were scattered across
addenda E-G plus the two conventions that prevent the mistakes below.

**Two different questions, two different sources.** Do not conflate them, and
do not answer one with the other's evidence:

| Question | Source | Notes |
| --- | --- | --- |
| *Did it start?* | the launch handshake (`job_id`) **and** the `.started` marker | Two different halves, both wanted: the job id says whether the launch was ACCEPTED (and why not, when the tool rejects it); the marker says whether the SCRIPT BODY BEGAN. The marker is what closed the absence ambiguity below — `Get-ArmRunState` returns `never-started` when no marker appears, measured 2026-09-18 against a launch that died on a relative path. |
| *Did it finish, and how?* | the `.done` sentinel beside its verdict | See the next section; one file check, no log tailing. |

**Launch.** `ctx_shell` with `run_in_background: true` returns a job id —
observed form `shell_<16 hex>` (e.g. `shell_ef7e71caa67cfb45`) — and returns
immediately. The job keeps its `timeout_ms` (max **3600000** ms) after the
~110 s foreground cap; that cap is documented tool behaviour, so a foreground
command that overruns is still detached into a pollable job rather than lost,
but it must then be polled by job id. **Pass ABSOLUTE paths in a background
command: `cwd` does not apply to it.** Measured the hard way on 2026-09-18 — a
detached `powershell -File tools/smoke-gpu-lock-ctxshell.ps1` died in under a
second with `The argument ... does not exist` (relative path resolved against
`$HOME`, the server's workspace root per Addendum E), exit 1, while the file
check for its sentinel simply said `ABSENT`. Absolute `-File` path: same
command, exit 0, 15.4 s.

**Poll and cancel.** `background_action: "status"` with `job_id` returns the
job state plus accrued output and the exit code; observed states `running`,
`completed`, `failed`. `background_action: "cancel"` stops it. An evicted or
expired job returns a structured *lookup error*, not a stale status. Status is
how a launch mistake is caught; it is not how a finished run is read — that is
the sentinel's job.

**The rule against unconditional sleeps.** A wait must be **conditional and
productive**: it should name the observable it is waiting for, return the moment
that changes, and print the *results* in the same call. Waiting is otherwise
idle, and idle waiting costs the whole turn.

- **Measured negative example (2026-09-18):** two `sleep 170` calls while a
  four-arm A/B ran. They blocked the turn, produced one useful outcome between
  them (being interrupted twice), and could not have finished early even if the
  run had — the sleep does not know what it is waiting for. The job did not need
  the agent to make progress, so the waiting bought nothing.
- **Accepted shell shape:** a bounded loop on the condition, then the analysis in
  the same call — `for i in $(seq 1 28); do if [ -f <sentinel-or-summary> ]; then
  break; fi; sleep 20; done` followed by the tables and criteria. Same wall-clock
  ceiling, but it returns early and hands back answers instead of "still
  running".
- **Accepted library shape:** `Wait-ArmVerdict -Dir <dir> -Tag <tag>
  -TimeoutSeconds N` in `tools/arm-verdict.ps1` — returns the verdict the moment
  the sentinel appears, `$null` on timeout. Measured: 0.01 s when already
  finished, 3.02 s bounded on timeout.
- **Best shape: do not wait at all.** Make the wrapper compute and write what
  you would have waited for, so the run leaves its result where a single later
  check finds it. This is what the sentinel convention below exists to enable.

The whole sequence, as it is actually run (launch, then one check, no polling):

```powershell
# 1. LAUNCH (absolute path; keep the returned job id so "did it start" is answerable)
ctx_shell(command="powershell -NoProfile -ExecutionPolicy Bypass -File C:/Development/AI/qwen38GZI/tools/run-gplr36-hostmem-locked.ps1",
          run_in_background=$true, timeout_ms=1200000)   # -> shell_<hex>

# 2. LATER, ONE CHECK (no loop, no log tail) -- absent means "not finished"
ls build/llama-cuda/verdicts/run-gplr36-hostmem.done
cat build/llama-cuda/verdicts/run-gplr36-hostmem.done   # e.g. PASS 0 <utc-iso> run-gplr36-hostmem
```

Only if that check is `ABSENT` **and** you need to know why: one
`background_action: "status"` on the job id. That combination is the complete
diagnosis — sentinel for the outcome, status for the launch — and neither
replaces the other.

**Known limits, so this is not over-read.** The app terminal's `process_type:
"BACKGROUND"` is **not implemented in this build** (`not implemented` error);
launch detached through `ctx_shell` instead. A detached job survives interrupts
of the agent's own foreground commands — measured, the honest A/B run outlived
two of them — so a job is never lost merely because the agent moved on. And
nothing here makes a GPU run cheap: the wrapper above costs one mutex hold and
seconds of CUDA, and the rule that expensive model runs need a recorded command
and are not run merely for confidence is unchanged.

## Arm verdicts, the start marker and the `.done` sentinel (convention, 2026-09-18)

A GPU arm run does not have to be watched. Every arm leaves up to three files:

```
<dir>/<tag>.started        START MARKER, written at launch, before the heavy work
<dir>/<tag>.verdict.json   machine-readable status, exit code, timings, fields
<dir>/<tag>.done           sentinel, written LAST
```

**Which file exists IS the state.** One call — `Get-ArmRunState -Dir <dir> -Tag
<tag>` — answers the whole question, with no polling and no log tailing:

| Marker | Sentinel | State | Meaning |
| --- | --- | --- | --- |
| absent | absent | `never-started` | the launch never got as far as the script body |
| present | absent | `running` | started, not finished (pid alive) |
| present | absent | `died` | started, then vanished with no verdict — pid is GONE |
| present | present | `finished` | read the verdict; this is the only state that reports an outcome |
| absent | present | `finished` + `anomaly` | the marker was deleted mid-run; not reachable through the wrappers, so a reader says so rather than quietly trusting the verdict |

**Why the marker exists:** without it, a missing `.done` conflates "never
started" with "still running". Both were hit on 2026-09-18 — a detached job given
a relative `-File` path died in under a second, and two unconditional `sleep 170`
waits watched a run that never needed watching. The job id answers whether the
LAUNCH was accepted; the marker answers whether the SCRIPT BODY BEGAN. Neither
replaces the other, and the pair is the complete diagnosis.

**The rules that make these files worth reading:** the marker is written at
launch, the verdict on exit, and the `.done` LAST — so a `.done` implies a
complete verdict beside it and a `.started` implies the work actually began. And
**all three are deleted before** the run starts (`Clear-ArmVerdict`), so a state
from an earlier run at the same depth and vehicle can never be read as the
current run's. That stale-state case is the failure mode that makes hand-rolled
completion files untrustworthy, and it is what `tools/test-arm-verdict.ps1`
exists to guard.

Where the files land, and the tag:

| Path | Written by | Tag | Dir |
| --- | --- | --- | --- |
| `tools/with-gpu-lock.ps1` (every `run-*-locked.ps1` wrapper) | the mutex wrapper, on the normal path **and** from its `finally` | derived from the command (inner script leaf: `run-gplr36-hostmem.ps1` -> `run-gplr36-hostmem`; else the exe leaf; else `gpu-command`) | `build/llama-cuda/verdicts/`, or `-VerdictDir` |
| `tools/run-gplr19-rowcache-ab.ps1` (acquires the mutex itself) | the driver, on the normal path **and** from a termination handler | `rowcache-<vehicle>-k<K>` | the rung root |
| `tools/smoke-gpu-lock-ctxshell.ps1` | the wrapper, plus the arm's verdict from the wrapper above | `gpu-smoke-ctxshell` (chain) and `gpu-smoke-arm` (arm) | `build/llama-cuda/` |

Status is **derived from the exit code** (`0` PASS, `124` TIMEOUT, else FAIL);
only the termination path sets it explicitly (`ERROR`), and that path still
carries a non-zero code and the exception text in the `error` field. A run that
dies for an unexpected reason therefore cannot look like a run still in
progress. `tools/run-gplr19-rowcache-ab.ps1` now also exits `2` when criteria 1
or 2 do not pass; previously a NOT-PASSED rung exited `0`.

All three writers (the table above) write the marker at launch with the same tag
and directory as the verdict and sentinel, so ONE tag addresses the whole state.

Host-side readers, in `tools/arm-verdict.ps1` (dot-source it):
`Write-ArmStart`, `Read-ArmStart`, `Write-ArmVerdict`, `Read-ArmVerdict`,
`Clear-ArmVerdict`, `Test-ArmMarkerAlive`, and the three bounded waits —
`Wait-ArmStart` / `Wait-ArmVerdict` (each returns the moment its observable
appears, or `$null` on timeout: never an unbounded sleep) — plus
`Get-ArmVerdictPaths`, `Get-ArmTagFromCommand`, and `Get-ArmRunState` - and the
GPU busy probe helpers `Get-GpuComputeApps` / `Format-GpuBusy` (stub point
`GPU_BUSY_PROBE_CMD`).
`Get-ArmRunState` is the one call that answers the whole question:

```powershell
. tools/arm-verdict.ps1
$s = Get-ArmRunState -Dir build/llama-cuda/verdicts -Tag run-gplr36-hostmem
switch ($s.state) {
  'never-started' { 'the launch never began -- check the job id for why' }
  'running'       { 'in flight; nothing to read yet' }
  'died'          { 'started and vanished with no verdict -- killed or hard crash' }
  'finished'      { "$($s.verdict.status) in $($s.verdict.duration_s)s" }
}
```

This changes **how a run is observed, never what it measures**: no arm's flags,
criteria, or telemetry changed, and the verdict only restates what the run
already decided. CPU-only, no CUDA: `powershell -NoProfile -ExecutionPolicy
Bypass -File tools/test-arm-verdict.ps1` (all cases must pass; it takes the
mutex around `cmd.exe /c exit N` only).

**Verified end to end (2026-09-18).** The smoke arm (`tools/smoke-gpu-lock-ctxshell.ps1`)
was launched detached through `ctx_shell` (`run_in_background`) and then **not
watched**: one file check at the end found `gpu-smoke-arm.done` (`PASS 0`,
10.8 s, arm command captured in the verdict) and `gpu-smoke-ctxshell.done`
(`PASS 0`, 15.4 s, fields `arm_exit=0 checker_exit=0 fetch_events=320
tg_text_bytes=21 cuda_path_empty=true`), with the GPU back to 0 MiB. The
driver path was verified without the GPU: `-AnalyzeOnly` on a COPY of the
honest K=6 root left `rowcache-honest-k6.done` = `PASS 0` with `crit1/crit2`,
`gain_tok_s` and `staged_bytes_per_round` in its fields, and the no-traces
refusal left `rowcache-honest-k4.done` = `ERROR 1` carrying the full refusal
text in `error` and `[FATAL]` in `driver.log`.

**The start marker closed the ambiguity that the sentinel alone could not.**
Measured end to end on 2026-09-18, same tag, four real processes:

| Situation | `Get-ArmRunState` |
| --- | --- |
| a detached `ctx_shell` job given a RELATIVE `-File` path (resolved against `$HOME`, no `cwd` for a background job) | **`never-started`** — and the job id independently reports `failed`, exit 1, with the reason |
| the same command launched detached with an ABSOLUTE path, checked ~5 s in | **`running`**, `alive=True`, pid and start time in the marker, no sentinel yet |
| the same run checked once at the end | **`finished`**, `PASS 0`, 17.5 s (the arm tag `PASS 0`, 10.8 s) |
| a marker-holding process killed with `Stop-Process -Force` (no `finally`, no `trap`) | **`died`**, `alive=False`, no sentinel |

That is the whole point: a launch that never began is now distinguishable from a
run in progress **without** the job id, and the job id is still what says *why* a
launch was rejected. `Wait-ArmStart -Dir <dir> -Tag <tag> -TimeoutSeconds N` gives
the bounded version of the same question for a launcher that wants to confirm its
job landed before walking away (returns in 0.00 s when the marker exists,
`$null` on timeout).

Two limits remain, stated so the marker is not over-read. **Liveness is
best-effort**: `died` is claimed only when the recorded pid is known to be gone
on the same host, so a pid that has been REUSED by an unrelated process can make
a dead run read as `running` — the authoritative answer for a completed run is
always the verdict, never the marker. And the verdict is still written from a
**termination handler**, not a watchdog: a hard-killed process writes no verdict,
which is why its state is `died` rather than `finished` — an absent sentinel must
never be reported as a passing run.
## copy_complete host-wait semantics (T-GPLR-52 AC3, 2026-09-21)

`copy_complete` is a HOST-side event-wait measurement, not DMA time. It is
produced in `wait_slot_ready` (llama-layer-streaming.cpp): the host blocks on
the slot's `ev_copy_ready` and reports

    transfer_us     = host_submit_us + ready_latency_us
    host_submit_us  = enqueue time (t_copy_enqueue_done - t_copy_submit)
    ready_latency_us= the blocking wait (event sync return - enqueue done)

Because the copies are enqueued ASYNC on the copy stream while the compute
stream runs ahead, `transfer_us` legitimately includes standing behind
concurrent compute and queued copies. The measured law (T-52 A1, r = +0.998
at 200k): the wait IS overlapped compute; per-copy cost scales with prompt
length for identical bytes (163/943/3003 ms at 4k/50k/200k). Every staging
number derived from copy_complete is therefore "host-observed cost", never
wire time. Phase discipline: PP stats must filter copy_complete to phase=0;
TG micro-copies (phase=1) drag p50 by orders of magnitude (measured 95x at
200k, the T-51 contamination). Since the T-GPLR-52 A3 commit, run_start also
carries ENGINE-DERIVED staging_source + staging_source_match; both telemetry
validators refuse a mismatch, so a trace's staging identity is provable, not
assumed.

True-DMA timing IS possible and already exists: the T-GPLR-35 recon
instrument (--pp-recon 1, default in recorded arms) brackets each bank's DMA
with timing-enabled CUDA events and emits `recon_attr` events with
`copy_gpu_ms` (GPU clock, on the stream that carries the DMA). Measured at
200k on the A3 binary: copy_gpu_ms p50 = 31.5 ms (~14.6 GB/s over PCIe),
identical for mmap-registered and pinned sources, heavy layers 36.3 ms =
exactly the byte ratio. The DMA is ~1.0-1.1% of the host-observed copy cost -
the other ~99% is queueing behind compute. Copy-queue-vs-DMA confusion is
over: cite copy_gpu_ms for wire time, transfer_us for host cost, and never
mix them in one statistic.

## host_ledger closure identity: other_us/loop_us are minus the embed and output steps (T-GPLR-53 drafting recon, 2026-09-21)

`host_ledger` (--pp-recon 1) accumulates its per-launch buckets (patch, setup,
compute, graph_call) over the embed step (step 1), the layer sweep (step 3) and
the output step (step 4), while `sweep_us` starts AFTER the embed step. The
emitter then computes

    other_us = sweep_us - (patch+setup+compute+graph_call+slot)
    loop_us  = other_us - (route+tel)

so the embed and output steps are double-booked and both buckets go negative by
approximately their spans whenever the layer-scoped residue is small. Measured,
exact, four traces: `loop_us + embed_us + output_us` = +0.10/+0.16/+0.13 ms at
gplr52-a2-50k passes 1/2/3 and +0.73/+0.73/+0.70 ms at gplr52-a2-200k. The
T-GPLR-36 "the ledger closes exactly" reading was made while route telemetry
supplied a +4.5 s `other` that masked the -embed; since T-GPLR-39/T-45 the same
algebra reads other_us ~= -embed_us. Reading rule: never interpret other_us or
loop_us alone - add embed_us + output_us back, or read
`loop_us + embed_us + output_us` as the closure residual.

`phase_summary`'s unaccounted (wall - total_compute_us - total_wait_us) is NOT an
unnamed bucket either: at every mmap-registered shape it is the embed step -
embed_us 2246.3 -> 62.5 ms (50k pass 1 -> 2, gplr52-a2-50k), 2482.8 -> 249.2
(200k a2), 2438.2 -> 251.0 (200k a3, adjacent pinned control 251.1/248.6 = NO
embed excess), 1774.1 -> 5.6 (4k gplr51-4k-mmap): 99.7-100% of the pass-1 gap
excess, with the leftover (preload + output + the flat ~0.37 s of sweep host
buckets at 200k) pass-invariant. The pass-1 one-off changes BUCKET with
--copy-source: the pinned path pays it in slot/preload/host_submit (a3-pinned
slot 1827.8/322.4, copy host_submit p50 110.0/42.6 ms per bank) instead of the
embed step. T-GPLR-53 (draft) pre-registers the mechanism probe for the embed
step's excess; cite this section before attributing any pass-1 PP gap.


## Greedy identity at u >= 4096: the arm rule (T-GPLR-54, owner decision 2026-09-22)

At prefill shapes at or above u4096 (single-chunk prefill of a 4096-token
prompt), greedy-id streams are NOT id-equivalent to multi-chunk prefill, by
design of batched kernels: the recorded u-arms (gplr38) differ from u512 by
exactly ONE bounded 7-id template insertion at index 41 with byte-exact tail
realignment (`tools/analyze-gplr54-ubatch-identity.py`, selftest 10/10), and the
mechanism (near-tie tie-break vs confident shift) was deliberately left
undecided (owner decision 2026-09-22, T-GPLR-54 RESULT).

MEASURED UPDATE (same day, owner-invoked A3 session): the margin-band
discriminator ran and returned BENIGN (H1) - margin_u4096(step 40) = 1.28
to a threshold of 21.54; at the flip step itself both arms sat in near-ties
over the same top-2 pair (u4096 0.138 vs u512 0.0127). The undecided
mechanism is now decided benign at this prompt/shape; the RULE below is
unchanged - it remains the standing gate, and a FAIL is still an escalation
candidate (a genuinely new divergence can look different). Evidence:
docs/currentstate.md, the 2026-09-22 A3 entry.

THE RULE: never demand 96-id identity from a u >= 4096 arm; demand the
ID-CHECK. Any arm that changes the prefill chunk shape (ubatch, pp_tokens,
chunk layout), the KV type, or the prefill execution path runs

    python tools/analyze-gplr54-ubatch-identity.py <candidate> <reference>

against a same-session multi-chunk reference (and `--repeat A B` for its
repeats). PASS = IDENTICAL, or BOUNDED-INSERTION with the answer span intact
(C1 prefix past the answer span, C2 one insertion K <= 8 with byte-exact
realignment, C3 template-only inserted ids, C4 repeats id-identical). FAIL =
escalate BEFORE recording any timing number from that session. A check that
cannot evaluate (no tg_tokens) is exit 2, never a pass. Same discipline for
any model change that moves the prefill path: re-run the tool, never assume
the old divergence shape. The needle-answer grader stays the answer gate; the
ID-CHECK grades ids only.

Pair-mode defect, fixed 2026-10-01: until then the two-argument form took its
arguments REFERENCE-first (the reverse of the command above) and exited 0 on
an evaluated FAIL, so the documented command on the recorded u4096 pair printed
FAIL and still exited 0. It now takes `<candidate> <reference>` as documented
and exits 1 on FAIL (selftest `pair-*` fixtures). The recorded T-GPLR-54
default set and `tools/analyze-gplr54-a3-verdict.py` call `id_check(ref, cand)`
directly and were never affected.

## Per-part TG timings: never-taken is not a zero (T-GPLR-57, 2026-09-22)

The row-set TG executor emits one `layer_compute` per layer/round with `compute_us`/`setup_us` (the A+B
sums, unchanged) plus, since F3/H8 (2026-09-14), `attn_compute_us`/`attn_setup_us` (part A = attention +
residual + post-norm + router) and `ffn_compute_us`/`ffn_setup_us` (part B = FFN + shared experts on the
staged rows). Two consumers must not confuse two different things:

- **NOT-TAKEN** - the part fields are ABSENT because the path never measured them. The batch-major TG path
  runs ONE fused layer graph, so it has no attn/FFN boundary at all: `gplr52-a2-*`, every `gplr53-a4-*` arm
  and `gplr56-p1off-4k` are in this class on every binary. `e.get("attn_compute_us", 0.0)` reads this as a
  zero-cost part, which is the defect the guard exists to stop; write `attn_compute_us` only when the key is
  present, and treat absence as "not measured".
- **MEASURED** - present, with at least one part nonzero. A zero INSIDE a measured group is a real measured
  zero (a part under a microsecond) and is not a defect. PARTS-ALL-ZERO (fields present, all four zero) is
  the defect pattern: a group that claims a split and reports nothing.

`python tools/check-tg-part-timings.py --trace <t.jsonl> [--require-parts]` classifies one trace (the path
is derived from the trace's own `rowset_fetch` events, never from its filename); `--census [--root ...]`
classifies every trace under a root; `--selftest` runs the hermetic fixtures. Exit 0 = classified, 1 = a
PARTS-ALL-ZERO defect on any path (checked before the requirement), **2 = refused (a required group is not
measurable) - NOT A PASS**. Registered as
`[tg-parts]` in `tools/run-tests.ps1`; selftest 10/10. Census on 2026-09-22: 444 traces with `layer_compute`
-> **31 MEASURED, 353 NOT-TAKEN, 0 defects**; the 64 row-set NOT-TAKEN traces are all pre-2026-09-14,
including every `gplr13-ladder` rung - so the recorded `0/120` was an unmeasured path, not a free one.

## Process-life markers (`proc_start`/`load_begin`/`load_end`): the pre-sink buffer and `late` (2026-09-22)

`llama_ls_tel_mark` records a process-life marker for Q. The telemetry sink does not exist until the
streaming object's `init` opens it, so markers are BUFFERED and then written, in call order, as the trace's
first lines: `pre_run:1`, a `seq` proving order, and no `run_id`. `test-layer-streaming-tel-mark`
(`ctest -C Release -R layer-streaming-tel-mark`) is the host proof; the trace's `t_us` base is PROCESS
ENTRY (`ggml_time_init` at the top of `main`), not backend init.

- A marker taken AFTER a sink has been flushed is emitted by the NEXT flush and carries **`late:1`**.
  Without that flag it is indistinguishable from a second emission of the same event name (a duplicated
  `load_end`). The engine's teardown, run-end and refusal paths re-flush with `tel_out` immediately BEFORE
  their `fclose`, which is what turns such a marker into a line: before 2026-09-22 it was pushed into a
  buffer that had already been flushed and was silently lost, with no error and no flag.
- A late line's `t_us` is truthful; its LINE POSITION is not chronological - read the timestamp, not the
  position. With no sink at all there is no file to write to, so those markers stay buffer-only.
- There is deliberately no stashed `FILE*`: one buffer, one emission path. A stashed sink would be written
  to after a caller `fclose`d it (undefined behaviour) - the shared test's first case does exactly that,
  which is how the first version of this fix was caught before it shipped.

## PCIe link power state of the laptop GPU (measured 2026-10-13, G23 addendum)

The link of the RTX 5090 Laptop GPU (Gen4 x8, 15.75 GB/s) downshifts when the GPU idles: after about 10 s of GPU utilisation under about 10% `pcie.link.gen.current` goes 4 -> 2 -> 1 (width stays 8), a 32 MiB pinned host-to-device copy takes 2.33 -> 9.15 -> 18.3 ms, and after the idle phase it takes 13-16 back-to-back copies (0.24-0.29 s) to climb back to Gen4 (no penalty after an idle of 5 s or less). A tiny kernel per millisecond, a 10% duty-cycle kernel and a 4 KiB copy per millisecond do NOT prevent it; a continuously spinning kernel (100% utilisation) does. Standalone probe: `tools/pcie-state-bench` (modes 0-5, `build.bat`); live view: `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current,clocks.sm --format=csv -lms 250`. Consequences: a CPU-bound phase longer than ~10 s makes every GPU transfer in it up to 8x slower (the runner's CPU-only prefill, `g79`-`g84`); a transfer-bound timed region that starts after ~12 s of GPU idle pays ~0.25 s at its start. The layer-major and hybrid prefills keep the link busy and are not affected. Do not change the power plan or the driver's power-management mode to hide it (system settings are out of scope); `--gpu-keepalive 1` of the runner is the opt-in software repair.

## Owner's usual server settings (stated 2026-12-07)

The owner normally runs `llama-server` with a q8_0 KV cache (`-ctk q8_0 -ctv q8_0`) and `-fitt 32` (32 MiB of VRAM left free).
Use these in commands and test arms unless a task says otherwise. They are not the code defaults (f16 KV, `-fitt` 1024), so state
the values next to any number measured with others.

Use case (owner, 2026-12-07): an AI server for agentic coding, with many turns on a growing conversation and no one-off long
prompts. Keep context checkpoints on, and judge settings by request time over a multi-turn session, not by cold-prompt tok/s.

## Canonical Build Commands

All commands run from the workspace root in Git Bash.

```bash
cmake -S third_party/llama.cpp -B build/llama-cuda -DGGML_CUDA=ON
cmake --build build/llama-cuda --config Release --target llama-cli
```

Build output lives under `build/` and `out/`, both ignored by `.gitignore`.
Do not use Make or DeepSeek-project build commands for this experiment.

## Dependency Policy

- No new external runtime dependency has been added or requested.
- Python `numpy` is not installed. GGUF metadata inspection used a
  dependency-free parser; do not install numpy unless a task contract
  explicitly requires it and the owner approves.
- Any new library, install, vendoring, include-path, or package-metadata
  change requires owner approval before it happens.
