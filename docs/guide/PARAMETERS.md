# Parameters

Every option below is defined in `third_party/llama.cpp/common/arg.cpp` (flags),
`third_party/llama.cpp/common/common.h` (defaults) and the engine sources (environment
variables). Help text is paraphrased from the source. The source is authoritative
when this file and the code disagree. Check with:

```bash
grep -n '"--lm-prefill' third_party/llama.cpp/common/arg.cpp
```

Every flag also has an environment variable `LLAMA_ARG_<NAME>`, with the leading
dashes removed and the rest uppercased, for example `LLAMA_ARG_LM_PREFILL_UBATCH`.

## 1. Build option

| Option | Default | Effect |
|---|---|---|
| `-DGGML_CUDA=ON` | ON in this repo | CUDA backend |
| `-DLLAMA_LAYER_STREAMING=ON` | OFF | Builds the layer-streaming path. Required by every `--hybrid-moe` and `--lm-prefill` flag |

## 2. Core flags used with the feature

These are stock llama.cpp flags. The values below are the ones the record uses.

| Flag | Used as | Effect |
|---|---|---|
| `-m` | model path | The GGUF file |
| `-c`, `--ctx-size` | `262144` | Context length in tokens |
| `-ctk`, `-ctv` | `q8_0` | KV cache type. q8_0 is about half the size of f16 |
| `-fa` | `on` | Flash attention |
| `-np`, `--parallel` | `1` | Number of slots. The fused and prearm features need `1`. With `--lm-prefill` on DeepSeek V4.1 the auto value resolves to `1` for a local `-m` file (with `-hf` or `--model-url` pass `-np 1`) and a larger one is refused at start-up (`LLAMA_LM_ALLOW_MULTI_SEQ=1` overrides, but every prompt then runs on the ordinary path). Pass `-c` too: without it Laguna and V4.1 allocate 1M tokens and often die at start with a CUDA load error |
| `-b`, `--batch-size` | `32768` | Logical batch. `--lm-prefill` takes `16384` if `-b` is not given; DeepSeek V4.1 and Laguna with one slot take the context instead, capped at `131072` (without `-c`: the model's own length) |
| `-ub`, `--ubatch-size` | not set | Physical batch. `--hybrid-moe` takes `2048` if not given |
| `-fitt`, `--fit-target` | `16000` | Free VRAM to keep per device, in MiB. The owner's keep-free margin. Single value or comma list |
| `-ctxcp`, `--ctx-checkpoints` | `32` | Maximum prefix checkpoints per slot. Default 32 |
| `-cms`, `--checkpoint-min-step` | stock | Minimum spacing between checkpoints, in tokens. `0` means no minimum |
| `-cram`, `--cache-ram` | stock `8192` | Maximum prompt-cache size in MiB. `-1` no limit, `0` disable |
| `--host`, `--port` | `127.0.0.1`, `8034` | Listen address. Keep `127.0.0.1` unless needed |

## 3. Hybrid MoE decode (`--hybrid-moe`)

| Flag | Default | Effect |
|---|---|---|
| `--hybrid-moe` | off | Expert banks stay on the host. A VRAM cache serves most experts. Sets the engine environment variables you did not set, turns `--fit` off, takes `-ub 2048` unless `-ub` is given, and for `-np > 1` takes the unified KV cache unless `-kvu` or `-no-kvu` is given |
| `--hybrid-moe-slots N` | `-1` | Expert-cache slots per layer. `-1` sizes the cache to the `-fitt` margin. With `--spec-type draft-mtp` (or a draft model) the server first adds the speculative context's estimated memory to that margin, because the first sizing runs before the context exists, then takes it out again and sizes the cache once more when the context is allocated (log: `the speculative context is allocated, its N MiB leave the margin`). Before 2026-10-22 it stayed in the margin, which counted it twice: the MoE cache held 28 instead of 41 slots per layer on an 8 GiB card (5,813 against 6,759 MiB in use at idle). Decode with MTP rose by 10.5% on average (26.5 to 29.2 tok/s; Qwen3.6-35B-A3B Q4_K_M, `-c 262000`, q4_0 KV, 3 chat prompts x 2 rounds of 192 greedy tokens, order old-fixed-fixed-old, repeat-to-repeat spread 0.1 tok/s); all six cells were faster, by 4 to 15%. One machine, short generations, context up to about 4.9k tokens. The G42 start log showed 54 of 256 experts |
| `--hybrid-moe-frozen` | off | Deterministic decode. Fixed cache of `--hybrid-moe-slots` slots (16 if unset), no promotions. A cache-hit continuation equals a fresh run. Decode is slower |
| `--hybrid-moe-pool` | off | Experimental. The VRAM expert cache is one pool of expert units in a reserved device address range (memory mapped and returned in 16 MiB handles, `LLAMA_MOE_HYBRID_UPOOL_HANDLE_MIB`) instead of one buffer per layer, and a layer-major pass uses window slots of that pool instead of separate slot buffers; experts already on the card are copied card to card (`LLAMA_LM_POOL_INPLACE=1`: not copied at all, the matmul reads them where they are). Needs a CUDA device with virtual memory management. Layers whose expert slices differ in type or size form separate pool classes; with more than one class the pass keeps its own slot buffers. Measured (one qwen35moe file, one GPU): prefill +5% to +12% at 1k-50k, cache resize 137 ms instead of about 362 ms. Details: [unified-expert-pool-plan.md](../plans/unified-expert-pool-plan.md) |
| `--hybrid-moe-ubatch N` | `0` | Physical batch for the whole run when `-ub` is not given. `0` keeps the stock 512. Prefer `--hybrid-moe-prefill-ubatch` |
| `--hybrid-moe-prefill-ubatch N` | `2048` | Physical batch while a large prompt batch runs under `--hybrid-moe`. `0` turns it off. G42 sets `0` because `--lm-prefill` takes the big batches |
| `--hybrid-moe-prefill-min N` | `1024` | Smallest batch, in tokens, that opens the hybrid prefill window |
| `--hybrid-moe-seed N` | `16` | Seed the expert popularity counts with the routing of the last `N` prompt tokens. `0` off |
| `--hybrid-moe-slow-ms N` | `5` | Log a host expert request or DMA submission that takes longer than `N` ms (`0` = never). Only the log lines change, not the speed. Without the flag, `LLAMA_MOE_HYBRID_SLOW_MS` applies, or 5 |
| `--hybrid-moe-lean-stall-ms N` | `3` | Log a `lean request` (one request served by the host expert team) that takes longer than `N` ms (`0` = never). Only the log lines change, not the speed. Without the flag, `LLAMA_MOE_HYBRID_LEAN_STALL_US` applies (microseconds; there `0` logs every request), or 3000 |
| `--hybrid-moe-ram-lock-mib N` | `0` (off) | Experimental, Windows only. Measured on one machine (DeepSeek V4.1 `UD-Q2_K_XL`, 10k-token prompts, 200 generated tokens, two runs per setting): `N` = 8192 gave 1.13x decode speed with the ring release off and 1.06x with `LLAMA_LM_RING_RELEASE=1` (inside the run-to-run spread), with unchanged disk reads; larger `N` added nothing measurable and the lock held about 7-12 GB; a 51200 MiB lock (with the cap below raised) failed at start with a CUDA out-of-memory error (`docs/plans/dsv4-combo-ring-lock-fit.md`). Keeps up to `N` MiB of the most used experts that are **not** in the video-memory cache page-locked in system memory (`VirtualLock` on the mapped model file; no administrator right). The choice follows the same decaying use score as the video-memory cache, smoothed, and is updated every 5 s with at most 1,024 MiB of new experts (`LLAMA_MOE_HYBRID_RAM_LOCK_S`, `LLAMA_MOE_HYBRID_RAM_LOCK_STEP_MIB`). Locking pauses while a layer-major pass runs. Locked memory survives the working-set trim and is no longer available to Windows' file cache or other programs; `N` is capped at the installed memory minus 32 GiB (`LLAMA_MOE_HYBRID_RAM_LOCK_KEEP_MIB` changes the 32 GiB). Used only when the expert banks are not page-locked as a whole (models larger than the RAM). Log lines `moe_hybrid: ram-lock: ...` report the locked size and the share of expert uses outside video memory that found the expert locked (at most one line per 30 s) |
| `--hybrid-moe-threads N` | auto | Size of the host expert team: the threads that compute expert misses on the CPU; the last one is the engine thread. Auto = the physical cores the process may use minus one (at least 1), on Windows and Linux (set 2026-11-09; replaces the 1 / 2 / 3 rule, which replaced min(8, cores)); with the default pinning that is every physical core except core 0, the interrupt core. Not `-t`: with `--hybrid-moe`, `-t` defaults to 1 unless you give it (prompt batches keep the stock `-tb` default; the MTP draft head inherits `-t`, so `-td` sets it apart). Takes precedence over `LLAMA_MOE_HYBRID_THREADS`, which is still read when the flag is not given |
| `--hybrid-moe-prefill-free-all` | off | Experimental. A layer-major pass frees the expert cache to its floor before it starts. Measured on flint on this card (2026-11-03, one session per arm): at `-fitt 8000` (106 slots at start) +3.5% per request, because the regrow re-uploads about 10 GB at the first decode; at `-fitt 16000` +0.4%, inside the replicate band. Keep it off. With `--lm-prefill-prearm always` on flint it is +9.7% per run (2026-11-03), so keep it off there too |
| `--hybrid-moe-freq FILE` | uniform prior | Expert frequency table (layers by experts, whitespace separated) that fills the cache at start |

## 4. Layer-major prefill (`--lm-prefill`)

Acts on prompt batches of at least `--lm-prefill-min` tokens. Works with and without
`--hybrid-moe`.

| Flag | Default | Effect |
|---|---|---|
| `--lm-prefill` | off | Turn the feature on |
| `--lm-prefill-min N` | `1024` | Smallest prompt batch that takes the pass |
| `--lm-prefill-ubatch N` | `2048` | Tokens per chunk of the pass |
| `--lm-prefill-segment N` | `16384` | Tokens per activation-slab segment. Must be a multiple of the chunk. A longer batch repeats the layer sweep per segment. G42 uses `32768` |
| `--lm-prefill-slots N` | `2` | Layer slots in the VRAM window. With the second GPU, `3` makes the token-split pass of a deep follow-up (98-102k tokens of context) 6-8% shorter in prompt time (the arithmetic is unchanged) for 500 MiB more on GPU 1 and a deeper shrink of the expert cache during the pass; a request that also generates 128 tokens is only 2.7-4.3% shorter, so use it for time to first token (plan H123). `4` makes those follow-ups 20-23% shorter, but it makes the memory guard decline the large batches of a cold prompt deeper than ~80k tokens (they take the ordinary path: the cold 98k prompt took 288 s instead of 132 s) and every small interleaved pass 4-13% slower with 3 slots (the pairs of layers per GPU map badly onto three slots; plan H125), so it suits only a workload of deep follow-ups without deep cold prompts and without many small turns. Two lets the next bank copy while the current layer computes; beyond about 200k tokens of prompt use `1` (H61 / H63: the pass asks for 432 MiB less, so the memory guard declines 4 batches instead of 14 at 250k tokens, 158.2 against 128.1 tok/s, +23.5% in an A-B-B-A). Hybrid decode on one 24 GB card with `-fitt 16000` (flint, 2026-11-03, one session per arm): `3` declined the long passes at depth and their batches ran the ordinary path (turn of 17,990 tokens: 24.4 s); `2` ran every pass (9.4 s). Use `2`. |
| `--lm-prefill-batch N` | `16384` | Logical batch when `-b` is not given. DeepSeek V4.1 with `-np 1`, no `-b`, this flag left at its default and no `--lm-prefill-canonical` takes `min(-c, 131072)` instead (one sweep of the expert banks per prompt up to that length; `LLAMA_LM_V41_BATCH=0` keeps 16384; plan 12.32) |
| `--lm-prefill-bf16` | off | Activations in bf16, half the slab. Not validated against f32 for the MoE model; for the dense Qwen3.8 see the KL study in `docs/plans/dense-qwen38-iq3-residency.md`. Do not use for claims elsewhere |
| `--lm-prefill-attn-int8` | off | The pass's flash attention computes Q.K^T with int8 dot products against the q8_0 K cache (head size 256, a GPU without fast FP16, such as Pascal). About 1.7x faster attention, 22% of an 18k-token pass of the dense Qwen3.8-27B. An APPROXIMATION (Q quantised to int8 per 32 values, as the decode kernel does). Use with the f32 slab (without `--lm-prefill-bf16`): the pair failed the continuation rule on 1 of 8 prompts. Same as `LLAMA_FATTN_TILE_Q8QK=1` |
| `--fattn-head-tile` | off | With a QUANTIZED K/V cache the CUDA TILE / MMA flash attention (every prefill batch, the pass included) reads K and V as f16, so every context with a flash-attention node reserves and fills an f16 copy of the layer's whole K and V: 4 KiB per context token for the dense Qwen3.8-27B (~1 GiB at 262,144 tokens; the MTP draft context has its own). This flag converts ONE KV head at a time (runs the kernel once per KV head on strided views), so the scratch is 1/n_head_kv of that (4x smaller dense, 2x the MoE). Same arithmetic per head; not applied with ALiBi, sinks, an f16/f16 cache, or the VEC decode kernel (which reads the quantized cache directly and never had the scratch). Measured at `-c 128000`, q4_0/q4_0 target and draft cache: compute buffers 768.77 -> 396.77 MiB (target) and 705.28 -> 333.28 MiB (each draft context), idle VRAM 7,480 -> 6,736 MiB; `test-backend-ops -o FLASH_ATTN_EXT` 711/711 with and without it; KL against the f16 cache inside the noise of the untiled kernel (below). Not tested: the TILE kernel (Pascal), several sequences per batch, speed. Same as `LLAMA_FATTN_HEAD_TILE=1`. See `docs/plans/dense-decode-ring-windows.md` G-TILE |
| `--lm-prefill-ckpt-chunk N` | `0` | The last `N + 4` tokens go in a separate chunk, so a checkpoint exists `N + 4` tokens before the end. `0` uses the stock rule (`4 + ubatch`). A chunk of 24 runs on the CPU in about 0.3 s. A chunk of 512 copies every bank, about 1.3 s (about 2.3 s on a GTX 1070 at PCIe Gen3 x8: 24 gave +29% / +7.8% / +3% prefill at 4k / 16k / 32k tokens, LINUX-PASCAL.md section 3.7). The cost is a shallower rollback |
| `--lm-prefill-canonical` | off | A cache hit equals a fresh run bit for bit. Checkpoints only at multiples of `--lm-prefill-ubatch`. A continuation resumes from the newest checkpoint before the common prefix. Costs up to one chunk more prefill per follow-up. Needs `-b` to be a multiple of the chunk size and context checkpoints enabled |
| `--lm-prefill-fuse` | off | With `-np 1`: the rest of a prompt goes in one batch instead of being cut at checkpoints. Checkpoints are still stored. Saves the second and third bank streams, about 1.3 s each. With MTP (`--spec-mtp-defer`), the second-GPU prefill and the tier, A-B-B-A: the cold prompt time of 2,048 tokens is 20.0% shorter, of 3,000 tokens 27.5% (full stack: prefill x1.30 / x1.49), draft acceptance and decode unchanged. Time to the first token (n_predict 1) falls by the same amount (700 tokens -54%, 2,048 -42%, 8,000 -26%, 16,000 -13%). `--lm-prefill-prearm always` on top removes a further 0.12-0.14 s per request when the server is idle for a second or more before it (2,048-token TTFT -5.2%, text identical); the cache switches of H104 add nothing here (-3% of the whole request). With the second-GPU prefill a fused pass of under 2,816 tokens is interleaved over the two GPUs (`LLAMA_LM_ILV_SNAP_MAX`; 800 tokens x0.62, 2,048 x0.77, 2,800 x0.97 of the one-GPU fused time) and one from 3,584 tokens is split by token position (5,000 tokens -20%, 8,000 -38%, 16,384 -41% of the one-GPU fused time), the checkpoints byte-identical in both: a cold 2,048-token prompt takes 2.7 s instead of 4.4 s, 8,000 tokens 5.3 s instead of 6.7 s, 16,384 tokens 11.0 s instead of 12.4 s (full stack prefill x1.68 / x1.33 / x1.15 at 2k / 8k / 16k). The last 4 tokens of the prompt then run in the pass instead of on the hybrid-cache path, so the first tokens' text can differ from the default flow (equal to the default flow run with `--lm-prefill-min 4`, bit for bit) |
| `--lm-prefill-fuse-min N` | `700`; `180` with `--lm-prefill-peer-gpu` | Fewest prompt tokens left after a cache hit that `--lm-prefill-fuse` sends whole. With the second GPU a fused pass is interleaved from 128 tokens (`LLAMA_LM_ILV_MIN`); fused against the cut flow, prompt time: 180 tokens -7.5%, 200 -11%, 250 -13%, 300 -10%, 400 -19%, 600 -45%; below 180 it is unchanged, so the cut flow stays |
| `--lm-prefill-fuse-one-cut` | off | With `--lm-prefill-fuse`: keep only the context checkpoint 4 tokens before the end of a prompt, not the one 4 + ubatch tokens before it. One cut fewer inside the pass: the cold time to the first token is 0.14 s (2,048 tokens, 5.2%) to 0.21 s (8,000 tokens, 4.2%) shorter. The price: a follow-up that differs from the previous prompt within its last ~516 tokens re-processes the whole prompt (3,000 tokens: 3.44 s instead of 2.43 s); append-only follow-ups are unaffected |
| `--lm-prefill-fuse-max N` | none | Most prompt tokens left that `--lm-prefill-fuse` sends whole; a longer rest is cut at the checkpoints as without the flag. With the second-GPU prefill the fused pass is split over both GPUs (or interleaved below 2,816 tokens), and was faster than the cut flow at every size measured up to 16,384 tokens |
| `--lm-prefill-prearm MODE` | `always` with `--hybrid-moe` and `-np 1`, else `off` | With `-np 1`, prepare the next pass while the slots are idle. `off`, `always`, or `auto` (when at least 3 of the last 4 requests used the pass). An unused preparation costs a cache regrow of about 0.4 s. Flint (sliding-window cache): the default is `always` since 2026-11-03 (at `-fitt 8192`: prompt time -3%, wall -2.8%, one session). Do not combine it with `--hybrid-moe-prefill-free-all` |

### 4.1 Dense models (Qwen3.5 / Qwen3.8, no routed experts)

The pass also takes the dense architecture. A streamed package is the WHOLE decoder layer, so
the placement is by layer: a layer is entirely on the device (no slot, no copy) or entirely
in host memory (copied once per pass into a slot). The KV cache and the recurrent state of every
layer stay on the device. The server refuses loudly when that does not hold. See
[LINUX-PASCAL.md](LINUX-PASCAL.md) section 7 and `docs/plans/dense-qwen38-iq3-residency.md`.

| Flag | Default | Effect |
|---|---|---|
| `--lm-prefill-host-layers SPEC` | off | The layers whose weights stay in host memory (page-locked once). `SPEC` is a count `N` (the first `N` layers) or layers and ranges such as `0-30,34`. Sets `-ngl` to all layers unless given and turns the fit step off. Works without `--lm-prefill` too (the ordinary path then computes or offloads them) |
| `--lm-decode-stream SPEC` | off | Layers (a subset of the host layers, given as layers and ranges) that a DECODE step computes on the device from a ring of VRAM slots, which a copy stream refills while the CPU computes the other host layers. Their number must be a multiple of `--lm-decode-slots`. `tools/dense_plan.py` proposes a plan for the card. Spread the layers evenly over the host layers (bunched layers cannot hide their copies); 4 to 8 is the useful range on the 24 GiB Windows laptop (`docs/plans/dense-decode-ring-windows.md`). `dynamic` or `dynamic:P` lets the statistics of the previous decode steps choose the ring layers (any host layer can be one), instead of a fixed spread: the copy time of a layer (percentile P, default 95, measured by the copy worker), the CPU time between two ring layers and the GPU time of a ring layer (CUDA timing events) tell how many CPU layers the copy of the next ring layer must hide behind. The plan changes only between decode steps, with hysteresis; a changed plan rebuilds the decode graph once. Needs `--lm-prefill-host-layers` or `--lm-resident-layers`. Tuning by environment: `LLAMA_DS_MARGIN` (0.25), `LLAMA_DS_OVERHEAD_MS` (2), `LLAMA_DS_WINDOW_TOKENS` (16), `LLAMA_DS_REPLAN` (2). `lookahead:L` / `spaced:L` pick the ring layers by formula from `--lm-prefill-host-layers` (the first slots' worth of host layers, then after L CPU-computed host layers the next ring layer; `spaced` counts from the previous ring layer, `lookahead` from each ring layer that ends). Measured on that laptop: `spaced:5` / `spaced:6` (6 ring layers of 32) match the best spread plan (+7..11%), `spaced:3` is flat, `spaced:2` and `lookahead:2/3` lose 29..45% |
| `--lm-resident-layers N` | off | Dense models: how many decoder layers stay in VRAM. They are spread evenly over the model and end-aligned (layer ((i+1)*n_layer)/N - 1: 8 of 64 = 7,15,23,...,63; 2 of 64 = 31,63; 16 of 64 = the attention layers), so the last layer, which feeds the output head, is always one of them; all the others are host layers, as if `--lm-prefill-host-layers` listed them (an explicit `--lm-prefill-host-layers` wins). The layer count is read from the GGUF header (block_count minus the NextN layers). KV cache and recurrent state of every layer stay on the device. Unless `--lm-decode-stream` is given, it also starts the dynamic decode ring over the host layers (`--lm-decode-stream off` keeps them all on the CPU) |
| `--lm-evict-layers N` | `--lm-resident-layers - 2` | With `--lm-resident-layers`: N of the resident layers (spread evenly over them, never the last layer) are loaded in HOST memory and get a VRAM slot of their own for decode steps: they are computed on the device like resident layers. The layer-major pass (`--lm-prefill`) frees those slots, which gives it the room it needs on a full card, and streams the layers from host memory like any host layer; the first decode step fills the slots again (~40 ms per layer). Costs N x 345 MiB of RAM. Not set: defaults to `--lm-resident-layers - 2`, so two resident layers stay in VRAM permanently (the last layer is never evicted). Set N lower (for example from the pass's refusal message, `... MiB of device memory are free, the pass needs ... MiB`) to keep more resident layers on the device: each evictable layer adds ~345 MiB. Measured on the 24 GiB laptop: 24 resident + 5 evictable, MTP + `--spec-mtp-defer`: 974 tok/s prefill against ~370 on the ordinary path |
| `--lm-decode-slots N` | `2` | Slots of that ring. More than two did not help in any measurement |
| env `LLAMA_DS_PIECE_KIB` / `LLAMA_DS_WINDOW` / `LLAMA_DS_POLL_US` | `1024` / `2` / `20` on Windows, `0` (one piece) elsewhere | Ring copy in pieces of that size with at most WINDOW in flight, issued by a worker thread: on Windows an unpaced layer copy blocks the CPU->GPU activation hops of the CPU layers for its whole duration (22 ms) and made the ring slower than no ring. `LLAMA_DS_PIECE_KIB=0` = old behaviour. `LLAMA_DS_FLUSH=0` turns off the submit flush after each queued copy; `LLAMA_DS_NOCOPY=1` never fills the slots (timing only, wrong output). `LLAMA_DS_HOP_KERNEL` (default on with the ring, `0` off) and `LLAMA_CUDA_HOP_KERNEL=1` (any run): small CPU->GPU buffer copies as a kernel on pinned memory instead of a copy-engine copy |

The ring and the prefill pass share the VRAM in time: the ring frees its slots while a pass runs
and takes them back (reloading its first layers, about 50 ms) when the pass ends.

### 4.2 Flint (sliding-window MoE with attention sinks)

`flint-UD-Q5_K_XL.gguf` (49 layers, 35 sliding-window layers with a 513-token window, 14 full-attention layers, 256 experts, 2 dense leading layers) runs with `--lm-prefill` and with `--hybrid-moe`. Evidence and limits: `docs/plans/flint-support-plan.md` section 11. Server only: the layer-streaming runner reports flint as off.

Requirements of the pass, each refused by name at start-up when it does not hold: the K and V caches have the same type; flash attention is on; the window cache (`n_swa + -ub` cells) holds `n_swa + --lm-prefill-ubatch` (so `-ub` >= the pass chunk); every MoE layer has its experts wholly on the device or wholly on the host (`--cpu-moe`, or `-ngl 99 -fit off -ncmoe N`; the stock fit may split a layer, which the pass refuses). `--lm-prefill-fuse`, `-prearm`, `-canonical` and `-peer-gpu` are refused for a sliding-window model.

Crowded recipe (peak 6,649 MiB, inside the 7,376 MiB keep-free ceiling; 3.67k tok/s at 8.6k tokens, 3.49k at 50.7k; add `--lm-prefill-slots 3` for 3.71k / 3.48k at a 7,213 MiB peak (this crowded recipe has no `--hybrid-moe`; with `--hybrid-moe -fitt 16000` use 2, see the row above); `--lm-prefill-ckpt-chunk 1` measured best, 24 gives 3.43k at 8.6k):

```
set LLAMA_KV_LAZY=1
set LLAMA_KV_LAZY_ONDEMAND=1
llama-server -m flint-UD-Q5_K_XL.gguf -c 262144 -ctk q8_0 -ctv q8_0 -fa on -np 1 -ngl 99 --cpu-moe -ub 2048 -b 65536 --lm-prefill --lm-prefill-ckpt-chunk 1
```

Hybrid decode, with the pass for the prefill (50.7k tokens: prefill about 3.3k tok/s, decode about 60 tok/s, peak 7.3 GB poller): add `--hybrid-moe -fitt 16000 --lm-prefill-ubatch 2048 --hybrid-moe-prefill-ubatch 0` and drop `--cpu-moe`.

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_KV_LAZY` + `LLAMA_KV_LAZY_ONDEMAND` | off | Commit the KV cache's VRAM on demand. Needed for the crowded peak (9,671 MiB without it). Set BOTH: `LLAMA_KV_LAZY` alone crashes the server (`illegal memory access`) |
| `LLAMA_LM_COPY_PIECE_MIB` / `LLAMA_LM_COPY_WINDOW` | `8` / `2` for flint, `0` (off) for Qwen | Bank copies in pieces with at most WINDOW in flight, so the small input copy of a layer is not queued behind a whole bank. `0` turns it off |
| `LLAMA_LM_PERSIST_INPUTS` | `1` | The per-chunk inputs of the pass live in one buffer filled once per chunk (bit-identical outputs). `0` restores the per-piece uploads |
| `LLAMA_FATTN_HEAD_TILE` | off | Head-tiled flash-attention scratch; tiles attention sinks since the flint work. Not in the recipes above |
| `LLAMA_MOE_HYBRID_ROUTE_CHECK` | off | Debug: the hybrid hook also builds the stock router on the same input and the debug callback logs `ROUTE_CHECK il=N ids=EQ/NE` and `w=EQ/NE` per layer and decode step. Slow (the callback copies tensors to the host) |
| `LLAMA_DEBUG_LAYER_HASH` | off | Debug: FNV hash of every layer's output, for `tools/flint-layerhash.py` |

### 4.3 Vision projector on demand (`--mmproj-on-demand`)

Experimental, server only, default off. Plan and evidence: `docs/plans/vision-on-demand-plan.md`, `docs/plans/vision-on-demand-results.md`.

| Flag | Default | Effect |
|---|---|---|
| `--mmproj-on-demand` | off | The vision projector (`--mmproj`) lives parked in page-locked host memory (about 0.84 GiB) and is on the GPU only while the images of a request are encoded. Between requests it holds no device memory, and with `--hybrid-moe` it does not raise the keep-free margin (a resident projector adds its estimate to the margin and never releases it; measured on the 24 GiB RTX 5090 Laptop with `-fitt 16000 --hybrid-moe-prefill-free-all`: the cache sizes to 38 slots instead of 54 and every layer-major pass is refused, 464 against 1,641 tok/s on a 5.7k-token text prompt). An image request pays one window: room is made (the expert cache shrinks, as for a pass), the projector is unparked (about 80 ms), every image the prompt cache does not hold is encoded, the embeddings stay on the host, the projector is parked and the room handed back. Needs `--mmproj` on the GPU; refused with `--no-mmproj-offload` / `-mmdev none` and for projectors with audio. Works with or without `--hybrid-moe` |
| `--mmproj-wait-timeout SECONDS` | `0` | With `--mmproj-on-demand`: how long an image request waits for device memory for the projector before it fails with HTTP 500. `0` = no limit; a warning is logged every ~10 s while it waits and `/health` keeps answering. In the server nothing competes for the memory (one compute at a time), so a wait means another process holds the GPU |

Environment variables (diagnostics and fault injection, not for normal use): `LLAMA_VOD_LOG=1` prints timing lines for the projector (init, encode, the ordinary-path decode of an image chunk); `LLAMA_VOD_FAIL_ROOM=N` makes the first N room attempts of the encode window report "no room"; `LLAMA_VOD_FAIL_ENCODE=1` makes the next window fail (that request gets HTTP 500, the projector is parked again); `LLAMA_MTMD_PARK_KEEP_BACKEND=1` keeps the projector's CUDA backend instance when it is parked (it holds 106 to 128 MiB, so this defeats the purpose).

Image batches and the layer-major pass (`--lm-prefill` together with `--mmproj-on-demand`, VOD-4): the rows of an image chunk, and a text batch behind an image, are prefilled by the pass when the batch holds at least `--lm-prefill-min` rows (1,024 by default; an image of 1,024 or 2,025 rows qualifies, the 529-row image of a 724-pixel screenshot does not). WITHOUT `--mmproj-on-demand` the pass declines image batches exactly as before this work (the server hands the library `mm_batches = 0`, decision DL-20): with a resident projector the encode window has not shrunk the expert cache, and for a 1,000-2,000 row batch the pass's own shrink and regrow cost more than they save (measured 3-6% lower PP on the image steps before the gate). With `--lm-prefill-fuse` as well, the text of a prompt up to its next image is one fused pass with the context checkpoints taken inside it (VOD-5, evidence: results file, section VOD-5); a resident-projector server keeps the old rule that any image in the prompt turns the fused flow off. Every image of a request that follows the first, and the text behind an image, is taken as well (`LLAMA_LM_LOG=1` prints `lm-prefill: pass N: ... tokens at position P`; a batch that is not taken says why). The pass cuts an image batch into chunks of `--lm-prefill-ubatch` rows from the start of the batch, as the ordinary path does. Measured rate: about 700 tok/s for 1,024 rows (one bank stream dominates), about 1,290 tok/s for 2,025 rows, about 2,500 tok/s for 5,000 rows; the ordinary path does 370-430 tok/s. With the hybrid expert cache the first-token distribution of an uncertain prompt can differ from the ordinary path's by 0.2-0.6 nats whatever the arithmetic change (the same size as the ordinary path's own change of chunk shape); on the stock placement the pass at an equal chunk shape is bit-identical. Evidence: `docs/plans/vision-on-demand-results.md`, section VOD-4.

## 5. Environment variables for the engine

These are read by the engine. `--hybrid-moe` sets the ones it needs. Set them by
hand only when a plan or a run note asks for it. The names below come from a grep of
the fork sources. The groups follow the name prefixes only. Read the line where a
variable is used before relying on what it does.

Names starting with `LLAMA_LM_`, `LLAMA_TRACE`, `LLAMA_DECODE_PROFILE`,
`LLAMA_SRV_`, `LLAMA_SERVER_`, `LLAMA_HYBRID_`, `LLAMA_LS_`: `LLAMA_LM_LOG`,
`LLAMA_LM_HASH`, `LLAMA_LM_FA_EXACT`, `LLAMA_LM_FAIL_AT`, `LLAMA_LM_FAIL_RUN`,
`LLAMA_TRACE`, `LLAMA_DECODE_PROFILE`, `LLAMA_SRV_PHASE_LOG`,
`LLAMA_SERVER_SLOTS_DEBUG`, `LLAMA_HYBRID_FREE_WATCH_MS`, `LLAMA_LS_HOST_SHADOW`,
`LLAMA_LS_TEST_NO_ALLOC_RESET`. The `FAIL` names look like fault-injection switches
for tests. Do not set them outside tests.

Names starting with `LLAMA_MOE_HYBRID_`: `LLAMA_MOE_HYBRID_LOG`,
`LLAMA_MOE_HYBRID_FREQ`, `LLAMA_MOE_HYBRID_TRACE`, `LLAMA_MOE_HYBRID_SPLIT`,
`LLAMA_MOE_HYBRID_XDUMP`, `LLAMA_MOE_HYBRID_LEAN_CPUS`,
`LLAMA_MOE_HYBRID_DEBUG_STALL`, `LLAMA_MOE_HYBRID_COPY_MODE`. `LLAMA_CUDA_INPUT_BATCH`
is listed here for the same reason.

CUDA backend, names starting with `GGML_CUDA_`: `GGML_CUDA_DISABLE_FUSION`,
`GGML_CUDA_NO_PINNED`, `GGML_CUDA_REGISTER_HOST`, `GGML_CUDA_ENABLE_UNIFIED_MEMORY`.

Linux and Pascal (see [LINUX-PASCAL.md](LINUX-PASCAL.md)): `LLAMA_FATTN_TILE_Q8QK=1`
turns on int8 QK attention (a q8_0 K cache, head size 256, a GPU without fast FP16;
off by default). `LLAMA_FATTN_TILE_Q8CFG` picks the block configuration of that
kernel, 0 to 6, default 0. `LLAMA_MOE_HYBRID_LEAN_CPUS` lists the logical CPUs of
the expert team, the last one for the engine thread. The CPUs are pinned on Windows only; on
Linux only the number of entries counts, as the team size. The team defaults to the physical
cores the process may use minus one (at least 1; 3 when the topology cannot be read), on Windows
and Linux (set 2026-11-09; was 1 / 2 / 3 by core count, before that min(8, cores)); `LLAMA_MOE_HYBRID_THREADS`
overrides it. A team larger than the physical cores made decode 4 to 5 times slower on an
i7-4770K (LINUX-PASCAL.md section 3.2). `LLAMA_MOE_HYBRID_LEAN_BATCH` (default 1) serves the
requests that the rows of an MTP verify step post for one layer as one job of the team, so each
missed expert is read once; the results are bit-identical, `0` serves every request on its own
(LINUX-PASCAL.md section 3.7). `GGML_CUDA_MMQ_REMAINDER` computes the leftover
columns of each expert in a narrower matmul tile (1; 2 or 3: other width sets; `0` off). It is on by
default for NVIDIA GPUs older than Volta and off elsewhere; bit-identical, prefill +3.6 to +4.3% on the GTX 1070 (section 3.7).
`LLAMA_FATTN_GQA8_MAXROWS` (default 2 again since H58, `4` is the opt-in that gives the decode gains of H44 / H45 / H53 / H54 and is no further from the exact kernel than the tile route on eight texts of 2,048 tokens, H58 / H59, and its greedy continuations meet the DQ-2 rule as often as the noise floor does on 32 prompts (22 of 32 each), H62 / H62b; it stays opt-in by decision D37; needs `LLAMA_FATTN_GQA8=1`, which `--hybrid-moe` sets by default) sends the 3-4 row verify batches of the MTP draft to the packed GQA attention kernel instead
of the tile kernel with its f16 conversion of K and V: decode +6 to +11% at 8k to 64k tokens of context on the GTX 1070, within the noise floor of the KL test of the tile route (H47 / H48), perplexity unchanged, q8_0 K and V only (section 3.8).
`LLAMA_FATTN_GQA8_EXACT_ROWS=N` (default 99, never) runs batches of N or more rows with an f32 Q.K variant of that kernel; `LLAMA_FATTN_GQA8_EPS=e` (default 0) scales the softmax scale by 1+e and is a measurement knob for the KL noise floor.
`LLAMA_FATTN_DECODE_SPARSE` (default 1 since 2026-12-14 by owner decision, `0` restores the dense scan; NVIDIA GPUs from Volta on, needs `LLAMA_FATTN_GQA8=1`, which `--hybrid-moe` sets) makes a one-token decode in that packed kernel read only the keys a sparse-attention selection keeps (Qwen4's QSA: ~2,051 of the cache) instead of scanning the whole q8_0 cache with the selection as a mask. Qwen4-35B-A3B UD-Q4_K_XL on the RTX 5090 Laptop: decode +14% at 100k and +26% at 200k tokens of context, nothing below ~8.2k (the cache must be at least 4x the selection), prefill unchanged, needle answers unchanged; a teacher-forced comparison against the dense scan agreed on 33 of 33 top tokens at 100k and 31 of 33 at 200k (median |d logprob| 0.002-0.005 nats; a 1e-4 perturbation of the softmax scale alone gives 32 of 33), one under the bar set before the run; it is the default by the owner's decision (`docs/plans/perf-ideas/qwen4-5090-prefill-decode-brief.md`, finalist 1). Pascal keeps `LLAMA_FATTN_PASCAL_SPARSE`.
q5 K/V cache (`-ctk q5_0 -ctv q5_0`, also `q5_1`; since 2026-12-14): the CUDA build compiles the q5_0-q5_0 and q5_1-q5_1 flash-attention kernels by default (`GGML_CUDA_FA_QUANTS`; a build folder whose cache still holds the old default list is upgraded at its next configure, a list set by hand is kept). Before, a q5 cache had no CUDA flash attention and ran attention on the CPU. With `LLAMA_FATTN_GQA8=1` (`--hybrid-moe` sets it) a q5_0 cache also takes the packed decode kernel above, sparse read included; q5_1 takes the stock vector kernel (it scans the whole cache once per query head: 1.6 ms per layer at 204,800 keys for q5_0 on that kernel, against 76 us on the packed one). Qwen4-35B-A3B UD-Q4_K_XL, RTX 5090 Laptop, q5_0 against q8_0 (two servers each, alternating): decode and prefill the same (10.0 ms/token at 200k, 3,590-3,620 t/s), needle answered at 100k and 200k, the expert cache 13 slots per layer larger at 200k (213 against 200, about 1.06 GB); Quality (2026-12-14, against f16 K/V): next-token KL mean 0.0142 nats for q5_0, 0.0109 q8_0, 0.0138 q5_1, 0.0190 q4_0 (llama-perplexity, ~16k predicted tokens of code and prose; top-1 agreement with f16 95.2 / 95.8 / 95.4 / 94.5%; perplexity equal within noise); teacher-forced decode at 100k / 200k: q5_0 top-1 with f16 65/65 and 64/65 (q8_0 65/65 both), median |d logprob| 0.004-0.010 nats. q8_0 is the more accurate choice; the setup wizard's Qwen4 large-card recipe (R11) uses q5_0 by the owner's decision (SDD D42). Note: the KL values here include the model's batch-shape floor (~0.013 nats for the ordinary path against itself at another `-ub`, 2026-12-14), so q8_0 and q5_0 are close to it, q5_0 slightly above. Mixed K/V types (for example `-ctk q8_0 -ctv q5_0`) are still not compiled and run attention on the CPU.
`GGML_CUDA_MMQ_ID_FLAT` (default 1 for NVIDIA GPUs older than Volta, 0 elsewhere; `0` off) lists only the matmul tiles that hold columns in the grid of the MoE expert matmuls
(instead of a slot for every token tile of every expert): bit-identical, Q5_K down matmul -30% and Q4_K gate / up -4.6% at 2,048 tokens, prefill +3.6% (4k) and +4.1% (16k) on the GTX 1070 (section 3.7).
`LLAMA_MOE_HYBRID_RESIZE_KEEP` (default 1) keeps the surviving expert-cache slots on the device when the cache is
shrunk for a layer-major pass and regrown after it (device-to-device copies; only the slots that must leave the card are
uploaded again), `0` re-uploads the whole cache as before; the contents are identical, prefill +3.9 to +6.8% at 16k / 4k
tokens (section 3.10). `LLAMA_MOE_HYBRID_RESIZE_VERIFY=1` reads every slot back after a resize and compares it with the
host bank (a test; it adds about 1.2 s per resize). `GGML_CUDA_MMVQ_MOE_ROWS` (1, 2 or 4; default 2) is the rows per block of the
cached-expert matvec (a test knob: 4 is 0.7% faster on the 4-row verify and not worth a default). `GGML_CUDA_GDN_QUAD`
(default 1 under `--hybrid-moe` since H51, 0 elsewhere; `=0` turns it off) selects the gated-delta-net prefill kernel with 4 lanes per state column for batches of 16 tokens or more (section 3.10). `GGML_CUDA_GDN_EPS=e` (measurement only, default 0) scales the output of every gated delta net layer by 1+e; it exists to measure the noise floor of the first-token KL.
`LLAMA_FATTN_TILE_Q8PV` (default 1 inside the tile kernel since H52, for every model that reaches it; on the dense Qwen3.8-27B the continuation rule holds on 8 of 8 prompts with it, H57; `=0` turns it off; it acts only with `--lm-prefill-attn-int8`, a q8_0 K and V cache and head size 256) runs the softmax-weights-times-V product of the layer-major
attention with `dp4a` on int8 operands (dithered rounding of the weights): attention -25%, prefill +4% at 16k, +9% at 32k, +13% at 49k, +20% at 98k, +22% at 131k, +23% at 150k and +19% at 250k with one layer slot (q8_0 cache; with a q4_0 cache +3% at 16k, +8% at 49k, +12% at 131k; it uses a 64-key tile for q8_0; `LLAMA_FATTN_TILE_Q8CFG=0` selects the 32-key tile), not exact (section 3.10).

`LLAMA_MOE_HYBRID_SHRINK_KEEP_ONLY=1` and `LLAMA_MOE_HYBRID_REGROW_ASYNC=1` (both default 0, opt-in; plan H104, D74) change the same shrink and regrow: a shrink keeps only experts that are on the device and uploads nothing, and the regrow after a pass hands its uploads to the copy thread and returns, the new slots being published when their copy has completed (until then those experts are computed on the host). Measured (A-B-B-A, second-GPU prefill on): the prompt time of a cold 2,048-token request is 6.0% shorter (4.38 -> 4.12 s) and of a 3,000-token request 5.4%, the decode of eight chats -0.8% (inside the noise), the slots are exact when published (0 differ in about 96,000 read back, also under stress). They stay opt-in because the first tokens after a pass can differ in text (the experts of the refill window are host misses). `GGML_OP_OFFLOAD_MIN_BATCH` (default 32) is the batch size from which the CUDA backend copies the experts of a prompt batch to the GPU; below it they are computed on the CPU. With the hybrid cache the CPU path is faster up to ~150 tokens (time to the first token, default / 150: 40 tokens 1.43 / 1.19 s, 64 tokens 1.65 / 1.18, 96 tokens 1.88 / 1.56, 128 tokens 2.04 / 1.90; unchanged from 200 tokens); `GGML_OP_OFFLOAD_MIN_BATCH=150` is the recommendation for agent loops with short tool results. The text of those prompts differs from the GPU path (CPU numerics), so it is opt-in. `--no-op-offload` is wrong above ~150 tokens (1.30x slower at 250). `LLAMA_MOE_HYBRID_CLEAR_ALL=1` clears a whole new cache layer instead of its zero slot (the old behaviour; the zero-slot clear saves ~14 ms per resize), `LLAMA_LM_SNAP_COPY=1` copies each checkpoint snapshot out of the fused pass instead of moving it (the old behaviour; the move saves ~60 ms per request), `LLAMA_MOE_HYBRID_RESIZE_VERIFY=1` / `LLAMA_MOE_HYBRID_PUBLISH_VERIFY=1` read the slots back (tests), `LLAMA_HYBRID_REGROW_STRESS=n` repeats shrink and regrow n times after each pass (test), `LLAMA_LM_LOG=1` prints the phase times of every resize.

Expert pool and resident reuse (all default off): `LLAMA_LM_REUSE_RESIDENT=1` makes a layer-major pass
copy the experts that the hybrid expert cache already holds card to card instead of over PCIe (implied by
`--hybrid-moe-pool`); the expert cache is held (no resize) until the pass is done. Passes that read their
banks from the model files (DeepSeek V4.1, Laguna) get no card copies.
`LLAMA_LM_POOL_INPLACE=1` (pool window only, quantized banks) skips even that copy for every bank staged
inside a decode: the quantized MUL_MAT_ID kernels read each expert from where it is. Banks that the
idle-time preparation stages in advance (`--lm-prefill-prearm`) are copied as without the knob. `LLAMA_LM_REUSE_CORRUPT=1`
is a test knob that gives one resident expert per bank another expert's slice; never set it otherwise.
`LLAMA_MOE_HYBRID_UPOOL_HANDLE_MIB` (default 16) is the pool's mapping step.

Build and tests: `Q38LS_MODEL_PATH` is read by the CTest entries. The model-backed
tests fail without it, and the CMake cache keeps the value from configure time.

## 6. Profiles

| Profile | Flags | Use for | Trade-off |
|---|---|---|---|
| Canonical (G42) | the command in [USAGE.md](USAGE.md#4-run-the-best-configuration) | Interactive and agent work on one slot | Small turns see nothing. Follow-ups prefill up to one chunk more |
| Deterministic | canonical plus `--hybrid-moe-frozen` | Reproducible answers; hit-versus-fresh checks | Decode is slower |
| Stock baseline | unmodified llama-server with `-c`, `-ctk`, `-ctv`, `-fa`, `-np`, `-fitt 16000` | Comparison numbers | Slower; no expert offload |
| Two slots | `-np 2` with the layer-major prefill | Concurrent clients | Big batches decline under concurrency; needs the unified KV cache |

### 6.1 Tuned start commands for MoE models (by VRAM tier)

Shared environment for every MoE profile below (set before starting the server):

```bash
export LLAMA_FATTN_GQA8_MAXROWS=4
```

`LLAMA_FATTN_GQA8_MAXROWS=4` is the opt-in row count of section 5; the 8 GB profile sets it inline as well.

Every MoE profile also passes `--hybrid-moe-slow-ms 10000` and `--hybrid-moe-lean-stall-ms 10000` (log lines only; SDD D34 and D35) and
`--hybrid-moe-pool` (SDD D39; delete it from the generated command to go back to expert copies per pass).

**8 GB VRAM profile, all experts (GTX 1070)**

Measured: pp 590 tok/s, tg 33 tok/s, context 20k.

```bash
LLAMA_FATTN_GQA8_MAXROWS=4 ./build/llama-cuda/bin/llama-server \
  -m /home/gzhel/models/qwen-3.6/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  --host 0.0.0.0 --port 8033 -c 262144 -ctk q8_0 -ctv q8_0 -fa on -np 1 \
  --hybrid-moe -fitt 16 \
  --lm-prefill --lm-prefill-ckpt-chunk 24 -b 32768 -ub 512 \
  --lm-prefill-ubatch 2048 --hybrid-moe-prefill-ubatch 0 \
  --lm-prefill-slots 2 -lv 4 --device CUDA0 \
  --hybrid-moe-prefill-free-all --lm-prefill-segment 16384
```

**Larger than 16 GB, all-MoE models (Qwen3.6-35B-A3B MTP Q8_K_XL, with MTP draft)**

Measured on a GTX 5090 (mobile), which the owner reports performs the same as a GTX 3090 for this profile:

| Context | pp (tok/s) | tg (tok/s) |
|---|---|---|
| 50k | 3600 | 77 |
| 200k | 2350 | 66 |

```bash
C:\Development\AI\poormansllama\build\llama-cuda\bin\Release\llama-server.exe \
  -m C:\Models\ALL\other\qwen-3.6\Qwen3.6-35B-A3B-MTP-UD-Q8_K_XL.gguf \
  --host 0.0.0.0 --port 8033 -c 262144 -ctk q8_0 -ctv q8_0 -fa on -np 1 \
  --hybrid-moe -fitt 16 \
  --lm-prefill --lm-prefill-ckpt-chunk 24 -b 65536 \
  --lm-prefill-ubatch 2048 --lm-prefill-segment 65536 --hybrid-moe-prefill-ubatch 0 \
  --lm-prefill-slots 3 -lv 4 --device CUDA0 --hybrid-moe-prefill-free-all \
  --spec-type draft-mtp --spec-draft-p-min 0.1 --spec-draft-n-min 0 --spec-draft-n-max 3 \
  --spec-mtp-defer -ctkd q8_0 -ctvd q8_0 --mtp-draft-vocab 32768 \
  --lm-prefill-fuse --no-warmup
```

**16 GB all-MoE models (same MTP model)**

Measured on the same GTX 5090 (mobile) / GTX 3090 equivalence: pp 2000 tok/s, tg 51 tok/s, context 200k.

```bash
C:\Development\AI\poormansllama\build\llama-cuda\bin\Release\llama-server.exe \
  -m C:\Models\ALL\other\qwen-3.6\Qwen3.6-35B-A3B-MTP-UD-Q8_K_XL.gguf \
  --host 0.0.0.0 --port 8033 -c 262144 -ctk q8_0 -ctv q8_0 -fa on -np 1 \
  --hybrid-moe -fitt 8 \
  --lm-prefill --lm-prefill-ckpt-chunk 24 -b 32768 \
  --lm-prefill-ubatch 2048 --lm-prefill-segment 32768 --hybrid-moe-prefill-ubatch 0 \
  --lm-prefill-slots 3 -lv 4 --device CUDA0 --hybrid-moe-prefill-free-all \
  --spec-type draft-mtp --spec-draft-p-min 0.1 --spec-draft-n-min 0 --spec-draft-n-max 3 \
  --spec-mtp-defer -ctkd q8_0 -ctvd q8_0 --mtp-draft-vocab 32768 \
  --lm-prefill-fuse
```

Notes on these numbers:

- The 8 GB and 16 GB profiles use different `-fitt` values (16 and 8). Check the unit of `-fitt` in section 3 before copying one profile onto another card.
- The stats are the owner's own measurements in the listed sessions, not checked against the recorded evidence files. Treat them as observed, not as guaranteed on other hardware.
- The 8 GB profile runs the Q4_K_M quant on a GTX 1070; the two 16 GB+ profiles run the Q8_K_XL quant with MTP.
- The 16 GB profile lists `--hybrid-moe-prefill-free-all`. Section 3 recommends keeping that flag off, because it measured +0.4% to +3.5% per request. Verify it on your card before keeping it.

## 7. Multi-token prediction (`--mtp`)

In `arg.cpp`, `--mtp` belongs to the model download tool. It loads the MTP head. The
MTP self-speculation results in the record (G30) come from the research runner, not
from the canonical server command. G30 accepted MTP as opt-in, default off, with a
recipe per band. Draft depth above 1 lost.

### 7.1 The server's own MTP (`--spec-type draft-mtp`) with the layer-major prefill

`--spec-type draft-mtp` (upstream) asks the target for its hidden state at EVERY prompt
position, and keeps recurrent-state snapshots (`n_rs_seq`). The layer-major pass declines both,
so with plain `draft-mtp` the prompt takes the ordinary path (`--lm-prefill-fuse` and
`--lm-prefill-prearm` are refused at start-up). With `--spec-mtp-defer` (and no separate draft model) the draft cache holds
no prompt positions, and both are accepted (plan H106): the checkpoints the pass keeps are byte-identical to the ones taken
from the live state, also with the rollback snapshots on.

| Flag | Default | Effect |
|---|---|---|
| `--spec-mtp-defer` | off | MTP: no hidden states while the prompt is processed, so the prompt batches output only their last row and `--lm-prefill` takes them. Drafting starts at the second generated token (the first one has no hidden state of the position before it). The draft cache holds no prompt positions, so drafts are worse. Needs `-np 1` and `--spec-type draft-mtp`; one MTP head with its own cache only. The draft context then gets a ubatch of `max(16, n-max + 1)`: it never decodes more rows, and its compute buffer shrinks (564 -> 266 MiB for Qwen3.6-35B-A3B), which `--hybrid-moe` gives to the expert cache |

Inside the pass a context with snapshots runs as if `n_rs_seq` were 0 (plain delta-net graph,
plane 0 of the state, no keep-tail split) and is restored afterwards; the pass declines when a
rollback is pending (`rs_idx != 0`) or when the context extracts layer inputs (EAGLE3, DFlash).

Measured (Qwen3.8-27B-UD-Q6_K_XL, even layers on the CPU through `-ot`, `-t 16`, q8_0 KV, 128 greedy tokens, RTX 5090 Laptop,
`docs/currentstate.md` 2026-10-20): prefill / decode in tok/s, drafts accepted.

| Prompt | no speculation | `draft-mtp` | `draft-mtp --spec-mtp-defer` |
|---|---|---|---|
| 8k | 1082 / 3.53 | 409 / 8.49, 67% | 1085 / 6.44, 43% |
| 24k | 1163 / 3.47 | 409 / 6.92, 52% | 1166 / 5.79, 40% |
| 50k | 1042 / 3.48 | 389 / 8.10, 65% | 1038 / 5.82, 39% |
| 250k (the pass found no free VRAM) | 276 / 3.19 | 79 / 1.54, 46% | 278 / 4.72, 31% |

Deferred MTP finishes a request with a 128-token answer first at every length measured (at 250k only
by 2% of the wall time over no speculation: 925 s against 944 s, and 3,260 s for full MTP). With longer
answers full MTP wins up to 50k: break-even about 320 / 1,350 / 1,650 generated tokens at 8k / 24k / 50k
(arithmetic from the table, not measured). At 250k full MTP decodes slower than no speculation. At equal chunk size (`--lm-prefill-ubatch 512`) the
first-token log-probabilities of the three paths are identical to the last digit at 8k, 24k and 50k,
cold and after a checkpoint resume.

### 7.2 KV cache types: K and V must have the same type (default build)

The CUDA flash attention of the default build (`GGML_CUDA_FA_ALL_QUANTS=OFF`) has kernels only for a K and a V cache of the SAME type: f16/f16, q4_0/q4_0, q8_0/q8_0, bf16/bf16 (`fattn.cu`, `ggml_cuda_get_best_fattn_kernel`). Any other pair, for example `-ctk q8_0 -ctv q4_0`, or `-ctvd q4_0` next to the default f16 `-ctkd`, has no GPU kernel: the scheduler runs the attention on the CPU and copies the cache to it. Prompt and decode then crawl while the GPU idles (measured: 0% GPU, 7 W, 9 CPU threads busy for minutes, against 95% GPU with `q8_0/q8_0`). Use matching types, or build with `GGML_CUDA_FA_ALL_QUANTS=1 BUILD_DIR=build/llama-cuda-faq tools/build/build-rtx5090.sh` (a much longer compile). The target (`-ctk/-ctv`) and the MTP draft (`-ctkd/-ctvd`) caches are checked separately.

**Quality of the K/V cache types** (llama-perplexity `--kl-divergence`, dense Qwen3.8-27B-UD-Q6_K_XL, f16/f16 reference, 8,190 scored tokens of the 20.7k-token web page text, 24 layers on the host, RTX 5090 Laptop; the standard error of the KLD is 0.0007-0.0008; single-token maxima of 10-12 nats appear in every quantized arm):

| `-ctk` / `-ctv` | KV size at 128k | PPL ratio | mean KLD | same top-1 | 99% KLD | RMS dp |
|---|---|---|---|---|---|---|
| q8_0 / q8_0 | 4,250 MiB | 1.0007 | 0.0016 | 99.29% | 0.0058 | 1.10% |
| q8_0 / q4_0 | 3,250 MiB | 1.0013 | 0.0034 | 98.61% | 0.0200 | 1.72% |
| q4_0 / q4_0 | 2,250 MiB | 1.0040 | 0.0052 | 97.86% | 0.0461 | 2.33% |

Two f16/f16 runs against each other give KLD 0.0000 (the path is deterministic). With `--fattn-head-tile` the same arms give KLD 0.0018 (q8/q8) and 0.0057 (q4/q4) against the f16 reference, 98.03% same top-1 against the untiled q4/q4 logits; a different batch size alone (`-ub 256` against 512, untiled) moves the logits by KLD 0.0035, so this is the floor of any change in arithmetic. Mixed K/V types need `GGML_CUDA_FA_ALL_QUANTS=1` (above).

`--hybrid-moe-freq FILE` (env `LLAMA_ARG_HYBRID_MOE_FREQ`) takes a table of how often each expert is selected (one line per layer, one integer per expert). The engine uses it for the experts of the initial cache and as a tie-break until it has statistics of its own, so the first shrink of the cache after a start keeps the popular experts. Build it from your own traffic: serve a workload once with `LLAMA_MOE_HYBRID_TRACE=trace.bin`, then `python3 tools/pascal/make_freq_prior.py trace.bin --out freq.txt`. A table from 1,390 rows of other short chats gave +4.4% decode on the mean of three held-out cold chats (+13.7% on the first), hit rate 0.569 -> 0.607 (H72); a table from a code continuation at 16k tokens of depth gave +5.4% on the same chats, and the worst table I could build (the matched one inverted, rarest experts first) cost 1.4%, all in the first chat (H73); the warm-up of the upstream server no longer primes the engine, so without a table the first requests after a start decode a few percent slower.

**Second GPU as an extra expert tier (opt-in, environment only).** `LLAMA_MOE_HYBRID_G1_SLOTS=N` (or `auto`) keeps N more experts per layer in the VRAM of a second GPU (`--hybrid-moe-gpu1 N|auto`, env `LLAMA_ARG_HYBRID_MOE_GPU1`; `LLAMA_MOE_HYBRID_G1_DEVICE`, default 1; both cards must be visible and the model must stay on the first: `-dev CUDA0 -sm none`). An expert that misses the main cache but sits there is computed by the second GPU while the host computes the rest, and the two partial sums are added. `auto` fills the card except `LLAMA_MOE_HYBRID_G1_RESERVE_MIB` (default 700): 99 slots x 40 layers = 7.2 GiB on an 8 GiB card. The tier fills at start from the frequency table and then swaps up to `LLAMA_MOE_HYBRID_G1_B` (default 25) experts per decode row from host memory with the main cache's policy. It needs the lean host leg (the `--hybrid-moe` default). `LLAMA_MOE_HYBRID_G1_CHECK=1` also computes every tier-1 result on the host and reports the largest difference (a debugging aid, it slows decode). Use it with `LLAMA_MOE_HYBRID_THREADS=4` (the tier takes load off the host team and its thread needs a CPU) and `LLAMA_MOE_HYBRID_G1_B=40`. Measured on two GTX 1070 against the tuned one-GPU command (plan H78): decode +24.0% over 8 chats, +29.4% after 32k tokens of context, +22.6% after 98k, prefill unchanged. Not validated beyond that (see the plan).

**Two-GPU prefill (opt-in, needs `--lm-prefill`).** `--lm-prefill-peer-gpu N` loads a second copy of the model on CUDA device N (a context of `--lm-prefill-peer-ctx` tokens, default 33,024; its experts are not copied: it reads the first GPU's pinned banks and stages them one layer at a time) and uses it in two ways, by the size of the prompt batch. A batch of `--lm-prefill-peer-min` tokens or more (default 3,584) is split by token position: the first GPU computes the first half of the batch's chunks, the second GPU the second half one layer behind it, and the K/V and recurrent state of each layer move over as the layer completes. A smaller batch of at least `--lm-prefill-min` tokens (256 when the peer GPU is on and the flag is not given, instead of 1,024) alternates blocks of two layers between the GPUs, the activations hopping over PCIe peer-to-peer: each GPU then streams only half of the 16.9 GiB of expert banks, which is what bounds a pass of 3k tokens or less (the 512-token tail of every prompt, too). Use it with `-b 16384` (the owner's `-b 4096` leaves each GPU copy-bound). Measured (plan H102, H95b; A-B-B-A, cold prefill, `-fitt 512` recipe with the expert tier shrunk to 42 slots): 2,048 tokens x1.56, 3,072 x1.29, 4,096 x1.14, 16,384 x1.77 (743 -> 1,317 tok/s), decode +21.5% over 8 chats; GPU 1 peaks at 7,773 MiB. At an equal expert-cache size the result is bit-identical to the one-GPU pass (every token and top-5 logprob: 9 of 9 prompt sizes, 6 continuation requests); with the default dynamic cache the cache can regrow to a different slot count (one slot per 2 MiB of difference in free memory at the threshold), which moves the text of a greedy decode the way any such change does. GPU 1 then holds 2.9 GiB idle and 4.6 GiB during a pass, so the expert tier has to shrink (`LLAMA_MOE_HYBRID_G1_RESERVE_MIB=4900` leaves it about 42 slots); without the follower the tier alone gives decode +38.6% and no prefill gain (H83). A prompt whose position would exceed `--lm-prefill-peer-ctx` is not served by the second GPU (set it to at least the longest prompt, 33,024 covers 32k); for long agent sessions raise it to the typical depth and give the follower's KV room: the follower keeps ~10.4 MiB of K/V per 1,000 tokens of context, so raise `LLAMA_MOE_HYBRID_G1_RESERVE_MIB` by that plus about 100 MiB. Measured (plan H116, A-B-B-A, fuse + prearm, depth 40,000 tokens): context 70,000 with the reserve at 5,400 MiB makes the deep prompt x1.18 faster (-15% of the time), a +1,504-token follow-up at depth 40k 9-11% faster than the fused one-GPU flow (and 40-42% faster than the default flow), for 1.9% of short-chat decode (the tier is ~7 slots smaller) and no change at 2,048 / 16,384 tokens; GPU 1 peaks at 7,647 MiB, under the 7,990 limit. Without it a prompt deeper than 33,024 tokens still takes the fused one-GPU pass (-34% against the default flow at depth 40k). A failed follower makes the leader do its part in the split; in the interleave there is no fallback and the request fails loudly (HTTP 500), the next one works. Variables: `LLAMA_LM_ILV_MIN=0` turns the interleave off, `LLAMA_LM_PEER_OFF=1` the whole second GPU, `LLAMA_LM_PEER_DEEP_RULE=0` turns off the deep rule (a fused batch below `--lm-prefill-peer-min` goes to the token split when it has at least 2,900 tokens from position 8,000, or at least 1,490 tokens from position 90,000: 8-10% faster at depth 10k-102k, plan H122; `_A_N`, `_A_P`, `_B_N`, `_B_P` set the four numbers), `LLAMA_LM_PREFIX_PERSIST=0` gives each pass a fresh zero-filled buffer for the sequence state that a follow-up exports to the follower (the default keeps one buffer between passes: the export of a 1.1 GiB state takes 235 ms instead of 645 ms, which makes follow-ups at depth 98-102k about 6% faster in the interleave and in the split from the second follow-up on; plan H121), `LLAMA_LM_PEER_OWN_SRC=1` makes the follower page-lock its own copy of the banks (the interleave then gains x1.15 at 1,500-2,000 tokens instead of x1.6), `LLAMA_LM_PEER_FRAC` moves the split; test and diagnosis hooks: `LLAMA_LM_PEER_FAIL=layer` (with `_ONCE`, `_AFTER=k`), `LLAMA_LM_ILV_TRACE`, `LLAMA_LM_ACT_HASH`, `LLAMA_LM_STATE_HASH`, `LLAMA_LM_SLOT_VERIFY`, `LLAMA_LM_PEER_VERIFY`.

**Draft head restriction (opt-in).** `--mtp-draft-vocab N` (env `LLAMA_ARG_MTP_DRAFT_VOCAB`, model-graph variable `LLAMA_MTP_DRAFT_VOCAB_N`) makes the MTP draft head read only the first N rows of the output head (0 = all 248,320). The draft is verified by the target, so only the speed changes: a draft step reads 398 MiB less and the round is about 5% shorter, but the acceptance falls when N is small (8 points at 32,768; within 0 to 4 points at 65,536 and 131,072). Measured A-B-B-A (plan H81b-d): 131072 gives +4.5% decode with the second-GPU tier and +2.4% without; 65536 gave +5.2% with the tier. Recommended: `--mtp-draft-vocab 131072`. The command measured as a whole (plan H83) is the tuned one-GPU command plus `--hybrid-moe-gpu1 auto --mtp-draft-vocab 131072 -ot "blk\.40\.ffn_(up|gate|down)_exps\.weight=CUDA0"` with `LLAMA_MOE_HYBRID_THREADS=4` and `LLAMA_MOE_HYBRID_G1_B=40`: decode +38.6% over 8 chats, +38.3% after 32k tokens of context and +32.9% after ~98k, prefill unchanged. Beyond ~140k tokens of context leave the `-ot` flag out: it keeps 432 MiB of GPU 0 for good, the layer-major pass then finds no room for the KV cache of the context and falls back to the ordinary path (prefill x0.62 at 190,000 tokens); without it the tier stack gives decode +17.9% at 190,000 tokens with the prefill unchanged (plan H98, H99). The setting is read once when the first graph is built, so it must be set before the model loads (the flag does that).
