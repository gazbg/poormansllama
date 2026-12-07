# dsv4-probe: evidence kit for DeepSeek V4 / V4.1 expert streaming

Host-side tools behind `docs/plans/deepseek-v41-support-plan.md` (section 2 and section 11). Nothing here changes an engine file. Outputs go to `build/dsv4-probe/` (untracked). Every command that touches CUDA goes through `tools/with-gpu-lock.ps1`; the CPU-only ones need no mutex.

| tool | what it measures | example |
|---|---|---|
| `gguf_extents.py` | where the routed-expert banks sit in a split GGUF (offsets, sizes, types, adjacency); dependency-free; `--n-expert` for a partial download | `python gguf_extents.py <shard1> --out ../../build/dsv4-probe/extents-v41.json` |
| `disk_read_bench.py` | unbuffered NVMe reads: sequential, 4 KiB random, expert-shaped (3 reads), mmap comparison | `python disk_read_bench.py --extents <json> --qd 1 2 4 8 --skip-mmap` |
| `bank_sweep_bench.py` | whole-bank unbuffered reads, i.e. a layer-major sweep's disk time | `python bank_sweep_bench.py --extents <json> --layers 3 --chunk-mib 64 --qd 4` |
| `feed_chain_bench.py` | NVMe to pinned host to VRAM chain (needs CUDA, run under the mutex) | `python feed_chain_bench.py --extents <json> --layers 4 --chunk-mib 64 --qd 4` |
| `expert-source-bench.cpp` + `build-expert-source-bench.bat` | the C++ `llama_expert_source` reader on the real shards (banks and expert modes) | `build-expert-source-bench.bat <llama build dir> <out dir>` then `expert-source-bench --mode banks --layers 4 --chunk-mib 64 --readers 3 <shard1..5>` |
| `route-trace.cpp` + `build-route-trace.bat` | per-token routed expert ids of every layer (cb_eval on `ffn_moe_topk-<il>`), PP / TG timing, optional `--cmoe` (experts in host memory, the rest on `-ngl`) | `build-route-trace.bat <llama build dir> <out dir>`; `route-trace -m <shard1> -p prompts.txt -o <dir> -t 16 -ngl 0 --greedy` (CPU: set `CUDA_VISIBLE_DEVICES=-1`) |
| `cuda-iq-probe.cu` + `build-cuda-iq-probe.bat` | does THIS nvcc compile the IQ dequantize / `vec_dot_iq*_q8_1` kernels correctly for this GPU? (found 2026-11-21: nvcc 13.2 is wrong for iq1_s / iq2_s / iq3_s on sm_120, nvcc 12.3 PTX is right); runs in a minute, needs CUDA, run under the mutex | `nvcc -gencode arch=compute_120,code=sm_120 ... cuda-iq-probe.cu -lggml-base` (see the .bat), then `cuda-iq-probe.exe` must print `RESULT: all correct` |
| `run-tg-compare.sh` | stock GPU path against the hybrid engine (`hyb<N>` = N VRAM slots per layer) through `route-trace --cmoe`, one arm after the other under the mutex | `bash run-tg-compare.sh <route-trace dir> <prompts> <out dir> <shard1> stock hyb8 hyb40` |
| `route_replay.py` | replays traces through cache policies (LRU, decayed LFU, prior, Belady) and two tiers; locality, skew, coverage | `python route_replay.py --dir <trace dir> --skip-layers 0` (V4 Flash: 3) |

Prompt file format for `route-trace`: `@@ <name> <n_predict>` on its own line, then the prompt text up to the next `@@` line.

Traps met while building the kit (details in the plan and in `docs/currentstate.md`): the main checkout's prebuilt `llama-completion.exe` / `llama-server.exe` are older than its `llama.dll` and crash on start with no output; `tools/with-gpu-lock.ps1 -Command` does not capture the child's output, so redirect inside the command string; a Bash heredoc that carries a backslash escape inside a Python string mangles it (write a script file instead); the first read of a cold SSD region ran at 1.1-2.1 GB/s in 2 of 6 chain runs.

`CMakeLists.txt` in this directory is a stand-alone project that builds the vendored tree plus `route-trace`; it needs the nested tree to configure with its defaults and is not the path used for the numbers above (the `.bat` files link against an already built tree).
