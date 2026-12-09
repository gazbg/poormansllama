#ifndef LLAMA_HYBRID_H
#define LLAMA_HYBRID_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

// Private fork (G31): the hybrid MoE expert-cache decode, for frontends such as llama-server.
// The functions exist in every build; without LLAMA_LAYER_STREAMING (CUDA) they report "not available" and do nothing.

// true when this libllama was built with the hybrid MoE engine
LLAMA_API bool llama_hybrid_available(void);

// Set the engine's environment for variables that the caller did not set. Call BEFORE the context is created.
// initial_slots: expert-cache slots per layer at creation (<= 0: 14); freq_path: expert frequency table (NULL: uniform prior)
LLAMA_API void llama_hybrid_prepare_env(int32_t initial_slots, const char * freq_path);

// true when an engine exists in this process (the context was created with the environment above and expert banks on the host)
LLAMA_API bool llama_hybrid_active(void);

// Size the VRAM expert cache so that keep_free_mib + safety_mib of device memory stay free; slots clamp to [min_slots, max_slots].
// Call between decodes only (no request in flight). The context's cached decode graph is dropped. Returns false when there is no engine or the resize failed.
LLAMA_API bool llama_hybrid_auto_size(struct llama_context * ctx, int32_t keep_free_mib, int32_t safety_mib, int32_t min_slots, int32_t max_slots,
                                      int32_t * slots_before, int32_t * slots_after, int32_t * free_before_mib);

// Keep keep_free_mib + safety_mib of device memory free while the lazily committed KV cache grows (LLAMA_KV_LAZY): before every commit the expert cache shrinks as far as needed,
// by slack_mib more than the commit asks, so that the next commits do not shrink it again. ctx is the context whose decode graph is dropped when that happens outside a decode (a state restore).
// Call once, after the first llama_hybrid_auto_size.
LLAMA_API void llama_hybrid_set_margin(struct llama_context * ctx, int32_t keep_free_mib, int32_t safety_mib, int32_t slack_mib, int32_t min_slots);

// The prefill window: while a decode has a batch of >= min_tokens tokens, the physical batch size is ubatch_big (the stock-path prefill copies every expert bank once per ubatch, so a bigger one is much faster) and the
// expert cache gives the room for its compute buffers back afterwards. Call once, after llama_hybrid_set_margin. ubatch_big <= the context's ubatch: off.
LLAMA_API void llama_hybrid_set_prefill(struct llama_context * ctx, int32_t ubatch_big, int32_t min_tokens, int32_t max_slots);

// VOD-2 (docs/plans/vision-on-demand-plan.md): a transient user of device memory, such as the vision projector's encode window, asks for need_bytes. What is not free comes from the context's compute
// buffers (--lm-prefill-free-sched), then from the expert cache, shrunk only as far as needed; the keep-free margin of llama_hybrid_set_margin holds. Returns false, with everything given back, when the
// room cannot be made.
// llama_hybrid_vram_release() ends the window; the cache regrows at the first decode of <= 16 tokens (consecutive windows and passes of one request share one shrink). Call between decodes only.
LLAMA_API bool llama_hybrid_vram_acquire(struct llama_context * ctx, int64_t need_bytes);
LLAMA_API void llama_hybrid_vram_release(struct llama_context * ctx);

// Seed the expert cache's popularity statistics from the routing of the last n_tokens tokens of a prompt (read from the 17 .. min_tokens-1 token decodes the server cuts before the end of a prompt), so that
// the first generated tokens already find the experts of the new prompt. n_tokens <= 0: off. Call once, after llama_hybrid_set_margin.
LLAMA_API void llama_hybrid_set_seed(struct llama_context * ctx, int32_t n_tokens);

// G32: layer-major prefill. A decode whose batch is >= min_tokens prompt tokens of one sequence runs layer by layer (every routed-expert bank is copied from the host ONCE into a VRAM slot window while all
// chunks of the batch go through that layer) instead of ubatch by ubatch (every ubatch copies all banks). The slot window, the activation slab and the pass's compute buffer exist only while a pass runs.
// Works with or without the hybrid engine (the decode after the prefill is whatever the context does: stock placement, or the hybrid expert cache). Batches it cannot take run the ordinary path.
struct llama_lm_prefill_params {
    int32_t n_slots;      // layer slots in the VRAM window; 2 overlaps the next bank's copy with the compute of this one
    int32_t ubatch;       // tokens per chunk (2048)
    int32_t segment;      // tokens per activation-slab segment, a multiple of ubatch (16384): bounds the slab, the layer sweep repeats per segment
    int32_t min_tokens;   // smallest batch that is taken (1024)
    int32_t act_bf16;     // 1: bf16 activation slab (half the memory), 0: f32
    int32_t device;       // CUDA device index (0)
    int32_t copy_piece_mib;  // paced bank copies: piece size in MiB, 0 = off (one copy per bank), -1 = the default (Flint 64, others off; env LLAMA_LM_COPY_PIECE_MIB)
    int32_t copy_window;     // paced bank copies: pieces in flight, -1 = the default (2; env LLAMA_LM_COPY_WINDOW)
    int32_t mm_batches;      // VOD-4 (DL-20): 1: the pass also takes the batches of an image prompt (embedding rows, text behind an image: M-RoPE cells outnumber positions); 0 (default): it declines them as before
    int32_t free_main_sched; // 1: when the memory guard cannot make room for a pass inside decode(), the context's own compute buffers (~1 GiB at -ub 512) are freed for the duration of the pass and reserved again after it (~0.15 s); 0: the batch takes the ordinary path
};
LLAMA_API struct llama_lm_prefill_params llama_lm_prefill_default_params(void);

// Qwen3.5/3.6 MoE contexts only (flash attention on). Layers whose routed experts are on the device already (for example -ncmoe N) are computed in place. Call after the context exists and, with the hybrid
// engine, after llama_hybrid_set_margin. false + err: not enabled.
LLAMA_API bool llama_lm_prefill_enable(struct llama_context * ctx, const struct llama_lm_prefill_params * p, char * err, size_t err_len);
LLAMA_API void llama_lm_prefill_disable(struct llama_context * ctx);
LLAMA_API bool llama_lm_prefill_active(const struct llama_context * ctx);

// Statistics of a running layer-major pass. The whole batch runs inside one llama_decode, and no token of it is finished before the last layer, so the caller cannot measure progress from outside.
// The callback runs on the thread inside llama_decode: after each layer of a segment (done false) and once when the pass has finished (done true).
struct llama_lm_prefill_progress {
    int32_t n_tokens;     // tokens in the pass
    int32_t layer;        // layers finished in the current segment
    int32_t n_layer;
    int32_t segment;      // current segment, counted from 1 (each segment is one sweep of the layers)
    int32_t n_segments;
    float   fraction;     // 0 .. 1: layer sweeps weighted by the segment's tokens (an estimate of the work done)
    double  seconds;      // since the pass started
    bool    done;
};
typedef void (*llama_lm_prefill_progress_cb)(const struct llama_lm_prefill_progress * p, void * user_data);
// call after llama_lm_prefill_enable; cb == NULL: off (the default)
LLAMA_API void llama_lm_prefill_set_progress(struct llama_context * ctx, llama_lm_prefill_progress_cb cb, void * user_data);

// G42: checkpoints taken INSIDE the layer-major pass. For the NEXT llama_decode only: token counts (from the batch's first token, 0 < cut < n_tokens) at which the sequence's recurrent state is wanted.
// A pass that takes the batch cuts a chunk boundary at each of them and keeps the state there; llama_lm_prefill_snap_count says how many it made (0: the batch took the ordinary path, nothing was kept).
LLAMA_API void    llama_lm_prefill_snap_request(struct llama_context * ctx, const int32_t * cuts, int32_t n_cuts);
LLAMA_API int32_t llama_lm_prefill_snap_count(const struct llama_context * ctx);
LLAMA_API int32_t llama_lm_prefill_snap_cut(const struct llama_context * ctx, int32_t i);
// the bytes llama_state_seq_get_data_ext(ctx, dst, size, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) would have written when the sequence ended at that cut; dst == NULL: the size. Valid until the next llama_decode.
LLAMA_API size_t  llama_lm_prefill_snap_data(struct llama_context * ctx, int32_t i, uint8_t * dst, size_t size);

// G42: prepare the pass before the batch arrives. seq_id < 0: in the idle time, for a batch of about n_tokens (make room, allocate the slot window / slab / pass scheduler, copy the banks of the first layers);
// seq_id >= 0: for the batch of n_tokens that continues this sequence and that the caller is about to send whole (the sequence's cache layout is checked too; the batch is then taken whatever its size).
// true: the resources are held (armed) and the next llama_decode of a batch the pass can take uses them; any decode of <= 16 tokens, or of a big batch the pass cannot take, gives them back.
LLAMA_API bool    llama_lm_prefill_arm(struct llama_context * ctx, llama_seq_id seq_id, int32_t n_tokens);
LLAMA_API void    llama_lm_prefill_disarm(struct llama_context * ctx);
LLAMA_API bool    llama_lm_prefill_armed(const struct llama_context * ctx);
// Call before a llama_decode when another decode of about n_tokens follows right behind it (a long prompt sent in batches): the pass of the first one then keeps its slot window, slab and
// compute buffer and ends by copying the banks of the first layers, so the second one starts without waiting for them. They are given back as for an armed pass (llama_lm_prefill_arm).
LLAMA_API void    llama_lm_prefill_expect_more(struct llama_context * ctx, int32_t n_tokens);
// The tokens of the decode behind the next one. A model with a large memory-mapped per-layer embedding table (Qwen4) then reads their rows ahead. A hint: it changes no output.
LLAMA_API void    llama_lm_prefill_next_tokens(struct llama_context * ctx, const llama_token * tokens, int32_t n_tokens);

// H94 (private fork): the sequence split of the layer-major prefill over two GPUs. The follower is a second context of the same model on the other GPU, created by the caller between
// llama_lm_prefill_follower_scope(true) and (false) (its KV cache then does not use the lazy commit, which is process-global) and enabled with llama_lm_prefill_enable (params.device = its
// CUDA ordinal, a context of one sequence). A batch of at least min_tokens tokens that the leader's pass takes (fresh sequence, one segment) is split: the leader computes the first part,
// the follower the rest, one layer behind, and the K/V and recurrent state of each layer move over as the layer completes. Anything else runs as before.
LLAMA_API void    llama_lm_prefill_follower_scope(bool on);
LLAMA_API bool    llama_lm_prefill_set_peer(struct llama_context * leader, struct llama_context * follower, int32_t min_tokens);
LLAMA_API int64_t llama_lm_prefill_n_pass(const struct llama_context * ctx);

// Dense decode streaming (dense Qwen3.5/3.8 only, CUDA): the listed layers (ascending; their weights are in host memory, for example placed with --lm-prefill-host-layers) are computed ON THE DEVICE during decode
// (batches of fewer than 32 tokens) from n_slots VRAM slots that a copy stream refills while the CPU computes the other host layers. The number of layers must be a multiple of n_slots (or not exceed it).
// Call after the context exists. false + err: not enabled.
struct llama_dense_stream_params {
    const int32_t * layers;     // the streamed decoder layers, ascending
    int32_t         n_layers;
    int32_t         n_slots;    // slots in the VRAM ring (2 or 3)
    int32_t         device;     // CUDA device index (0)
    // G-DYN: a dynamic plan. Every host layer is a candidate ring layer; the statistics of the previous decode steps (copy time, CPU time between ring layers, GPU time of a ring layer) choose the ring
    // between steps (include/llama-dense-plan.h); `layers` is then ignored. New members go last: the struct is initialised positionally.
    const int32_t * host_layers;   // the host layers, ascending (needed when dynamic)
    int32_t         n_host;
    int32_t         dynamic;       // 0 = the fixed plan in `layers`
    int32_t         percentile;    // confidence of the dynamic plan, 50..99 (0 = 95)
    // G-EVICT: host layers with a VRAM slot of their own (never recycled): computed on the device in decode steps like resident layers, released for the layer-major pass, filled again at the first decode step
    const int32_t * dedicated;
    int32_t         n_dedicated;
};
LLAMA_API bool llama_dense_stream_enable(struct llama_context * ctx, const struct llama_dense_stream_params * p, char * err, size_t err_len);
LLAMA_API void llama_dense_stream_disable(struct llama_context * ctx);
LLAMA_API bool llama_dense_stream_active(const struct llama_context * ctx);
// waits, dones, recoveries (a wait that found another layer in the slot), copies queued, bytes queued, microseconds spent queueing
LLAMA_API void llama_dense_stream_stats(const struct llama_context * ctx, int64_t * v6);

// Stop the helper threads and the callbacks of this API; call before the context is freed.
LLAMA_API void llama_hybrid_shutdown(void);
// The server tells the idle trim (env LLAMA_HYBRID_IDLE_TRIM_S) whether a slot is processing: busy = true while any slot works, false when all slots are idle. With this signal the trim only runs between requests;
// without it the trim watches the decode hook alone and can fire inside a long decode call or a pass. A cheap no-op when the idle trim is off.
LLAMA_API void llama_hybrid_set_busy(bool busy);
// --gpu-instances: call first on the thread that loads one instance's model and runs its decode loop. The hybrid / layer-major state of this API and the lazily committed KV buffers are
// per such thread; `cuda_ordinal` is the device that instance lives on (the lazy KV commits of this thread only see that device's buffers).
LLAMA_API void llama_hybrid_bind_thread(int32_t cuda_ordinal);
// --gpu-instances: while on, every model load of this process maps a given model file ONCE and shares that mapping (one copy of the host weights, one page-lock registration). Call before the first load
LLAMA_API void llama_model_share_mmaps(bool on);
// CUDA flash attention (TILE / MMA kernels) with a quantized K/V cache: convert K and V to f16 one KV head at a time instead of the whole layer (scratch / n_head_kv). Before the first context is created
LLAMA_API void llama_fattn_head_tile(bool on);
// --hybrid-moe: a prompt batch of fewer than n_tokens computes its routed experts on the CPU instead of copying them to the GPU first (GGML_OP_OFFLOAD_MIN_BATCH in the environment wins)
LLAMA_API void llama_hybrid_cpu_experts_below(int32_t n_tokens);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
#include <cstdint>
#include <vector>
// H111: move the snapshot's bytes out of the pass instead of copying them (63 MiB each); the pass's own copy is empty afterwards. False: no such snapshot
LLAMA_API bool llama_lm_prefill_snap_take(struct llama_context * ctx, int32_t i, std::vector<uint8_t> & out);
#endif

#endif // LLAMA_HYBRID_H
