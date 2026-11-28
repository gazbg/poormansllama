#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <vector>

struct llm_graph_context;
struct llama_model;

// T-Q36-AER experimental hybrid MoE decode (LLAMA_LAYER_STREAMING builds only).
//
// Opt-in via env LLAMA_MOE_HYBRID=<VRAM cache slots per MoE layer>. For a
// single-token ubatch the routed experts that sit in a per-layer VRAM slot
// cache run on the GPU; the missed ones are posted to a pinned host mailbox and
// computed by a dedicated CPU thread pool over the model's own host expert
// tensors. Between tokens an EMA admission policy promotes experts into the
// cache on the CUDA auxiliary stream. Routing, expert ids and gate weights are
// never changed.
//
// build_ffn returns nullptr when the path does not apply (env unset, not a
// single-token decode, warmup, layer streaming active, dry-run model); the
// caller then builds the stock MoE FFN. Unsupported setups abort loudly.
// On success *pub receives the publish node that build_wait consumes.
// DeepSeek V4.1 (T-DV-10): `logits` is the router's logits tensor when the caller already built it (F32 accumulation), `exp_probs_b` the selection bias to use (the vision variant
// for embedding batches); both null = the hook builds the router matmul itself and uses no bias, as for the Qwen and flint callers.
ggml_tensor * llama_moe_hybrid_build_ffn(const llm_graph_context & g, const llama_model & model, int il,
                                         ggml_tensor * cur, ggml_tensor ** pub, ggml_tensor * logits = nullptr, ggml_tensor * exp_probs_b = nullptr);

// cur + the host engine's weighted sum of the experts that missed the cache
ggml_tensor * llama_moe_hybrid_build_wait(const llm_graph_context & g, ggml_tensor * cur, ggml_tensor * pub);

// stop and free the engine bound to this backend, if any
void llama_moe_hybrid_release(ggml_backend_t backend);

// Resize the VRAM slot cache of the one engine in this process (between decodes only; opt-in). The old cache is freed
// before the new one is allocated and the new one is refilled from the frequency prior. Keeps env LLAMA_MOE_HYBRID in step.
// Returns false and changes nothing when there is no engine or the slot count is invalid.
bool llama_moe_hybrid_resize_impl(int n_slot);

// H104: while on, a growing resize queues its host uploads and returns; the new slots are published when their copy has completed (LLAMA_MOE_HYBRID_REGROW_ASYNC must also be set)
void llama_moe_hybrid_set_async_fill(bool on);
// --gpu-instances: this thread serves one instance, so its engine count is its own: the process-wide env value LLAMA_MOE_HYBRID (the slot count at engine creation) is neither written nor compared
void llama_moe_hybrid_set_instance_thread(bool on);

// bytes the slot cache of the one engine in this process holds now and its slot count (the zero slot makes the size (n_slot + 1) x one slot row). False when there is no engine.
bool llama_moe_hybrid_cache_info_impl(int64_t * cache_bytes, int * n_slot);
bool llama_moe_hybrid_device_memory_impl(size_t * free_bytes, size_t * total_bytes);   // the device of the calling instance's engine

// G31: shrink the cache so that need_free_bytes of device memory are free (and slack_bytes more when it has to shrink); synchronizes the device first. No-op when they already are free.
// *shrunk is set when the cache changed. False when there is no engine or the resize failed.
// the refill after a resize keeps the popularity statistics and takes the highest-scoring experts (the server, G31j); off (the default, the runner): statistics reset, frequency-table order, as recorded
void llama_moe_hybrid_set_keep_stats(bool keep);

// G31s: ids == nullptr: report the engine's geometry; otherwise fold the routing of K prompt tokens (ids [K][n_layer][n_used], -1 = none) into the popularity statistics. False when there is no engine.
bool llama_moe_hybrid_seed_impl(const int32_t * ids, int K, int * n_layer, int * n_used);
// the memory lock of the most used experts (LLAMA_MOE_HYBRID_RAM_LOCK_MIB): stop locking new ones while a layer-major pass reads the disk; the next decode step resumes it
void llama_moe_hybrid_ram_lock_pause_impl();
int64_t llama_moe_hybrid_trim_working_set_impl();
int64_t llama_moe_hybrid_trim_expert_ranges_impl();      // unlocks (removes from the working set) only the mapped host expert pages
// the popularity scores of every layer (n_layer x n_expert doubles, engine layer order): get copies them out, set replaces them (both join the helper thread that reads them first); false without exactly one engine or on a size mismatch
bool llama_moe_hybrid_scores_impl(std::vector<double> * get, const std::vector<double> * set, int * n_layer, int * n_expert);
// T-HX-12 stash (pinned copies of the experts of the next regrow, taken from the pass's resident banks): begin before a pass, copy per layer from the pass's bank reader, poll between decodes
bool llama_moe_hybrid_stash_begin_impl(int target_slots, int64_t cap_bytes);
void llama_moe_hybrid_stash_copy_impl(int engine_layer, const char * const * srcs, const ggml_tensor * const * members, int n);
void llama_moe_hybrid_stash_poll_impl(bool force_release);
int64_t llama_moe_hybrid_avail_phys_impl();
int64_t llama_moe_hybrid_total_phys_impl();     // the machine's installed physical memory in bytes, -1 when unknown
bool llama_moe_hybrid_layer_map_impl(std::vector<int> & eng_of_abs_out);   // absolute layer -> engine layer (-1: dense)

bool llama_moe_hybrid_make_room_impl(int64_t need_free_bytes, int64_t slack_bytes, int min_slots, bool * shrunk);

// G31: resize the cache so that keep_free_bytes + safety_bytes of device memory stay free (slots clamp to [min_slots, max_slots]); between decodes only. False when there is no engine or the resize failed.
bool llama_moe_hybrid_auto_resize_impl(int64_t keep_free_bytes, int64_t safety_bytes, int min_slots, int max_slots, int * slots_before, int * slots_after, int64_t * free_before_bytes);
