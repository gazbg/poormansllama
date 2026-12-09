#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <unordered_map>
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
// give the whole expert cache back (a layer-major pass does not read it); false: this cache cannot be released, nothing changed
bool llama_moe_hybrid_release_cache_impl();

// H104: while on, a growing resize queues its host uploads and returns; the new slots are published when their copy has completed (LLAMA_MOE_HYBRID_REGROW_ASYNC must also be set)
void llama_moe_hybrid_set_async_fill(bool on);
void llama_moe_hybrid_set_grow_keep(bool on);    // a grow keeps the experts that are on the device (env LLAMA_MOE_HYBRID_REGROW_KEEP=0: off)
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

// T-POOL-01: the experts that the expert cache holds, keyed by the host bank tensor they are a copy of (the three routed-expert banks of every MoE layer); entry e is the device
// address of expert e's slice, or nullptr. Only published slots are listed (their copy has completed), and every submitted copy into the cache is waited for first. Valid until
// the next decode step or cache resize (hold the cache meanwhile). *n_experts_out: the number of resident (layer, expert) units. False without exactly one engine.
bool llama_moe_hybrid_resident_impl(std::unordered_map<const ggml_tensor *, std::vector<const void *>> & out, int64_t * n_experts_out);
// while held, a cache resize is refused (and logged): a resize frees the buffers that a layer-major pass copies from
void llama_moe_hybrid_hold_cache_impl(bool on);
// --hybrid-moe-pool (T-POOL-03, docs/plans/unified-expert-pool-plan.md 2.3/2.4): the slot window of a layer-major pass inside the expert pool. Window slot s is the units
// [s x n_expert, (s + 1) x n_expert) in expert order. enter: the decode cache moves above the window and keeps as many slots per layer (never more than it has) as leaves
// need_free_bytes of device memory free (to_min: min_slots); experts on the device stay there; false (nothing changed) when min_slots does not. bind: where window slot s
// holds a package member of host bank `host_bank`. leave: the window rejoins the cache; its units stay mapped until the next resize (compact_now: at once).
bool llama_moe_hybrid_pool_active_impl();
// whether a layer-major pass can put its slot window into the pool (T-POOL-04: only when all expert banks of the model have the same shape, i.e. the pool has one class)
bool llama_moe_hybrid_pool_window_ok_impl();
bool llama_moe_hybrid_window_enter_impl(int window_slots, int64_t need_free_bytes, int min_slots, bool to_min, int * slots_before, int * slots_after);
bool llama_moe_hybrid_window_bind_impl(const ggml_tensor * host_bank, int window_slot, ggml_backend_buffer_t * buf, void ** addr);
void llama_moe_hybrid_window_leave_impl(bool compact_now);
// T-POOL-04: called before leave by a pass that completed: window slot s still holds the whole bank of the layer whose host up bank is slot_up_bank[s] (nullptr: nothing)
void llama_moe_hybrid_window_keep_impl(const ggml_tensor * const * slot_up_bank, int n);

bool llama_moe_hybrid_make_room_impl(int64_t need_free_bytes, int64_t slack_bytes, int min_slots, bool * shrunk, bool keep_only = false);

// G31: resize the cache so that keep_free_bytes + safety_bytes of device memory stay free (slots clamp to [min_slots, max_slots]); between decodes only. False when there is no engine or the resize failed.
bool llama_moe_hybrid_auto_resize_impl(int64_t keep_free_bytes, int64_t safety_bytes, int min_slots, int max_slots, int * slots_before, int * slots_after, int64_t * free_before_bytes);
