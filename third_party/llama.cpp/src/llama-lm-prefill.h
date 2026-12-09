#pragma once

// G32: state of the server's layer-major prefill (llama-lm-prefill.cpp); internal to libllama

#include "llama-hybrid.h"
#include "llama-ple-readahead.h"

#include "ggml.h"
#include "ggml-cpp.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef LLAMA_LAYER_STREAMING

struct llama_layer_streaming;
struct llama_context;
struct llama_lm_bank_src;
class  llama_kv_cache;
class  llama_memory_recurrent_context;

// H94: what the two contexts of a sequence-split pass share while it runs
struct llama_lm_link {
    std::atomic<int>   layers_done{0};          // leader: layers finished for its chunks (the follower may take layer il once this is > il)
    std::atomic<bool>  abort{false};            // either side: stop waiting
    std::atomic<int>   fstate{0};               // follower: 0 running, 1 done, -1 failed
    int                kc          = 0;         // first chunk of the follower
    int64_t            lead_tokens = 0;         // tokens of the leader's chunks
    int64_t            p0          = 0;         // position of the batch's first token (the earlier batches' state went over at the start)
    std::vector<int32_t> widths;                // the leader's chunk widths (the follower's plan must be the same)
    llama_kv_cache *   lead_kv     = nullptr;
    int64_t            lead_c0     = 0;         // KV cell of position 0 in the leader
    const llama_memory_recurrent_context * lead_rc = nullptr;   // the recurrent cell of the leader's last chunk (valid once layers_done > 0)
    float *            lead_logits   = nullptr;  // the leader's logits row, written by the follower at the end
    // H102: the layer interleave (small batches): the GPUs alternate pairs of layers, each streams only its own banks, the activations hop between them
    bool               ilv           = false;
    std::atomic<int>   ilv_done{0};              // layers 0 .. ilv_done - 1 are complete (on whichever GPU owns them)
    std::atomic<bool>  joined{false};            // the follower's lm_run has started (a follower that returns without it did not run the pass)
    char *             slab_base[2]  = { nullptr, nullptr };   // [0] the leader's activation slab, [1] the follower's
    size_t             slab_half[2]  = { 0, 0 };
    int                dev[2]        = { 0, 0 };             // CUDA ordinals of the two
    size_t             lead_logits_n = 0;
    // H107: a fused pass (snapshot cuts) in the interleave: the rows of the follower's recurrent layers at each cut, [snapshot] -> (layer, 0 = r / 1 = s, bytes); the leader writes the blobs
    struct snap_row_t {
        int                  il;
        int                  kind;
        std::vector<uint8_t> bytes;
    };
    std::vector<std::vector<snap_row_t>> fol_snap;
    std::mutex              m;
    std::condition_variable cv;
};

// the follower's persistent thread: it runs llama_decode(follower, batch) when the leader hands it a pass
struct llama_lm_peer_worker {
    ~llama_lm_peer_worker();
    llama_context *         ctx = nullptr;      // the follower
    std::thread             th;
    std::mutex              m;
    std::condition_variable cv;
    std::condition_variable cv_done;
    bool                    stop = false;
    bool                    have = false;
    std::atomic<int>        result{0};
    std::atomic<int>        done{1};            // 1 = idle / finished
    llama_lm_link *         link = nullptr;
    // the follower's copy of the batch (sequence 0, logits for the last token only)
    std::vector<llama_token>   tokens;
    std::vector<llama_pos>     pos;
    std::vector<int32_t>       n_seq_id;
    std::vector<llama_seq_id>  seq_ids;
    std::vector<llama_seq_id*> seq_id_ptr;
    std::vector<int8_t>        logits_flag;
    // the leader's sequence state before the batch (p0 > 0), imported by the follower first; the buffer is kept between passes (H121: a fresh zero-filled vector cost 430 ms per GiB)
    uint8_t *                  prefix_buf = nullptr;
    size_t                     prefix_cap = 0;
    size_t                     prefix_n   = 0;
    void start(llama_context * follower);
    uint8_t * prefix_reserve(size_t n);         // room for n bytes (not zeroed unless LLAMA_LM_PREFIX_PERSIST=0); null when the allocation fails
    void kick(llama_lm_link * l, const llama_batch & b, bool want_logits, size_t prefix_bytes);
    int  wait();                                // blocks until the pass is over; its llama_decode result
};

struct llama_lm_state {
    bool    pool_win = false;     // T-POOL-03: this pass's slot window lives in the hybrid expert pool
    bool    reuse_on = false;     // T-POOL-01: the experts on the card are copied card to card
    bool    pass_done = false;    // T-POOL-04: the pass ran to its end (its window banks are whole)
    ~llama_lm_state();

    llama_lm_prefill_params p = {};

    // the slot window / feed machinery of the runner; its device buffers exist only while a pass runs
    std::unique_ptr<llama_layer_streaming> ls;

    int                  n_layer  = 0;
    std::vector<uint8_t> native;                    // per layer: 1 = the routed experts are on the device already (no slot, no copy)
    ggml_type            act_type = GGML_TYPE_F32;

    // resources of the pass that is running
    bool                   live          = false;
    bool                   slots_live    = false;
    bool                   vram_hooked   = false;
    bool                   sched_swapped = false;
    bool                   main_freed    = false;   // --lm-prefill-free-sched: the context's own scheduler gave its compute buffers back for this pass (lm_release reserves it again)
    ggml_backend_buffer_ptr slab;                   // two halves of [n_embd, slab_tokens] activations
    size_t                 slab_half     = 0;
    int64_t                slab_tokens   = 0;
    // a model with a sliding-window cache (flint): the window mask of every chunk of the running segment, filled once right after the chunk's memory context is applied
    // (while the ring's cell metadata is exactly the stock state) and read by every window layer. One slot per chunk, `swa_mask_slot` bytes each.
    ggml_backend_buffer_ptr swa_mask;
    size_t                 swa_mask_slot = 0;
    int32_t                swa_mask_slots = 0;
    // the same buffer, behind the masks: the small per-chunk inputs of the pieces (positions and the cell indices of the two caches; one slot of `swa_inp_slot` bytes per chunk)
    size_t                 swa_inp_off = 0;
    size_t                 swa_inp_slot = 0;
    size_t                 swa_alloc_bytes = 0;     // the whole buffer (what the footprint accounting subtracts)
    // DeepSeek V4.1 (T-DV-06): the values a layer hands to a later one, per row of the segment: the FFN pre-mix (two halves of [hc, slab_tokens] F32), the indexer top-k
    // ([dsv4_topk_max, slab_tokens] I32) and the candidate blocks ([dsv4_cand_max, slab_tokens] I32)
    // T-DV-07: the banks read straight from the model files into the slots' pinned staging (llama-lm-prefill.cpp)
    std::unique_ptr<llama_lm_bank_src> bank;
    // T-RT-2: LLAMA_LM_RING_RELEASE=1 frees the bank ring's pinned buffers whenever the pass's resources go back and allocates them again for the next pass
    bool                   ring_release = false;
    bool                   ring_failed  = false;    // the allocation failed: decode() returns an error instead of taking the ordinary path
    int                    ring_alloc_n = 0;        // re-allocations tried so far
    int                    ring_fail_at = 0;        // test hook LLAMA_LM_RING_FAIL_ALLOC: this re-allocation fails (0 = never)
    // T-DV-08: the context's own scheduler (and its compute buffer, ~2 GB for V4.1 at -ub 2048) was dropped for the running pass; lm_release recreates it
    bool                   ctx_sched_freed = false;
    // T-DV-08 host slab: two halves of [row, n_tokens] in pinned host memory (kept between passes, grown when a batch is bigger); the device slab then holds one chunk in, one out
    ggml_backend_buffer_ptr hslab;
    size_t                 hslab_half   = 0;        // bytes of the (single) host slab
    int64_t                hslab_rows   = 0;        // rows of the running pass's host-slab segment
    bool                   hslab_on     = false;    // the running pass uses it (the row store: rows [0, drows) on the device, [hrow0, hslab_rows) in the host slab)
    int64_t                drows        = 0;        // T-DV-08g: rows of the row store held on the device, behind the slab's two chunk buffers
    int64_t                hrow0        = 0;        // first row the host slab holds (its row 0)
    size_t                 slab_extra   = 0;        // bytes of the slab beyond its halves (the device rows)
    int                    slab_halves  = 2;        // T-DV-08i: 1 when the row store runs in place (LLAMA_LM_INPLACE=1)
    // T-DV-08k: a pure host row store pipelines its copies: the next piece's rows go in and the last piece's result goes out on a second CUDA stream while a piece computes
    // (pieces in place, alternating between the two chunk buffers). The backend first, so the events go before it.
    bool                   hs_pipe      = false;
    ggml_backend_ptr       copy_be;                 // host -> device (rows in, carries in)
    ggml_backend_ptr       copy_be2;                // device -> host (carries out, rows out): its own stream, so a piece's input never queues behind the previous result
    ggml_backend_event_ptr pipe_ev[2];              // rows (and carries) of buffer k & 1 are in
    ggml_backend_event_ptr pipe_ev_out[2];          // buffer k & 1's result is out
    ggml_backend_event_ptr pipe_ev_cout;            // the last piece's carries are out (the device carry region may be refilled)
    ggml_backend_event_ptr pipe_ev_cin;             // a device-row piece's carries are in (split row store: those pieces use no chunk buffer)
    // T-DV-08e host carries: the V4.1 top-k and candidate rows of the segment in pinned host memory (top-k at 0, candidates at hcarry_cand_off); the device carries hold one chunk of them
    ggml_backend_buffer_ptr hcarry;
    size_t                 hcarry_bytes    = 0;
    size_t                 hcarry_cand_off = 0;
    bool                   hcarry_on       = false;
    int64_t                plan_depth   = 0;        // T-DV-08: position after the batch being acquired (p0 + n); 0 = unknown
    int64_t                est_pass     = 0;        // review 2026-11-22: the compute-buffer estimate the running V4.1 pass was admitted with (the release warns when the footprint exceeds it)
    int64_t                var_depth    = 0;        // T-DV-08: plan_depth of the pass that measured var_meas
    ggml_backend_buffer_ptr dsv4_carry;
    size_t                 dsv4_carry_bytes = 0;
    size_t                 dsv4_pre_half    = 0;
    size_t                 dsv4_topk_off    = 0;
    size_t                 dsv4_cand_off    = 0;
    int32_t                dsv4_topk_max    = 0;
    int32_t                dsv4_cand_max    = 0;
    ggml_backend_sched_ptr sched_pp;                // while a pass runs: holds the context's own scheduler (the pass's is swapped in); otherwise empty
    ggml_backend_sched_eval_callback pass_cb = nullptr;   // the eval callback the pass scheduler was created with (the seed capture puts it back after the pieces it probed)
    void *                 pass_cb_ud    = nullptr;
    size_t                 sched_est     = 0;       // compute buffer the last pass needed (for the next pass's room estimate)
    int64_t                free_pre      = 0;       // device free memory when the room was made for the running pass
    int64_t                slot_total    = 0;       // the running pass's slot window
    int32_t                cur_w         = 0;       // the running pass's widest chunk
    int64_t                var_meas      = 0;       // what the last pass really took besides slot window and slab (scheduler buffer, CUDA pools, temporaries)
    int32_t                var_w         = 0;       // the widest chunk of that pass
    int64_t                t_acquire_us  = 0;       // time the last lm_acquire took

    // G42: checkpoints taken inside the pass
    std::vector<int32_t>   snap_req;                // token counts (from the first token of the next batch) at which the recurrent state is wanted
    struct snap_t {
        int32_t              cut = 0;               // tokens of the batch before the snapshot
        std::vector<uint8_t> blob;                  // what llama_state_seq_get_data_ext(PARTIAL_ONLY) writes for the sequence at that point
    };
    std::vector<snap_t>    snaps;                   // the snapshots the last decode made (empty: that decode made none)
    int64_t                n_snap        = 0;

    // G42: the pass prepared in the idle time
    bool                   armed         = false;   // slot window, slab and pass scheduler are held for the next pass (live is true too)
    bool                   armed_batch   = false;   // ... for a batch the caller decided to send whole: taken whatever its size
    int32_t                armed_w       = 0;       // widest chunk the armed room was made for
    int32_t                ubatch_cfg    = 0;       // the configured chunk width and slab segment; p.ubatch / p.segment are lower for a pass that did not fit with them (qwen4exp)
    int32_t                segment_cfg   = 0;
    int64_t                acq_depth     = 0;       // qwen4exp: the history length (cells) the room held now was sized for
    int64_t                plan_cells    = 0;       // qwen4exp: the cell behind the last token of the batch being acquired
    int64_t                est_extra     = 0;       // qwen4exp: by how much a pass took more than its estimate (the next estimates add it)
    int32_t                qsa_group     = 0;       // qwen4exp: query tokens per attention group of the pass the room was made for, 0: whole chunks
    int64_t                armed_n       = 0;       // tokens of the batch it was armed for (armed_batch)
    int64_t                n_arm         = 0;
    int64_t                n_arm_used    = 0;
    int64_t                n_arm_wasted  = 0;
    int64_t                t_arm_us      = 0;       // time the last arm took

    // the slot window, the slab and the pass scheduler kept from one decode to the next (llama_lm_prefill_expect_more)
    int64_t                expect_n      = 0;       // the caller's hint: tokens of the decode behind the next one
    int64_t                carry_n       = 0;       // the hint of the running decode
    bool                   keep          = false;   // the running pass staged the first banks of the next one: the resources stay
    bool                   carried       = false;   // the held resources come from the last pass
    int32_t                alloc_w       = 0;       // widest chunk the room was made for
    int64_t                n_carry       = 0;       // passes whose resources stayed

    // background read-ahead of the per-layer embedding table rows (created at the first hint)
    std::unique_ptr<llama_ple_readahead> ple_ra;

    // H94: the follower of a sequence split
    llama_context *                       peer_ctx = nullptr;
    int32_t                               peer_min = 0;
    std::unique_ptr<llama_lm_peer_worker> peer_worker;
    int64_t                               n_split = 0;      // passes that ran split
    int64_t                               n_split_fallback = 0;

    // T-POOL-01 (LLAMA_LM_REUSE_RESIDENT=1): the experts that the expert cache holds, per host bank tensor, while a pass or a preparation stages banks from them
    std::unordered_map<const ggml_tensor *, std::vector<const void *>> reuse;
    int64_t reuse_n     = 0;   // resident (layer, expert) units in `reuse`
    int64_t reuse_card0 = 0;   // the slot window's card / host byte counters when `reuse` was set
    int64_t reuse_host0 = 0;
    int64_t reuse_inplace0 = 0;     // T-POOL-04: the bytes read in place

    llama_lm_prefill_progress_cb progress_cb = nullptr;     // the caller's statistics of a running pass
    void *                       progress_ud = nullptr;
    // statistics
    int64_t n_pass  = 0;
    int64_t n_attempt = 0;     // lm_run entries (fault injection)
    int64_t n_tok   = 0;
    double  t_total = 0.0;
};

#endif // LLAMA_LAYER_STREAMING
