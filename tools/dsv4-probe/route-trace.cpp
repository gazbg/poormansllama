// DeepSeek-V4 probe, step 3: record which routed experts every token uses, per layer.
//
// Stock llama.cpp path (no layer-major, no hybrid engine), CPU or GPU, any MoE architecture whose graph names the
// router output "ffn_moe_topk" (deepseek4, deepseek41, qwen35moe, ...).  The scheduler eval callback copies the
// [n_expert_used, n_tokens] I32 selection of every layer.  Nothing is changed in the model arithmetic.
//
// Output, one pair per prompt:
//   <out>/trace-<name>.bin   int16 little endian [n_token][n_layer][n_used], -1 where nothing was recorded.
//                            token 0 .. n_prompt-1 are the prompt (prefill), the rest are generated (decode).
//   <out>/trace-<name>.json  meta: n_prompt, n_gen, n_layer, n_used, n_expert, per-step decode ms, token ids, text.
//
// prompts file: blocks that start with a line "@@ <name> <n_predict>", the text follows until the next "@@" line.
#include "llama.h"
#include "llama-hybrid.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <malloc.h>
#include "../../third_party/llama.cpp/src/llama-expert-source.h"

#include <algorithm>
#include <cmath>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// Experiment T-DV-15: while a big prefill ubatch runs the stock graph, a thread reads the expert banks of the NEXT layers through the file cache (buffered, large sequential reads on a few
// threads), so that the graph's own reads of the mapped model find them in memory. Progress comes from the layer index of the router callback; one sweep = layers 0 .. n_layer-1.
struct bank_prefetch {
    struct ext { int file; uint64_t off; uint64_t len; };
    std::vector<std::vector<ext>> layer_ext;      // [layer] the three banks
    llama_expert_source src;
    int lead = 0;                                 // layers read ahead of the graph (0 = off)
    std::atomic<int64_t> tick_compute{-1};        // sweep * n_layer + layer of the graph's newest router output
    std::atomic<bool> enabled{false};             // only while a prefill ubatch runs
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> bytes{0};
    std::atomic<int64_t> n_wait_us{0};
    std::mutex mu;
    std::condition_variable cv;
    std::thread th;
    int n_layer = 0;
    int last_il = -1;
    int64_t sweep = -1;

    void note(int il) {                           // called from the router callback (data phase)
        if (lead <= 0 || !enabled.load()) {
            return;
        }
        if (il <= last_il) {
            sweep++;
        }
        last_il = il;
        tick_compute.store(sweep * n_layer + il);
        cv.notify_all();
    }
    void begin_sweeps() {                         // a new prefill ubatch starts: layer 0 of a fresh sweep next
        last_il = n_layer;                        // the first note() of the ubatch starts the next sweep (sweep numbers start at 0)
        cv.notify_all();
    }
    void run() {
        int64_t tick = 0;                         // the next layer tick this thread reads
        std::vector<void *> buf;
        const int W = 8;
        for (int i = 0; i < W; ++i) {
            buf.push_back(_aligned_malloc((size_t) (64u << 20) + 8192, 4096));
        }
        while (!stop.load()) {
            const int64_t compute = tick_compute.load();
            if (!enabled.load() || tick > compute + lead + 1) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait_for(lk, std::chrono::milliseconds(20));
                if (!enabled.load()) {
                    tick = std::max<int64_t>(tick, tick_compute.load() + 1);
                }
                continue;
            }
            const int il = (int) (tick % n_layer);
            std::vector<llama_expert_source::request> reqs;
            for (const ext & e : layer_ext[(size_t) il]) {
                for (uint64_t o = 0; o < e.len; o += (64u << 20)) {
                    llama_expert_source::request r;
                    r.file = e.file; r.offset = e.off + o; r.length = std::min<uint64_t>(64u << 20, e.len - o);
                    r.dst_cap = llama_expert_source::aligned_len(r.offset, r.length);
                    reqs.push_back(r);
                }
            }
            for (size_t i = 0; i < reqs.size(); i += W) {
                const size_t n = std::min<size_t>(W, reqs.size() - i);
                for (size_t k = 0; k < n; ++k) {
                    reqs[i + k].dst = buf[k];
                }
                std::string err;
                if (!src.read(reqs.data() + i, n, err)) {
                    fprintf(stderr, "prefetch failed: %s\n", err.c_str());
                    stop.store(true);
                    break;
                }
                for (size_t k = 0; k < n; ++k) {
                    bytes.fetch_add(reqs[i + k].length);
                }
            }
            tick++;
        }
        for (void * p : buf) {
            _aligned_free(p);
        }
    }
};

static bank_prefetch * g_pf = nullptr;

// Per-layer wall clock of the router callbacks (data phase): the time between two ffn_moe_topk outputs is the time of one layer (attention + experts of the previous one).
static std::vector<std::pair<int, double>> g_layer_times;
static bool g_layer_times_on = false;
static std::chrono::steady_clock::time_point g_lt_t0;

struct trace_state {
    int n_layer = 0;
    int n_used  = 0;
    int max_tok = 0;
    int tok_base = 0;                  // sequence index of the first token of the batch being evaluated
    std::vector<int16_t> data;         // [tok][layer][used]
    std::vector<int32_t> row;
    int n_cb = 0;
};

static bool route_cb(struct ggml_tensor * t, bool ask, void * ud) {
    if (strncmp(t->name, "ffn_moe_topk-", 13) != 0) {
        return ask ? false : true;
    }
    if (ask) {
        return true;
    }
    auto * s = (trace_state *) ud;
    const int il = atoi(t->name + 13);
    if (g_pf != nullptr) {
        g_pf->note(il);
    }
    if (g_layer_times_on) {
        g_layer_times.push_back({ il, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g_lt_t0).count() });
    }
    if (il < 0 || il >= s->n_layer || t->type != GGML_TYPE_I32) {
        return true;
    }
    const int64_t nu = t->ne[0];
    const int64_t nt = t->ne[1];
    if (s->n_used == 0) {
        s->n_used = (int) nu;
        s->data.assign((size_t) s->max_tok * s->n_layer * s->n_used, (int16_t) -1);
    }
    if (nu != s->n_used) {
        return true;
    }
    s->row.resize((size_t) nu);
    for (int64_t j = 0; j < nt; ++j) {
        const int tok = s->tok_base + (int) j;
        if (tok >= s->max_tok) {
            break;
        }
        // argsort_top_k returns a strided view of the full argsort: read row by row with the tensor's own stride
        ggml_backend_tensor_get(t, s->row.data(), (size_t) j * t->nb[1], (size_t) nu * sizeof(int32_t));
        int16_t * dst = &s->data[((size_t) tok * s->n_layer + il) * s->n_used];
        for (int64_t k = 0; k < nu; ++k) {
            dst[k] = (int16_t) s->row[(size_t) k];
        }
    }
    s->n_cb++;
    return true;
}

static void set_tokens(llama_batch_ext * b, const llama_token * tok, int n, llama_pos p0, bool logits_last) {
    llama_batch_ext_clear(b);
    for (int i = 0; i < n; ++i) {
        const int idx = llama_batch_ext_add_token(b, 0, tok[i]);
        const llama_pos pos = p0 + i;
        llama_batch_ext_set_pos(b, idx, &pos);
    }
    if (logits_last) {
        llama_batch_ext_set_output_logits(b, n - 1, true);
    }
}

struct prompt_block {
    std::string name;
    int n_predict = 0;
    std::string text;
};

static std::vector<prompt_block> read_prompts(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<prompt_block> out;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.rfind("@@ ", 0) == 0) {
            std::istringstream is(line.substr(3));
            prompt_block b;
            is >> b.name >> b.n_predict;
            out.push_back(b);
        } else if (!out.empty()) {
            out.back().text += line;
            out.back().text += "\n";
        }
    }
    for (auto & b : out) {
        while (!b.text.empty() && b.text.back() == '\n') {
            b.text.pop_back();
        }
    }
    return out;
}

static std::string json_escape(const std::string & s) {
    std::string o;
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char) c; }
        else if (c == '\n') { o += "\\n"; }
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
        else { o += (char) c; }
    }
    return o;
}

int main(int argc, char ** argv) {
    std::string model_path, prompts_path, out_dir = ".";
    int n_threads = 16, ngl = 0, n_batch = 512;
    float temp = 0.8f;
    uint32_t seed = 1234;
    bool greedy = false;
    int prefetch_lead = 0;     // --prefetch-lead N: read the banks of the next N layers into the file cache during prefill ubatches
    int prefetch_min = 256;    // ... only for prefill batches of at least this many tokens
    int n_ubatch = 0;           // --ub N: the context's ubatch (default: -b)
    int lm_prefill = 0;         // --lm-prefill: the layer-major prefill pass (T-DV-06)
    int lm_ubatch = 2048, lm_segment = 16384, lm_min = 1024, lm_slots = 2;
    bool layer_times = false;   // --layer-times: print the seconds between router callbacks (one value per layer) of every prefill sweep
    bool no_trace = false;     // no cb_eval: the library installs its own debug callbacks (LLAMA_MOE_HYBRID_ROUTE_CHECK, LLAMA_DEBUG_LAYER_HASH)
    int outputs_max = -1;     // --outputs-max N: cparams.n_outputs_max (the server sets 1)
    int min_ctx = 0;          // --ctx N: a context of at least N tokens (the server uses 8192; the default here is the prompt plus the prediction)
    int fa_on = 0;            // --fa-on: flash attention ENABLED instead of auto (crowded mode: the stock fit puts FA on the CPU when the layer weights are host-resident)
    bool cpu_layers = false;  // --cpu-layers: every blk.* tensor in host memory (the V4.1 crowded mode of the pass streams whole layers), the statics follow -ngl
    bool cmoe = false;        // keep every routed-expert bank in host memory (stock -cmoe), the rest follows -ngl
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "-m") model_path = next();
        else if (a == "-p") prompts_path = next();
        else if (a == "-o") out_dir = next();
        else if (a == "-t") n_threads = atoi(next().c_str());
        else if (a == "-ngl") ngl = atoi(next().c_str());
        else if (a == "-b") n_batch = atoi(next().c_str());
        else if (a == "--temp") temp = (float) atof(next().c_str());
        else if (a == "--seed") seed = (uint32_t) atoi(next().c_str());
        else if (a == "--greedy") greedy = true;
        else if (a == "--cmoe") cmoe = true;
        else if (a == "--cpu-layers") cpu_layers = true;
        else if (a == "--fa-on") fa_on = 1;
        else if (a == "--ctx") min_ctx = atoi(next().c_str());
        else if (a == "--outputs-max") outputs_max = atoi(next().c_str());
        else if (a == "--no-trace") no_trace = true;
        else if (a == "--layer-times") layer_times = true;
        else if (a == "--ub") n_ubatch = atoi(next().c_str());
        else if (a == "--lm-prefill") lm_prefill = 1;
        else if (a == "--lm-ubatch") lm_ubatch = atoi(next().c_str());
        else if (a == "--lm-segment") lm_segment = atoi(next().c_str());
        else if (a == "--lm-min") lm_min = atoi(next().c_str());
        else if (a == "--lm-slots") lm_slots = atoi(next().c_str());
        else if (a == "--prefetch-lead") prefetch_lead = atoi(next().c_str());
        else if (a == "--prefetch-min") prefetch_min = atoi(next().c_str());
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (model_path.empty() || prompts_path.empty()) {
        fprintf(stderr, "usage: route-trace -m model.gguf -p prompts.txt [-o outdir] [-t threads] [-ngl n] [-b batch] [--temp t] [--seed s] [--greedy] [--cmoe] [--cpu-layers] [--fa-on] [--no-trace] [--layer-times] [--ub N] [--lm-prefill [--lm-ubatch N] [--lm-segment N] [--lm-min N] [--lm-slots N]] [--prefetch-lead N] [--prefetch-min T]\n");
        return 2;
    }
    auto prompts = read_prompts(prompts_path);
    if (prompts.empty()) {
        fprintf(stderr, "no prompts in %s\n", prompts_path.c_str());
        return 2;
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model_tensor_buft_override cmoe_ov[2] = { { "\\.ffn_(up|down|gate)_exps", nullptr }, { nullptr, nullptr } };
    if (cpu_layers) {
        cmoe_ov[0].pattern = "^blk\\.";
        cmoe = true;
    }
    if (cmoe) {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        cmoe_ov[0].buft = cpu_dev ? ggml_backend_dev_buffer_type(cpu_dev) : nullptr;
        if (cmoe_ov[0].buft == nullptr) {
            fprintf(stderr, "no CPU buffer type for --cmoe\n");
            return 1;
        }
        mp.tensor_buft_overrides = cmoe_ov;
    }
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "load failed\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    char arch[64] = {0}, buf[64] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
    int n_layer = 0, n_expert = 0, n_used_meta = 0;
    llama_model_meta_val_str(model, (std::string(arch) + ".block_count").c_str(), buf, sizeof(buf));      n_layer = atoi(buf);
    llama_model_meta_val_str(model, (std::string(arch) + ".expert_count").c_str(), buf, sizeof(buf));     n_expert = atoi(buf);
    llama_model_meta_val_str(model, (std::string(arch) + ".expert_used_count").c_str(), buf, sizeof(buf)); n_used_meta = atoi(buf);
    fprintf(stderr, "arch %s layers %d experts %d used %d\n", arch, n_layer, n_expert, n_used_meta);
    bank_prefetch pf;
    if (prefetch_lead > 0) {
        // the shards of the model: ...-00001-of-0000N.gguf
        std::vector<std::string> shards;
        const size_t pos = model_path.find("-00001-of-");
        if (pos == std::string::npos) { shards.push_back(model_path); }
        else {
            const int ns = atoi(model_path.c_str() + pos + 10);
            for (int i = 1; i <= ns; ++i) { char b[32]; snprintf(b, sizeof(b), "-%05d-of-", i); shards.push_back(model_path.substr(0, pos) + b + model_path.substr(pos + 10)); }
        }
        pf.n_layer = n_layer;
        pf.layer_ext.assign((size_t) n_layer, {});
        for (size_t s = 0; s < shards.size(); ++s) {
            gguf_init_params gp = { true, nullptr };
            gguf_context * g = gguf_init_from_file(shards[s].c_str(), gp);
            if (!g) { fprintf(stderr, "prefetch: cannot read %s\n", shards[s].c_str()); return 1; }
            const size_t data0 = gguf_get_data_offset(g);
            for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
                const std::string nm = gguf_get_tensor_name(g, i);
                int il = -1;
                const size_t ep = nm.find("_exps.weight");
                if (ep != std::string::npos && ep + 12 == nm.size() && sscanf(nm.c_str(), "blk.%d.", &il) == 1 && il >= 0 && il < n_layer) {
                    pf.layer_ext[(size_t) il].push_back({ (int) s, (uint64_t) (data0 + gguf_get_tensor_offset(g, i)), (uint64_t) gguf_get_tensor_size(g, i) });
                }
            }
            gguf_free(g);
        }
        llama_expert_source::config sc; sc.n_readers = 4; sc.direct = false;
        std::string perr;
        if (!pf.src.open(shards, sc, perr)) { fprintf(stderr, "prefetch: %s\n", perr.c_str()); return 1; }
        pf.lead = prefetch_lead;
        g_pf = &pf;
        pf.th = std::thread([&] { pf.run(); });
        fprintf(stderr, "prefetch: %d layers ahead, prefill batches of %d tokens or more\n", prefetch_lead, prefetch_min);
    }

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        const auto & pb = prompts[pi];
        const int n_prompt = -llama_tokenize(vocab, pb.text.c_str(), (int32_t) pb.text.size(), nullptr, 0, true, true);
        std::vector<llama_token> toks(n_prompt);
        if (llama_tokenize(vocab, pb.text.c_str(), (int32_t) pb.text.size(), toks.data(), (int32_t) toks.size(), true, true) < 0) {
            fprintf(stderr, "tokenize failed for %s\n", pb.name.c_str());
            return 1;
        }

        trace_state st;
        st.n_layer = n_layer;
        st.max_tok = n_prompt + pb.n_predict;

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = (uint32_t) std::max<int>(n_prompt + pb.n_predict + 16, min_ctx);
        cp.n_batch = (uint32_t) n_batch;
        cp.n_ubatch = (uint32_t) (n_ubatch > 0 ? n_ubatch : n_batch);
        cp.n_threads = n_threads;
        cp.n_threads_batch = n_threads;
        cp.no_perf = true;
        if (outputs_max >= 0) cp.n_outputs_max = (uint32_t) outputs_max;
        if (fa_on) cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.cb_eval = no_trace ? nullptr : route_cb;
        cp.cb_eval_user_data = no_trace ? nullptr : &st;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            fprintf(stderr, "context failed\n");
            return 1;
        }
        if (lm_prefill) {
            llama_lm_prefill_params lp = llama_lm_prefill_default_params();
            lp.n_slots    = lm_slots;
            lp.ubatch     = lm_ubatch;
            lp.segment    = lm_segment;
            lp.min_tokens = lm_min;
            char lerr[1024] = {0};
            if (!llama_lm_prefill_enable(ctx, &lp, lerr, sizeof(lerr))) {
                fprintf(stderr, "lm-prefill: not enabled: %s\n", lerr);
                return 1;
            }
            fprintf(stderr, "lm-prefill: enabled (chunks %d, segments %d, from %d tokens, %d slots)\n", lm_ubatch, lm_segment, lm_min, lm_slots);
        }

        auto sp = llama_sampler_chain_default_params();
        sp.no_perf = true;
        llama_sampler * smpl = llama_sampler_chain_init(sp);
        if (greedy) {
            llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
        } else {
            llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
            llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.95f, 1));
            llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
            llama_sampler_chain_add(smpl, llama_sampler_init_dist(seed + (uint32_t) pi));
        }

        llama_batch_ext * batch = llama_batch_ext_init(ctx);
        using clk = std::chrono::steady_clock;
        auto ms_since = [](clk::time_point t0) { return std::chrono::duration<double, std::milli>(clk::now() - t0).count(); };

        // prefill in chunks of n_batch
        if (g_pf != nullptr && n_prompt >= prefetch_min) { g_pf->enabled.store(true); }
        const auto t_pp = clk::now();
        g_lt_t0 = t_pp; g_layer_times.clear(); g_layer_times_on = layer_times;
        int done = 0;
        bool ok = true;
        while (done < n_prompt) {
            const int n = std::min(n_batch, n_prompt - done);
            set_tokens(batch, toks.data() + done, n, done, done + n == n_prompt);
            st.tok_base = done;
            if (g_pf != nullptr && g_pf->enabled.load()) { g_pf->begin_sweeps(); }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
                fprintf(stderr, "prefill failed\n");
                ok = false;
                break;
            }
            done += n;
        }
        const double pp_ms = ms_since(t_pp);
        if (g_layer_times_on) {
            g_layer_times_on = false;
            // one line per sweep: "il:seconds-since-previous-callback"
            int sweep = 0;
            size_t first = 0;
            std::string line;
            for (size_t i = 0; i < g_layer_times.size(); ++i) {
                if (i > 0 && g_layer_times[i].first <= g_layer_times[i - 1].first) {
                    fprintf(stderr, "[layer-times] sweep %d (first callback at %.1f s): %s\n", sweep++, g_layer_times[first].second / 1000, line.c_str());
                    line.clear();
                    first = i;
                }
                char b[48];
                snprintf(b, sizeof(b), "%d:%.2f ", g_layer_times[i].first, (g_layer_times[i].second - (i ? g_layer_times[i - 1].second : 0.0)) / 1000);
                line += b;
            }
            fprintf(stderr, "[layer-times] sweep %d: %s\n", sweep, line.c_str());
        }
        if (g_pf != nullptr) { g_pf->enabled.store(false); fprintf(stderr, "[%s] prefetch read %.1f GB during the prefill\n", pb.name.c_str(), (double) g_pf->bytes.load()/1e9); }
        fprintf(stderr, "[%s] prefill %d tokens in %.1f s (%.1f tok/s)%s\n", pb.name.c_str(), n_prompt, pp_ms / 1000, n_prompt / (pp_ms / 1000),
                lm_prefill ? (llama_lm_prefill_n_pass(ctx) > 0 ? " [layer-major pass]" : " [lm-prefill DECLINED: ordinary path]") : "");
        if (ok) {
            // the first generated token's distribution: top 5 by log-probability (the equality check of DV-2 compares these between arms)
            const float * lg = llama_get_logits_ith(ctx, -1);
            const int nv = llama_vocab_n_tokens(vocab);
            if (lg != nullptr) {
                double mx = -1e30;
                for (int i = 0; i < nv; ++i) mx = std::max(mx, (double) lg[i]);
                double se = 0.0;
                for (int i = 0; i < nv; ++i) se += std::exp((double) lg[i] - mx);
                const double lse = mx + std::log(se);
                std::vector<int> top;
                for (int i = 0; i < nv; ++i) {
                    top.push_back(i);
                    std::sort(top.begin(), top.end(), [&](int a, int b) { return lg[a] > lg[b]; });
                    if (top.size() > 5) top.pop_back();
                }
                fprintf(stderr, "[%s] first-token top5:", pb.name.c_str());
                for (int id : top) fprintf(stderr, " %d:%.5f", id, (double) lg[id] - lse);
                fprintf(stderr, "\n");
            }
        }

        std::vector<double> step_ms;
        std::vector<llama_token> gen;
        std::string text;
        for (int i = 0; ok && i < pb.n_predict; ++i) {
            llama_token id = llama_sampler_sample(smpl, ctx, -1);
            if (llama_vocab_is_eog(vocab, id)) {
                break;
            }
            gen.push_back(id);
            char piece[256];
            int np = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
            if (np > 0) {
                text.append(piece, (size_t) np);
            }
            const int pos = n_prompt + i;
            if (pos >= st.max_tok) {
                break;
            }
            set_tokens(batch, &id, 1, pos, true);
            st.tok_base = pos;
            const auto t0 = clk::now();
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
                fprintf(stderr, "decode failed\n");
                break;
            }
            // the step's whole time: a hybrid decode returns once the graph is queued (the GPU then waits on the host leg), so without this the step measured only the launch
            llama_synchronize(ctx);
            step_ms.push_back(ms_since(t0));
            if ((i + 1) % 16 == 0) {
                double s = 0;
                for (size_t k = step_ms.size() - 16; k < step_ms.size(); ++k) s += step_ms[k];
                fprintf(stderr, "[%s] gen %d/%d  last16 %.0f ms/token\n", pb.name.c_str(), i + 1, pb.n_predict, s / 16);
            }
        }

        const int n_rec = n_prompt + (int) step_ms.size();
        const std::string base = out_dir + "/trace-" + pb.name;
        {
            std::ofstream f(base + ".bin", std::ios::binary);
            f.write((const char *) st.data.data(), (std::streamsize) ((size_t) n_rec * n_layer * st.n_used * sizeof(int16_t)));
        }
        {
            std::ofstream f(base + ".json");
            f << "{\"name\":\"" << pb.name << "\",\"arch\":\"" << arch << "\",\"n_prompt\":" << n_prompt
              << ",\"n_gen\":" << step_ms.size() << ",\"n_layer\":" << n_layer << ",\"n_used\":" << st.n_used
              << ",\"n_expert\":" << n_expert << ",\"prefill_ms\":" << pp_ms << ",\"step_ms\":[";
            for (size_t k = 0; k < step_ms.size(); ++k) f << (k ? "," : "") << step_ms[k];
            f << "],\"prompt_tokens\":[";
            for (size_t k = 0; k < toks.size(); ++k) f << (k ? "," : "") << toks[k];
            f << "],\"gen_tokens\":[";
            for (size_t k = 0; k < gen.size(); ++k) f << (k ? "," : "") << gen[k];
            f << "],\"text\":\"" << json_escape(text.substr(0, 4000)) << "\"}\n";
        }
        fprintf(stderr, "[%s] wrote %s.bin (%d tokens recorded, %d callbacks)\n", pb.name.c_str(), base.c_str(), n_rec, st.n_cb);

        llama_batch_ext_free(batch);
        llama_sampler_free(smpl);
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
