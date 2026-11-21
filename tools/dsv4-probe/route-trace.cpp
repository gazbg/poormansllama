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
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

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
    bool no_trace = false;     // no cb_eval: the library installs its own debug callbacks (LLAMA_MOE_HYBRID_ROUTE_CHECK, LLAMA_DEBUG_LAYER_HASH)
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
        else if (a == "--no-trace") no_trace = true;
        else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (model_path.empty() || prompts_path.empty()) {
        fprintf(stderr, "usage: route-trace -m model.gguf -p prompts.txt [-o outdir] [-t threads] [-ngl n] [-b batch] [--temp t] [--seed s] [--greedy] [--cmoe] [--no-trace]\n");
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
        cp.n_ctx = (uint32_t) (n_prompt + pb.n_predict + 16);
        cp.n_batch = (uint32_t) n_batch;
        cp.n_ubatch = (uint32_t) n_batch;
        cp.n_threads = n_threads;
        cp.n_threads_batch = n_threads;
        cp.no_perf = true;
        cp.cb_eval = no_trace ? nullptr : route_cb;
        cp.cb_eval_user_data = no_trace ? nullptr : &st;
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            fprintf(stderr, "context failed\n");
            return 1;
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
        const auto t_pp = clk::now();
        int done = 0;
        bool ok = true;
        while (done < n_prompt) {
            const int n = std::min(n_batch, n_prompt - done);
            set_tokens(batch, toks.data() + done, n, done, done + n == n_prompt);
            st.tok_base = done;
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
                fprintf(stderr, "prefill failed\n");
                ok = false;
                break;
            }
            done += n;
        }
        const double pp_ms = ms_since(t_pp);
        fprintf(stderr, "[%s] prefill %d tokens in %.1f s (%.1f tok/s)\n", pb.name.c_str(), n_prompt, pp_ms / 1000, n_prompt / (pp_ms / 1000));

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
