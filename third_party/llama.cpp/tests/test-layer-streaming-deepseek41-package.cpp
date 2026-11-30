// T-DV-02: host-only unit test for the DeepSeek V4.1 (deepseek41) layer-residency adapters.
//
// Part A (always runs, no CUDA, no model): fake llama_layer structs filled with tiny no_alloc ggml tensors check the two packages of
// docs/plans/deepseek-v41-support-plan.md P1 - member order, which members are optional, the refusals (a missing bank, a missing required
// weight), the descriptor validation, and the registration of the adapter for the architecture.
//
// Part B (only when DSV41_GGUF names shard 1 of a real file; run it with CUDA_VISIBLE_DEVICES=-1 so no device is touched): loads the model
// with no_alloc (metadata only, no tensor data is read) and proves, for every layer, that
//   - the bank packages together hold exactly the routed-expert bytes of the file,
//   - the full-layer packages together name exactly the blk.* tensors of the file (none missing, none twice),
// i.e. no per-layer weight of V4.1 is outside both policies, and the Engram table, the embedding and the output head are the only statics.
#include "../src/llama-layer-streaming.h"
#include "../src/llama-model.h"

#include "gguf.h"
#include "ggml.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

static int failures = 0;

#define CHECK(cond, ...) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); failures++; } } while (0)

static ggml_context * g_ctx = nullptr;

static ggml_tensor * fake(const char * name, int64_t n = 4) {
    ggml_tensor * t = ggml_new_tensor_1d(g_ctx, GGML_TYPE_F32, n);
    ggml_set_name(t, name);
    return t;
}

// a V4.1 layer with the members every layer has; the caller adds the optional ones
static llama_layer make_layer(bool banks = true) {
    llama_layer l;
    l.attn_norm        = fake("attn_norm");
    l.attn_sinks       = fake("attn_sinks");
    l.wq_a             = fake("wq_a");
    l.attn_q_a_norm    = fake("attn_q_a_norm");
    l.wq_b             = fake("wq_b");
    l.wkv              = fake("wkv");
    l.attn_kv_norm     = fake("attn_kv_norm");
    l.wo_a             = fake("wo_a");
    l.wo_b             = fake("wo_b");
    l.hc_attn_fn       = fake("hc_attn_fn");
    l.hc_attn_base     = fake("hc_attn_base");
    l.hc_attn_scale    = fake("hc_attn_scale");
    l.hc_ffn_fn        = fake("hc_ffn_fn");
    l.hc_ffn_base      = fake("hc_ffn_base");
    l.hc_ffn_scale     = fake("hc_ffn_scale");
    l.ffn_gate_inp     = fake("ffn_gate_inp");
    l.ffn_exp_probs_b  = fake("ffn_exp_probs_b");
    l.ffn_norm         = fake("ffn_norm");
    l.ffn_gate_shexp   = fake("ffn_gate_shexp");
    l.ffn_up_shexp     = fake("ffn_up_shexp");
    l.ffn_down_shexp   = fake("ffn_down_shexp");
    if (banks) {
        l.ffn_gate_exps = fake("ffn_gate_exps", 8);
        l.ffn_up_exps   = fake("ffn_up_exps", 8);
        l.ffn_down_exps = fake("ffn_down_exps", 8);
    }
    return l;
}

static void add_compressor_and_indexer(llama_layer & l) {
    l.attn_comp_wkv    = fake("attn_comp_wkv");
    l.attn_comp_norm   = fake("attn_comp_norm");
    l.attn_comp_wgate  = fake("attn_comp_wgate");
    l.indexer_attn_k   = fake("indexer_attn_k");
    l.indexer_k_norm   = fake("indexer_k_norm");
    l.indexer_attn_q_b = fake("indexer_attn_q_b");
    l.indexer_proj     = fake("indexer_proj");
}

static void add_engram(llama_layer & l) {
    l.engram_kv   = fake("engram_kv");
    l.engram_gate = fake("engram_gate");
}

static std::set<const ggml_tensor *> src_set(const llama_ls_package & p) {
    std::set<const ggml_tensor *> s;
    for (const auto & m : p.members) {
        s.insert(m.src);
    }
    return s;
}

static void part_a() {
    const llama_ls_adapter * bank = llama_ls_deepseek41_adapter();
    const llama_ls_adapter * full = llama_ls_deepseek41_full_adapter();
    CHECK(bank != nullptr && full != nullptr, "adapter getters return null");
    if (bank == nullptr || full == nullptr) {
        return;
    }
    CHECK(strcmp(bank->name, "deepseek41") == 0 && strcmp(bank->policy, "moe-expert-bank") == 0 && bank->merge_resident, "bank adapter identity");
    CHECK(strcmp(full->name, "deepseek41-full") == 0 && strcmp(full->policy, "full-layer") == 0 && !full->merge_resident, "full adapter identity");
    CHECK(bank->package != nullptr && full->package != nullptr && bank->mtp_package == nullptr && full->mtp_package == nullptr, "package fns / no MTP package");

    std::string reason;
    const llama_ls_adapter * sel = llama_ls_select_adapter(LLM_ARCH_DEEPSEEK41, reason);
    CHECK(sel == bank, "select_adapter(DEEPSEEK41) must return the bank adapter, got %s", sel ? sel->name : "null");
    CHECK(llama_ls_select_adapter(LLM_ARCH_DEEPSEEK4, reason) == nullptr, "deepseek4 (V4 Flash) must stay unsupported");

    std::string err;

    // a plain layer: 3 banks, 21 required weights
    {
        llama_layer l = make_layer();
        llama_ls_package pb, pf;
        CHECK(bank->package(nullptr, 5, l, pb, err), "bank package refused: %s", err.c_str());
        CHECK(pb.members.size() == 3, "bank package has %zu members", pb.members.size());
        if (pb.members.size() == 3) {
            CHECK(pb.members[0].src == l.ffn_gate_exps && pb.members[1].src == l.ffn_up_exps && pb.members[2].src == l.ffn_down_exps, "bank member order gate/up/down");
            CHECK(pb.members[0].dst_base == &llama_layer::ffn_gate_exps && pb.members[2].dst_base == &llama_layer::ffn_down_exps, "bank destinations");
        }
        CHECK(strcmp(pb.cls, "moe-expert-bank") == 0 && strcmp(pb.policy, "moe-expert-bank") == 0 && pb.excludes_static && pb.excludes_state, "bank flags");
        CHECK(llama_ls_validate_package(pb, err, true), "bank descriptor invalid: %s", err.c_str());

        CHECK(full->package(nullptr, 5, l, pf, err), "full package refused: %s", err.c_str());
        CHECK(pf.members.size() == 24, "plain full package has %zu members, expected 24", pf.members.size());
        CHECK(strcmp(pf.cls, "full-layer") == 0 && strcmp(pf.policy, "full-layer") == 0 && pf.excludes_static && pf.excludes_state, "full flags");
        CHECK(llama_ls_validate_package(pf, err, true), "full descriptor invalid: %s", err.c_str());
        // the first three members of the full package are the banks, in the same order as the bank package
        if (pf.members.size() >= 3 && pb.members.size() == 3) {
            CHECK(pf.members[0].src == pb.members[0].src && pf.members[1].src == pb.members[1].src && pf.members[2].src == pb.members[2].src, "full package starts with the banks");
        }
    }

    // the owner of a compressor and an indexer (+7), an Engram layer (+2), both
    {
        llama_layer l = make_layer();
        add_compressor_and_indexer(l);
        llama_ls_package pf;
        CHECK(full->package(nullptr, 2, l, pf, err) && pf.members.size() == 31, "owner layer: %zu members, expected 31 (%s)", pf.members.size(), err.c_str());
        CHECK(llama_ls_validate_package(pf, err, true), "owner descriptor invalid: %s", err.c_str());
        add_engram(l);
        llama_ls_package pe;
        CHECK(full->package(nullptr, 1, l, pe, err) && pe.members.size() == 33, "owner+engram layer: %zu members, expected 33 (%s)", pe.members.size(), err.c_str());
        CHECK(llama_ls_validate_package(pe, err, true), "engram descriptor invalid: %s", err.c_str());
        // the bank package does not change with the optional members
        llama_ls_package pb;
        CHECK(bank->package(nullptr, 1, l, pb, err) && pb.members.size() == 3, "bank package of an owner layer");
        // the vision bias is optional and joins the package when present
        l.ffn_exp_probs_b_vl = fake("ffn_exp_probs_b_vl");
        llama_ls_package pv;
        CHECK(full->package(nullptr, 1, l, pv, err) && pv.members.size() == 34, "vision bias joins the package: %zu", pv.members.size());
    }

    // every member of the full package is distinct and no tensor is listed twice
    {
        llama_layer l = make_layer();
        add_compressor_and_indexer(l);
        add_engram(l);
        llama_ls_package pf;
        full->package(nullptr, 1, l, pf, err);
        CHECK(src_set(pf).size() == pf.members.size(), "a source tensor is listed twice");
    }

    // refusals: no partial package, the descriptor is empty after a refusal
    {
        llama_layer l = make_layer(false);
        llama_ls_package p;
        CHECK(!bank->package(nullptr, 7, l, p, err) && p.members.empty() && err.find("layer 7") != std::string::npos, "bank package without banks must refuse and name the layer (%s)", err.c_str());
        l.ffn_gate_exps = fake("ffn_gate_exps", 8);
        l.ffn_up_exps   = fake("ffn_up_exps", 8);
        CHECK(!bank->package(nullptr, 8, l, p, err) && p.members.empty(), "two of three banks must refuse");
        CHECK(!full->package(nullptr, 8, l, p, err) && p.members.empty(), "full package with two of three banks must refuse");
    }
    {
        llama_layer l = make_layer();
        l.hc_ffn_fn = nullptr;
        llama_ls_package pb, pf;
        CHECK(bank->package(nullptr, 9, l, pb, err), "the bank package does not depend on the dense weights");
        CHECK(!full->package(nullptr, 9, l, pf, err) && pf.members.empty() && err.find("required") != std::string::npos, "full package without a required weight must refuse (%s)", err.c_str());
    }

    // a zero-byte tensor counts as absent
    {
        llama_layer l = make_layer();
        l.ffn_up_exps = ggml_new_tensor_1d(g_ctx, GGML_TYPE_F32, 0);
        llama_ls_package p;
        CHECK(!bank->package(nullptr, 3, l, p, err), "a zero-byte bank must refuse");
    }
}

// ---------------------------------------------------------------------------
// part B: a real file

static std::vector<std::string> shard_paths(const std::string & first) {
    std::vector<std::string> out;
    const std::string tag = "-00001-of-";
    const size_t pos = first.find(tag);
    if (pos == std::string::npos) {
        out.push_back(first);
        return out;
    }
    const std::string head = first.substr(0, pos + 1);
    const std::string rest = first.substr(pos + tag.size());           // "00005.gguf"
    const int n = atoi(rest.c_str());
    for (int i = 1; i <= n; ++i) {
        char mid[32];
        snprintf(mid, sizeof(mid), "%05d-of-", i);
        out.push_back(head + mid + rest);
    }
    return out;
}

static void part_b(const char * path) {
    fprintf(stderr, "part B: %s\n", path);
    std::map<std::string, size_t> names;      // blk.* tensor -> bytes
    size_t bank_bytes = 0;
    for (const std::string & shard : shard_paths(path)) {
        gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        gguf_context * g = gguf_init_from_file(shard.c_str(), gp);
        CHECK(g != nullptr, "cannot read shard %s", shard.c_str());
        if (g == nullptr) {
            return;
        }
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
            const std::string n = gguf_get_tensor_name(g, i);
            if (n.compare(0, 4, "blk.") != 0) {
                continue;
            }
            names[n] = gguf_get_tensor_size(g, i);
            if (n.find("_exps.weight") != std::string::npos) {
                bank_bytes += gguf_get_tensor_size(g, i);
            }
        }
        gguf_free(g);
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.no_alloc     = true;
    mp.load_mode    = LLAMA_LOAD_MODE_NONE;   // the mmap path asserts !no_alloc
    llama_model * model = llama_model_load_from_file(path, mp);
    CHECK(model != nullptr, "model load (no_alloc) failed");
    if (model == nullptr) {
        return;
    }
    const llama_ls_adapter * bank = llama_ls_deepseek41_adapter();
    const llama_ls_adapter * full = llama_ls_deepseek41_full_adapter();

    size_t got_bank = 0, got_full = 0, largest_bank = 0, largest_full = 0;
    std::multiset<std::string> full_names;
    const int n_layer = (int) llama_model_n_layer(model);
    for (int il = 0; il < n_layer; ++il) {
        llama_ls_package pb, pf;
        std::string err;
        CHECK(bank->package(model, il, model->layers[il], pb, err), "layer %d bank: %s", il, err.c_str());
        CHECK(full->package(model, il, model->layers[il], pf, err), "layer %d full: %s", il, err.c_str());
        CHECK(llama_ls_validate_package(pb, err, true) && llama_ls_validate_package(pf, err, true), "layer %d descriptor: %s", il, err.c_str());
        size_t lb = 0, lf = 0;
        for (const auto & m : pb.members) {
            lb += ggml_nbytes(m.src);
        }
        for (const auto & m : pf.members) {
            lf += ggml_nbytes(m.src);
            full_names.insert(ggml_get_name(m.src));
        }
        got_bank += lb;
        got_full += lf;
        largest_bank = lb > largest_bank ? lb : largest_bank;
        largest_full = lf > largest_full ? lf : largest_full;
    }
    CHECK(got_bank == bank_bytes, "bank packages hold %zu bytes, the file's routed-expert tensors %zu", got_bank, bank_bytes);

    size_t file_blk = 0;
    for (const auto & kv : names) {
        file_blk += kv.second;
    }
    CHECK(got_full == file_blk, "full packages hold %zu bytes, the file's blk.* tensors %zu", got_full, file_blk);
    for (const auto & kv : names) {
        CHECK(full_names.count(kv.first) == 1, "tensor %s is in %zu full packages (expected 1)", kv.first.c_str(), full_names.count(kv.first));
    }
    for (const auto & n : full_names) {
        CHECK(names.count(n) == 1, "full packages name %s, which is not a blk.* tensor of the file", n.c_str());
    }
    printf("part B: %d layers; routed-expert bytes %.3f GB (largest bank package %.3f GiB); full packages %.3f GB (largest %.3f GiB); %zu blk.* tensors, all assigned once\n",
           n_layer, got_bank / 1e9, largest_bank / 1073741824.0, got_full / 1e9, largest_full / 1073741824.0, names.size());
    llama_model_free(model);
    llama_backend_free();
}

int main() {
    ggml_init_params gp = { /*mem_size=*/1024 * 1024, /*mem_buffer=*/nullptr, /*no_alloc=*/true };
    g_ctx = ggml_init(gp);

    part_a();
    if (const char * p = getenv("DSV41_GGUF"); p != nullptr && *p != '\0') {
        part_b(p);
    } else {
        printf("part B skipped (set DSV41_GGUF to shard 1 of a deepseek41 file and CUDA_VISIBLE_DEVICES=-1 to run it)\n");
    }

    ggml_free(g_ctx);
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return 1;
    }
    printf("test-layer-streaming-deepseek41-package: ok\n");
    return 0;
}
