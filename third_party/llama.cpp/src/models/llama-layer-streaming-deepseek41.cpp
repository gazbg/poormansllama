// DeepSeek V4.1 Flash (deepseek41) adapters for the opt-in CUDA layer-major prefill (private research, gated by LLAMA_LAYER_STREAMING).
//
// Two policies over one member list (docs/plans/deepseek-v41-support-plan.md, P1):
//
//  - "moe-expert-bank" (the registered adapter, `deepseek41`, merge_resident): the package is the complete routed-expert bank of a layer (gate, up, down). Everything else of the layer
//    (attention, indexer and compressor weights, the HC mixes, the router and its selection bias, the shared expert, Engram weights, norms) stays resident on the device.
//  - "full-layer" (`deepseek41-full`, not merged): the package is the bank PLUS every other per-layer weight, so a crowded run can keep a single slot and nothing else of the layer resident.
//
// The per-layer weights of the compressor and the indexer exist only on the layers that own them (hparams.dsv41_kv_src[il] == il, hparams.dsv41_topk_src[il] == il), the Engram weights only on the
// Engram layers, and the second selection bias (`ffn_exp_probs_b_vl`) only in vision files; a member that is null on a layer is simply not part of that layer's package. A layer that lacks a REQUIRED member
// is a hard error before any copy submission, never a partial package. Layers that read another layer's compressed KV or top-k receive those as graph values (tensors), not as weights, so no package
// refers to a tensor of another layer.
//
// Nothing here knows how a layer is executed: the graph pieces and the pass are separate tasks (T-DV-03, T-DV-06).

#ifdef LLAMA_LAYER_STREAMING

#include "../llama-layer-streaming.h"

#include "llama-model.h"

namespace {

using layer_member = ggml_tensor * llama_layer::*;

// the three routed-expert banks, in the order every adapter of this tree copies them
const layer_member BANK_MEMBERS[] = {
    &llama_layer::ffn_gate_exps,
    &llama_layer::ffn_up_exps,
    &llama_layer::ffn_down_exps,
};

// weights every V4.1 layer has
const layer_member REQUIRED_MEMBERS[] = {
    &llama_layer::attn_norm,     &llama_layer::attn_sinks,
    &llama_layer::wq_a,          &llama_layer::attn_q_a_norm,   &llama_layer::wq_b,
    &llama_layer::wkv,           &llama_layer::attn_kv_norm,
    &llama_layer::wo_a,          &llama_layer::wo_b,
    &llama_layer::hc_attn_fn,    &llama_layer::hc_attn_base,    &llama_layer::hc_attn_scale,
    &llama_layer::hc_ffn_fn,     &llama_layer::hc_ffn_base,     &llama_layer::hc_ffn_scale,
    &llama_layer::ffn_gate_inp,  &llama_layer::ffn_exp_probs_b, &llama_layer::ffn_norm,
    &llama_layer::ffn_gate_shexp, &llama_layer::ffn_up_shexp,   &llama_layer::ffn_down_shexp,
};

// weights only some layers have (see the header comment)
const layer_member OPTIONAL_MEMBERS[] = {
    &llama_layer::attn_comp_wkv,    &llama_layer::attn_comp_norm,    &llama_layer::attn_comp_wgate,
    &llama_layer::indexer_attn_k,   &llama_layer::indexer_k_norm,
    &llama_layer::indexer_attn_q_b, &llama_layer::indexer_proj,
    &llama_layer::engram_kv,        &llama_layer::engram_gate,
    &llama_layer::ffn_exp_probs_b_vl,
};

bool present(const ggml_tensor * t) {
    return t != nullptr && ggml_nbytes(t) > 0;
}

bool add_banks(int il, const llama_layer & src, llama_ls_package & out, std::string & err) {
    for (layer_member m : BANK_MEMBERS) {
        if (!present(src.*m)) {
            err = "deepseek41: incomplete routed-expert bank in layer " + std::to_string(il);
            return false;
        }
        llama_ls_member e;
        e.src      = src.*m;
        e.dst_base = m;
        out.members.push_back(e);
    }
    return true;
}

bool deepseek41_bank_package(const llama_model * /*model*/, int il, const llama_layer & src,
                             llama_ls_package & out, std::string & err) {
    out.members.clear();
    if (!add_banks(il, src, out, err)) {
        out.members.clear();
        return false;
    }
    out.cls             = "moe-expert-bank";
    out.policy          = "moe-expert-bank";
    out.excludes_static = true;
    out.excludes_state  = true;
    return true;
}

bool deepseek41_full_package(const llama_model * /*model*/, int il, const llama_layer & src,
                             llama_ls_package & out, std::string & err) {
    out.members.clear();
    if (!add_banks(il, src, out, err)) {
        out.members.clear();
        return false;
    }
    for (layer_member m : REQUIRED_MEMBERS) {
        if (!present(src.*m)) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks a required weight (a partial full-layer package is refused)";
            out.members.clear();
            return false;
        }
        llama_ls_member e;
        e.src      = src.*m;
        e.dst_base = m;
        out.members.push_back(e);
    }
    for (layer_member m : OPTIONAL_MEMBERS) {
        if (!present(src.*m)) {
            continue;
        }
        llama_ls_member e;
        e.src      = src.*m;
        e.dst_base = m;
        out.members.push_back(e);
    }
    out.cls             = "full-layer";
    out.policy          = "full-layer";
    out.excludes_static = true;   // token embedding, output head and the Engram table are not members
    out.excludes_state  = true;
    return true;
}

// merge_resident: a slot bundle is the resident layer with ONLY the package members replaced by device slot tensors.
// causal_implicit stays false: V4.1's attention builds explicit window and compressed-KV masks (llm_graph_input_dsv4); the pass task decides per layer.
const llama_ls_adapter adapter_deepseek41 = {
    "deepseek41",
    "moe-expert-bank",
    /*merge_resident=*/true,
    /*causal_implicit=*/false,
    deepseek41_bank_package,
    nullptr,
};

const llama_ls_adapter adapter_deepseek41_full = {
    "deepseek41-full",
    "full-layer",
    /*merge_resident=*/false,
    /*causal_implicit=*/false,
    deepseek41_full_package,
    nullptr,
};

} // anonymous namespace

const llama_ls_adapter * llama_ls_deepseek41_adapter() {
    return &adapter_deepseek41;
}

const llama_ls_adapter * llama_ls_deepseek41_full_adapter() {
    return &adapter_deepseek41_full;
}

#endif // LLAMA_LAYER_STREAMING
