#pragma once

struct ggml_tensor;

// T-POOL-04: the expert remap of a quantized expert bank that a layer-major pass bound to a window of the hybrid expert pool: the quantized MUL_MAT_ID kernels (mmvq, mmq) read expert e at
// expert offset remap[e] from the bank's data (its window unit, or the cache unit that holds it already). nullptr: no remap for this tensor.
const int32_t * ggml_cuda_expert_remap(const ggml_tensor * bank);

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, bool write_inverse, cudaStream_t stream);
