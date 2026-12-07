#pragma once

// The gate of the layer-major pass's Engram prefetch thread (src/llama-lm-prefill.cpp, plan docs/plans/dsv4-exclusive-expert-tiers-plan.md 11.11). Dependency-free so that a host test can
// prove its liveness without a GPU or a model (tests/test-layer-streaming-epf-gate.cpp).
//
// The thread issues the prefetch of unit u of Engram layer `il` only while the compute is close enough:
//   layer gate: the compute is within `gate` layers of `il` (gate < 0: no layer gate),
//   window:     u is less than `ahead` units past `started`, the unit the compute waits for (ahead <= 0: no window).
// gate < 0 and ahead <= 0 together are the old unbounded thread. The window is written as a difference so that no int sum overflows.
// ahead = 1 is just in time: only the unit the compute already waits on may be issued.
static inline bool llama_lm_epf_parked(int layer, int il, int gate, int u, int started, int ahead) {
    return (gate >= 0 && layer < il - gate) || (ahead > 0 && u - started >= ahead);
}
