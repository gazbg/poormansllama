#!/usr/bin/env python3
"""DeepSeek-V4.1 probe: host-only coverage analysis for the just-in-time upload idea (plan docs/plans/dsv4-exclusive-expert-tiers-plan.md E9 / 12.33).

Question. Today a token's experts that are NOT in the VRAM expert cache are computed by the host leg (1.6-1.9 ms per missed expert, E3). The idea (E9, 'K' in the 12.32 value review) is to serve some of
those misses by uploading the expert from a PINNED host copy (0.60 ms per 8.6 MB expert over the link) and computing it on the GPU. It can only serve a miss whose expert is in the pinned set, so the
first number the idea needs is the COVERAGE: of the experts that miss the VRAM cache, what share is inside a pinned set of a given size?

Method (host-only, from recorded routing, no GPU, no model; same input and the same LRU as tools/dsv4-probe/route_replay.py). Per layer, a VRAM LRU of V slots and a pinned LRU of R experts that sees
EVERY access (a separate copy source = inclusive). coverage_incl(R) = (VRAM misses found in the pinned LRU) / (VRAM misses). The bound for a pinned tier that holds only what the VRAM cache evicted
(exclusive) is the LRU stack property: coverage_excl(R) = (hit(V+R) - hit(V)) / (1 - hit(V)). Both are scored on decode tokens >= --warm, per prompt and pooled (mean over prompts, weighted by tokens).
R is given in GiB and converted at --expert-mb per expert and the layer count of the trace (V4.1: 8.6 MB, 40 layers).

It does NOT answer whether the idea pays: that needs the token anatomy (the link carries 0.6 ms bulk copies next to the GPU's small mailbox transactions, G17c measured +125..177 us attention front and
+40..54 us result load per token for 24-32 extra promotions without a shorter token), the pinned-memory budget under load and the CPU cost of filling the pinned copy.
"""
import argparse
import glob
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("route_replay", os.path.join(HERE, "route_replay.py"))
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)


def stream(tr, il, toks):
    return [[x for x in tr.ids(t, il) if x >= 0] for t in toks]


def one_prompt(tr, skip, v_cap, r_caps, warm):
    """Counts over decode tokens >= warm: accesses, VRAM hits, per R: pinned hits among VRAM misses (inclusive), and LRU(V+R) hits (exclusive bound)."""
    toks = list(tr.decode_tokens())
    acc = hv = 0
    inc = {r: 0 for r in r_caps}
    exc = {r: 0 for r in r_caps}
    for il in range(skip, tr.L):
        s = stream(tr, il, toks)
        v = rr.LRU(v_cap)
        pin = {r: rr.LRU(r) for r in r_caps}
        big = {r: rr.LRU(v_cap + r) for r in r_caps}
        for i, row in enumerate(s):
            for e in row:
                in_v = v.access(e)
                in_p = {r: pin[r].access(e) for r in r_caps}
                in_b = {r: big[r].access(e) for r in r_caps}
                if i >= warm:
                    acc += 1
                    hv += in_v
                    if not in_v:
                        for r in r_caps:
                            inc[r] += in_p[r]
                    for r in r_caps:
                        exc[r] += in_b[r]
    return acc, hv, inc, exc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--skip-layers", type=int, default=0)
    ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--vram-slots", type=int, nargs="+", default=[35, 38])
    ap.add_argument("--gib", type=float, nargs="+", default=[8, 12, 16, 23, 32, 44])
    ap.add_argument("--expert-mb", type=float, default=8.6)
    ap.add_argument("--cpu-ms", type=float, default=1.6, help="host leg cost per missed expert (E3 low end)")
    ap.add_argument("--jit-ms", type=float, default=0.7, help="upload 0.60 ms + a little GPU compute per covered miss")
    ap.add_argument("--token-ms", type=float, default=160.0)
    a = ap.parse_args()

    traces = [rr.Trace(f[:-5]) for f in sorted(glob.glob(os.path.join(a.dir, "trace-*.json")))]
    traces = [t for t in traces if t.U > 0 and t.n_gen > a.warm + 8]
    L = traces[0].L
    print("traces:", ", ".join("%s(gen %d)" % (t.name, t.n_gen) for t in traces))
    print("model: %d layers, %d experts, top-%d; skip %d layers; warm %d; expert %.1f MB" % (L, traces[0].E, traces[0].U, a.skip_layers, a.warm, a.expert_mb))
    n_layers = L - a.skip_layers
    r_caps = [max(1, int(round(g * 1024**3 / (L * a.expert_mb * 1e6)))) for g in a.gib]
    for v_cap in a.vram_slots:
        tot_acc = tot_hv = 0
        tot_inc = {r: 0 for r in r_caps}
        tot_exc = {r: 0 for r in r_caps}
        per = []
        for tr in traces:
            acc, hv, inc, exc = one_prompt(tr, a.skip_layers, v_cap, r_caps, a.warm)
            tot_acc += acc
            tot_hv += hv
            for r in r_caps:
                tot_inc[r] += inc[r]
                tot_exc[r] += exc[r]
            miss = acc - hv
            per.append((tr.name, acc, hv, {r: (inc[r] / miss if miss else 0.0) for r in r_caps}))
        n_tok = sum(len(list(t.decode_tokens())) - a.warm for t in traces)
        miss = tot_acc - tot_hv
        print("\n== VRAM tier V=%d slots per layer: hit %.1f%%, VRAM misses per token %.1f (of %d expert uses per token)" % (v_cap, 100 * tot_hv / tot_acc, miss / n_tok, n_layers * traces[0].U))
        print("   pinned GiB   R/layer   coverage_incl   coverage_excl(bound)   covered misses/token   modelled saving ms/token (and %% of a %.0f ms token)" % a.token_ms)
        for g, r in zip(a.gib, r_caps):
            c_inc = tot_inc[r] / miss
            c_exc = (tot_exc[r] - tot_hv) / miss
            cov_tok = c_inc * miss / n_tok
            sav = cov_tok * (a.cpu_ms - a.jit_ms)
            print("   %8.0f   %7d   %12.1f%%   %19.1f%%   %20.1f   %10.1f ms (%.1f%%)" % (g, r, 100 * c_inc, 100 * c_exc, cov_tok, sav, 100 * sav / a.token_ms))
        print("   per prompt coverage_incl (min / max over prompts) at each pinned size:")
        for g, r in zip(a.gib, r_caps):
            vals = [p[3][r] for p in per]
            print("   %8.0f GiB: min %.1f%%  max %.1f%%   (%s)" % (g, 100 * min(vals), 100 * max(vals), ", ".join("%s %.0f%%" % (p[0], 100 * p[3][r]) for p in per)))


if __name__ == "__main__":
    main()
