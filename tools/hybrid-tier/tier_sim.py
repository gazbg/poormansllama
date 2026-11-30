#!/usr/bin/env python3
"""Expert-tier simulation for DeepSeek V4.1 decode (docs/plans/dsv4-exclusive-expert-tiers-plan.md, experiment E2 / E7). Host-only.

Replays recorded routing (route-trace trace-*.bin/json: ids[token][layer][n_used]) through
  T0  the VRAM expert cache: V slots per layer, filled by the hybrid engine's policy (EMA of routing with decay LAMBDA, per layer the K best
      uncached experts paired with the K worst cached ones while the gain is positive, the B largest gains over all layers promoted per token),
  T1  a RAM tier: R slots per layer, LRU, and
  T2  disk.
RAM-tier behaviours:
  none  no RAM tier: every access outside T0 is a disk read
  incl  INCLUSIVE (the OS page cache / a pool that keeps what it read): an expert read from disk enters T1; a promotion to T0 COPIES, T1 keeps it,
        the T0 victim is dropped
  excl  EXCLUSIVE (victim cache): an expert read from disk enters T1; a promotion MOVES it up and the T0 victim is moved DOWN into the slot that
        became free (one swap, no eviction); T1 evicts (drops, nothing is written) only to admit a disk read or a demotion
Per decoded token it counts hits in T0, hits in T1 (the CPU computes them in place), disk reads (misses + promotions of experts that are on disk only),
promotions (H2D copies) and demotions (D2H copies).

Modes: --mode cold  every trace starts from the initial state;  --mode warm  the state (EMA, T0, T1) carries over from one trace to the next, as a
server's does.  --seed  fold each trace's PROMPT routing into the EMA before decoding it; --seed-fill  also fill T0 and T1 from that ranking
(what a prefill pass that saw the prompt's routing could do for free).

usage: python -I tools/hybrid-tier/tier_sim.py --traces DIR [--v 47] [--r 160] [--ram none|incl|excl] [--mode warm|cold] [--seed] [--seed-fill]
"""
import argparse
import array
import glob
import heapq
import json
import os
import sys
from collections import OrderedDict


class Trace:
    def __init__(self, base):
        m = json.load(open(base + ".json"))
        self.name = m["name"]
        self.L, self.U, self.E = m["n_layer"], m["n_used"], m["n_expert"]
        self.n_prompt, self.n_gen = m["n_prompt"], m["n_gen"]
        a = array.array("h")
        with open(base + ".bin", "rb") as f:
            a.frombytes(f.read())
        self.a = a
        self.n_rec = len(a) // (self.L * self.U)

    def ids(self, tok, layer):
        o = (tok * self.L + layer) * self.U
        return self.a[o:o + self.U]


class Sim:
    def __init__(self, L, E, V, R, ram, K, B, lam, skip_layers, min_gain=0.0):
        self.L, self.E, self.V, self.R, self.ram, self.K, self.B, self.lam = L, E, V, R, ram, K, B, lam
        self.min_gain = min_gain
        self.skip = skip_layers
        self.reset()
        self.stats = {"tok": 0, "acc": 0, "hit0": 0, "hit1": 0, "disk_miss": 0, "disk_promo": 0, "promo": 0, "demo": 0, "layers_missed": 0}
        self.per_tok_disk = []

    def reset(self):
        L, E, V = self.L, self.E, self.V
        self.raw = [[0.0] * E for _ in range(L)]
        self.g = 1.0
        self.t0 = [set(range(V)) for _ in range(L)]
        self.t1 = [OrderedDict() for _ in range(L)]

    def rescale(self):
        if self.g > 1e200:
            s = 1.0 / self.g
            for r in self.raw:
                for i in range(len(r)):
                    r[i] *= s
            self.g = 1.0

    def fold(self, ids_by_layer):
        """One token's routing into the EMA (implicit decay: the increment grows by 1/lambda per token)."""
        self.g /= self.lam
        for il, ids in ids_by_layer:
            r = self.raw[il]
            for e in ids:
                if e >= 0:
                    r[e] += self.g
        self.rescale()

    def t1_admit(self, il, e):
        if self.R <= 0 or self.ram == "none":
            return
        d = self.t1[il]
        d[e] = 1
        d.move_to_end(e)
        while len(d) > self.R:
            d.popitem(last=False)

    def seed_fill(self, il):
        r = self.raw[il]
        order = sorted(range(self.E), key=lambda e: -r[e])
        self.t0[il] = set(order[:self.V])
        d = OrderedDict()
        if self.ram != "none" and self.R > 0:
            rest = order[self.V:self.V + self.R] if self.ram == "excl" else order[:self.R]
            for e in reversed(rest):        # most useful last = most recent
                d[e] = 1
        self.t1[il] = d

    def token(self, tr, t, count=True):
        st = self.stats
        used = []
        disk = 0
        for il in range(self.skip, self.L):
            ids = [x for x in tr.ids(t, il) if x >= 0]
            used.append((il, ids))
            t0, d = self.t0[il], self.t1[il]
            layer_miss = 0
            for e in ids:
                if count:
                    st["acc"] += 1
                if e in t0:
                    if count:
                        st["hit0"] += 1
                elif e in d:
                    d.move_to_end(e)
                    if count:
                        st["hit1"] += 1
                else:
                    if count:
                        st["disk_miss"] += 1
                    disk += 1
                    layer_miss += 1
                    self.t1_admit(il, e)
            if layer_miss and count:
                st["layers_missed"] += 1
        self.fold(used)
        # promotions: per layer the K best uncached against the K worst cached, then the B largest gains over all layers
        pairs = []
        for il, _ in used:
            r = self.raw[il]
            t0 = self.t0[il]
            cands = heapq.nlargest(self.K, (e for e in range(self.E) if e not in t0), key=r.__getitem__)
            vict = heapq.nsmallest(self.K, t0, key=r.__getitem__)
            for c, v in zip(cands, vict):
                gain = r[c] - r[v]
                if gain <= self.min_gain * self.g:
                    break
                pairs.append((gain, il, c, v))
        pairs.sort(reverse=True)
        for gain, il, c, v in pairs[:self.B]:
            t0, d = self.t0[il], self.t1[il]
            on_ram = c in d
            if not on_ram:
                disk += 1       # the promoted expert is on disk only: read it
                if count:
                    st["disk_promo"] += 1
            t0.discard(v)
            t0.add(c)
            if count:
                st["promo"] += 1
            if self.ram == "incl":
                if on_ram:
                    d.move_to_end(c)
                else:
                    self.t1_admit(il, c)        # read from disk, kept in RAM (inclusive)
            elif self.ram == "excl":
                if on_ram:
                    del d[c]
                self.t1_admit(il, v)            # the victim moves down
                if count:
                    st["demo"] += 1
        if count:
            st["tok"] += 1
            self.per_tok_disk.append(disk)


def load(dirpath):
    out = []
    for jf in sorted(glob.glob(os.path.join(dirpath, "trace-*.json"))):
        out.append(Trace(jf[:-5]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True)
    ap.add_argument("--v", type=int, default=47, help="T0 slots per layer")
    ap.add_argument("--r", type=int, default=160, help="T1 slots per layer")
    ap.add_argument("--ram", default="excl", choices=["none", "incl", "excl"])
    ap.add_argument("--mode", default="warm", choices=["warm", "cold"])
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--b", type=int, default=16)
    ap.add_argument("--min-gain", type=float, default=0.0, help="a swap needs the candidate's EMA to exceed the victim's by this much (1.0 = one routing use)")
    ap.add_argument("--lam", type=float, default=0.97)
    ap.add_argument("--skip-layers", type=int, default=0)
    ap.add_argument("--seed", action="store_true")
    ap.add_argument("--seed-fill", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated trace names to include")
    ap.add_argument("--skip-first", type=int, default=0, help="decode tokens of each trace left out of the statistics")
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    traces = load(a.traces)
    if a.only:
        keep = set(a.only.split(","))
        traces = [t for t in traces if t.name in keep]
    if not traces:
        sys.exit("no traces")
    L, E = traces[0].L, traces[0].E
    sim = Sim(L, E, a.v, a.r, a.ram, a.k, a.b, a.lam, a.skip_layers, a.min_gain)
    for tr in traces:
        if a.mode == "cold":
            sim.reset()
        if a.seed or a.seed_fill:
            for t in range(tr.n_prompt):
                sim.fold([(il, [x for x in tr.ids(t, il) if x >= 0]) for il in range(a.skip_layers, L)])
            if a.seed_fill:
                for il in range(a.skip_layers, L):
                    sim.seed_fill(il)
        for t in range(tr.n_prompt, tr.n_rec):
            sim.token(tr, t, count=(t - tr.n_prompt) >= a.skip_first)
    st = sim.stats
    n = max(1, st["acc"])
    tk = max(1, st["tok"])
    res = {
        "traces": [t.name for t in traces], "v": a.v, "r": a.r, "ram": a.ram, "mode": a.mode, "seed": a.seed, "seed_fill": a.seed_fill,
        "tokens": st["tok"], "hit0": st["hit0"] / n, "hit1": st["hit1"] / n, "disk": (st["disk_miss"]) / n,
        "disk_reads_per_token": (st["disk_miss"] + st["disk_promo"]) / tk, "promotions_per_token": st["promo"] / tk, "demotions_per_token": st["demo"] / tk,
        "disk_miss_per_token": st["disk_miss"] / tk, "layers_with_miss_per_token": st["layers_missed"] / tk,
    }
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    print("V=%d R=%d ram=%-4s B=%d g>%.1f %s%s%s | T0 hit %.1f%% T1 hit %.1f%% disk %.1f%% | per token: disk reads %.1f in %.1f layers, promotions %.1f demotions %.1f" % (
        a.v, a.r, a.ram, a.b, a.min_gain, a.mode, " seed" if a.seed else "", "+fill" if a.seed_fill else "", 100 * res["hit0"], 100 * res["hit1"], 100 * res["disk"],
        res["disk_reads_per_token"], res["layers_with_miss_per_token"], res["promotions_per_token"], res["demotions_per_token"]))


if __name__ == "__main__":
    main()
