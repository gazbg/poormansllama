#!/usr/bin/env python3
"""DeepSeek-V4 probe, step 4: replay recorded routing through expert-cache policies.  Host-only, no GPU, no model.

Input: trace-*.bin/json written by route-trace (one pair per prompt).  Decode rows only (generated tokens) feed the
cache replay; the prefill rows of a long prompt feed the batch-coverage table.

Questions answered, each from the recorded routing and nothing else:
  1. coverage   how many of a layer's experts does a batch of n prompt tokens touch (vs the independent-routing formula)?
  2. locality   how many of a token's experts were also used by the previous token (same layer)?
  3. skew       if the C hottest experts of every layer (ranked on OTHER prompts) were pinned, what share of this prompt's
                expert uses do they cover, against the uniform null C/n_expert?
  4. policies   hit rate of LRU, decayed-frequency (admit if hotter than the coldest resident), a pinned prior, a prior+LRU
                split and Belady's optimum, at per-layer capacities C, scored per prompt with the prior built on the others.
  5. tiers      two inclusive tiers (small VRAM tier inside a larger RAM tier, both per layer): fraction of expert uses that
                miss both and would go to disk.

Layers below --skip-layers (the hash-routed ones: their experts follow from the token id, not from learned routing) are left out
of 3-5, as are the first --warm decode tokens when a steady-state number is asked for.
"""
import argparse
import array
import glob
import json
import os
import sys
from collections import OrderedDict


class Trace:
    def __init__(self, base):
        self.meta = json.load(open(base + ".json"))
        m = self.meta
        self.name = m["name"]
        self.L = m["n_layer"]
        self.U = m["n_used"]
        self.E = m["n_expert"]
        self.n_prompt = m["n_prompt"]
        self.n_gen = m["n_gen"]
        a = array.array("h")
        with open(base + ".bin", "rb") as f:
            a.frombytes(f.read())
        self.a = a
        self.n_rec = len(a) // (self.L * self.U)

    def ids(self, tok, layer):
        o = (tok * self.L + layer) * self.U
        return self.a[o:o + self.U]

    def decode_tokens(self):
        return range(self.n_prompt, self.n_rec)


def coverage(tr, sizes, skip):
    """Mean fraction of a layer's experts touched by n consecutive prompt tokens, vs the independent-routing formula."""
    out = []
    n_tok = tr.n_prompt
    for n in sizes:
        if n > n_tok:
            continue
        fr = []
        for start in range(0, n_tok - n + 1, max(1, n)):
            for il in range(skip, tr.L):
                seen = set()
                for t in range(start, start + n):
                    seen.update(x for x in tr.ids(t, il) if x >= 0)
                fr.append(len(seen) / tr.E)
        formula = 1 - (1 - tr.U / tr.E) ** n
        out.append((n, sum(fr) / len(fr), formula, len(fr)))
    return out


def locality(traces, skip):
    same = tot = 0
    for tr in traces:
        for t in list(tr.decode_tokens())[1:]:
            for il in range(skip, tr.L):
                prev = set(tr.ids(t - 1, il))
                cur = tr.ids(t, il)
                same += sum(1 for x in cur if x in prev)
                tot += tr.U
    return same / max(1, tot)


def freq_table(traces, skip, E, L):
    f = [[0] * E for _ in range(L)]
    for tr in traces:
        for t in tr.decode_tokens():
            for il in range(skip, L):
                for x in tr.ids(t, il):
                    if x >= 0:
                        f[il][x] += 1
    return f


class LRU:
    def __init__(self, cap):
        self.cap = cap
        self.d = OrderedDict()

    def access(self, e):
        if e in self.d:
            self.d.move_to_end(e)
            return True
        self.d[e] = 1
        if len(self.d) > self.cap:
            self.d.popitem(last=False)
        return False


class DecayLFU:
    """score = exponentially decayed use count; a miss is admitted only if it is hotter than the coldest resident."""

    def __init__(self, cap, decay):
        self.cap = cap
        self.decay = decay
        self.score = {}
        self.res = set()
        self.t = 0

    def _val(self, e):
        s, t0 = self.score.get(e, (0.0, 0))
        return s * (self.decay ** (self.t - t0))

    def step(self):
        self.t += 1

    def access(self, e):
        v = self._val(e) + 1.0
        self.score[e] = (v, self.t)
        if e in self.res:
            return True
        if len(self.res) < self.cap:
            self.res.add(e)
        else:
            cold = min(self.res, key=self._val)
            if v > self._val(cold):
                self.res.discard(cold)
                self.res.add(e)
        return False


def simulate(tr, skip, cap, policy, prior, warm, decay=0.95, pin_frac=0.5):
    """Hit rate over decode tokens >= warm for one prompt.  Per-layer caches of `cap` experts, cold at prompt start
    unless the policy pins a prior."""
    hits = tot = 0
    toks = list(tr.decode_tokens())
    for il in range(skip, tr.L):
        stream = [[x for x in tr.ids(t, il) if x >= 0] for t in toks]
        if policy == "opt":
            # Belady: next-use index per access, evict the resident with the farthest next use
            nxt = {}
            nxt_of = []
            for i in range(len(stream) - 1, -1, -1):
                row = []
                for e in stream[i]:
                    row.append(nxt.get(e, 1 << 30))
                nxt_of.append(row)
                for e in stream[i]:
                    nxt[e] = i
            nxt_of.reverse()
            res = {}
            for i, row in enumerate(stream):
                for j, e in enumerate(row):
                    hit = e in res
                    res[e] = nxt_of[i][j]
                    if not hit and len(res) > cap:
                        victim = max((k for k in res if k != e), key=lambda k: res[k])
                        del res[victim]
                    if i >= warm:
                        tot += 1
                        hits += hit
            continue
        pinned = set()
        dyn = None
        if policy == "prior":
            pinned = set(sorted(range(tr.E), key=lambda e: -prior[il][e])[:cap])
        elif policy == "prior+lru":
            npin = int(cap * pin_frac)
            pinned = set(sorted(range(tr.E), key=lambda e: -prior[il][e])[:npin])
            dyn = LRU(cap - npin)
        elif policy == "lru":
            dyn = LRU(cap)
        elif policy == "lfu":
            dyn = DecayLFU(cap, decay)
        for i, row in enumerate(stream):
            if policy == "lfu":
                dyn.step()
            for e in row:
                if e in pinned:
                    hit = True
                elif dyn is not None:
                    hit = dyn.access(e)
                else:
                    hit = False
                if i >= warm:
                    tot += 1
                    hits += hit
    return hits / max(1, tot)


def tiers(tr, skip, cap_v, cap_r, warm):
    """VRAM tier (LRU, cap_v) inside RAM tier (LRU, cap_r >= cap_v), per layer.  Returns (vram_hit, ram_only_hit, disk_miss)."""
    hv = hr = tot = 0
    toks = list(tr.decode_tokens())
    for il in range(skip, tr.L):
        v = LRU(cap_v)
        r = LRU(cap_r)
        for i, t in enumerate(toks):
            for e in tr.ids(t, il):
                if e < 0:
                    continue
                in_v = v.access(e)
                in_r = r.access(e)
                if i >= warm:
                    tot += 1
                    if in_v:
                        hv += 1
                    elif in_r:
                        hr += 1
    return hv / tot, hr / tot, 1 - (hv + hr) / tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--skip-layers", type=int, default=3, help="leading hash-routed layers to leave out")
    ap.add_argument("--warm", type=int, default=32, help="decode tokens ignored as cache warm-up in the steady-state figure")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.25, 0.40, 0.60])
    ap.add_argument("--decay", type=float, default=0.95)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    bases = sorted(p[:-5] for p in glob.glob(os.path.join(a.dir, "trace-*.json")))
    all_tr = [Trace(b) for b in bases]
    cov_tr = [t for t in all_tr if t.n_prompt >= 400]
    dec_tr = [t for t in all_tr if t.n_gen >= 64]
    E, L, U = all_tr[0].E, all_tr[0].L, all_tr[0].U
    print("traces: " + ", ".join("%s(prompt %d, gen %d)" % (t.name, t.n_prompt, t.n_gen) for t in all_tr))
    print("model: %d layers, %d experts, top-%d; replay skips the first %d (hash-routed) layers; warm = %d decode tokens\n"
          % (L, E, U, a.skip_layers, a.warm))
    res = {"E": E, "L": L, "U": U}

    # 1 coverage
    for tr in cov_tr:
        print("== coverage of one layer's experts by a batch of n prompt tokens (%s, %d prompt tokens)" % (tr.name, tr.n_prompt))
        print("   n   measured   independent-routing formula")
        rows = coverage(tr, [1, 2, 4, 8, 16, 32, 64, 128, 256, 512], a.skip_layers)
        for n, m, f, w in rows:
            print("  %4d   %5.1f%%      %5.1f%%   (%d windows)" % (n, m * 100, f * 100, w))
        res["coverage_" + tr.name] = rows
        print()

    # 2 locality
    loc = locality(dec_tr, a.skip_layers)
    print("== locality: share of a token's experts also used by the previous token (same layer): %.1f%%  (uniform null %.1f%%)\n"
          % (loc * 100, U / E * 100))
    res["locality"] = loc

    # 3 skew, held out
    print("== skew: share of expert uses covered by pinning the C hottest experts per layer (ranked on the OTHER prompts)")
    caps = sorted({max(1, int(round(f * E))) for f in a.fracs})
    print("   C/layer " + "  ".join("%6d" % c for c in caps) + "   <- uniform null = C/%d" % E)
    skew = {}
    for tr in dec_tr:
        others = [o for o in dec_tr if o is not tr]
        prior = freq_table(others, a.skip_layers, E, L)
        row = []
        for c in caps:
            row.append(simulate(tr, a.skip_layers, c, "prior", prior, 0))
        skew[tr.name] = row
        print("   %-12s " % tr.name + "  ".join("%5.1f%%" % (x * 100) for x in row))
    print("   %-12s " % "uniform" + "  ".join("%5.1f%%" % (c / E * 100) for c in caps))
    res["skew"] = {"caps": caps, "rows": skew}
    print()

    # 4 policies
    pols = ["lru", "lfu", "prior", "prior+lru", "opt"]
    print("== policies: hit rate over decode tokens >= %d, per-layer capacity C (mean over prompts; prior from the other prompts)" % a.warm)
    print("   %-10s " % "policy" + "  ".join("C=%-3d(%2d%%)" % (c, round(c / E * 100)) for c in caps))
    pres = {}
    for pol in pols:
        row = []
        for c in caps:
            vals = []
            for tr in dec_tr:
                others = [o for o in dec_tr if o is not tr]
                prior = freq_table(others, a.skip_layers, E, L) if pol.startswith("prior") else None
                vals.append(simulate(tr, a.skip_layers, c, pol, prior, a.warm, decay=a.decay))
            row.append(sum(vals) / len(vals))
        pres[pol] = row
        print("   %-10s " % pol + "  ".join("   %5.1f%%  " % (x * 100) for x in row))
    res["policies"] = {"caps": caps, "rows": pres}
    print()

    # 5 tiers
    print("== two tiers, both LRU per layer (VRAM inside RAM): share of expert uses served by VRAM / RAM only / missing both (-> disk)")
    print("   V/layer  R/layer    VRAM    RAM-only   disk-miss")
    tres = []
    for fv, fr in ((0.02, 0.10), (0.02, 0.25), (0.05, 0.25), (0.05, 0.45), (0.10, 0.45)):
        cv, cr = max(1, int(round(fv * E))), max(1, int(round(fr * E)))
        vals = [tiers(tr, a.skip_layers, cv, cr, a.warm) for tr in dec_tr]
        m = [sum(v[i] for v in vals) / len(vals) for i in range(3)]
        print("   %4d     %4d    %5.1f%%    %5.1f%%    %5.1f%%" % (cv, cr, m[0] * 100, m[1] * 100, m[2] * 100))
        tres.append((cv, cr, m))
    res["tiers"] = tres

    # decode speed of the stock CPU path, informational
    sm = [s for t in dec_tr for s in t.meta["step_ms"]]
    if sm:
        sm.sort()
        print("\n== stock CPU/mmap decode step time in this run: median %.0f ms, p95 %.0f ms over %d steps" % (sm[len(sm) // 2], sm[int(len(sm) * .95)], len(sm)))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
