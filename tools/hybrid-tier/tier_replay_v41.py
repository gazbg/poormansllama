"""SSD reads per decode token for three RAM-tier rules, on one DeepSeek V4.1 decode routing trace (argument 1).

VRAM tier: the engine's pair policy (EMA 0.97, 8 pairs per layer, B promotions per token), V slots per layer,
pairs computed from the EMA through token t are applied before token t+1 (same simplification as route_sim3.py).
RAM tier, capacity R experts, LRU:
  inclusive : today. Every host read (VRAM miss, and the copy for a promotion) goes into RAM and stays there
              until aged out, including experts that now sit in VRAM. (The OS page cache is not a strict LRU.)
  exclusive : RAM never holds a VRAM resident. A promotion takes the expert out of RAM; the evicted VRAM
              expert is copied down into RAM (no SSD read). A miss reads into RAM.
A "SSD read" is one expert read from disk (a host read of an expert that RAM does not hold).
"""
import struct
import sys
from collections import OrderedDict

if len(sys.argv) != 2:
    sys.exit("usage: tier_replay_v41.py <LLAMA_MOE_HYBRID_TRACE route file>")
raw = open(sys.argv[1], "rb").read()
assert raw[:8] == b"MOETRC01", "not a hybrid routing trace"
NL, NU, NE, MU = struct.unpack("<4i", raw[8:24])
REC = 4 + NL * MU * 4
N_TOK = (len(raw) - 24) // REC
tokens = []
off = 24
for _ in range(N_TOK):
    off += 4
    ids = struct.unpack("<%di" % (NL * MU), raw[off:off + NL * MU * 4])
    off += NL * MU * 4
    tokens.append([[x for x in ids[l * MU:(l + 1) * MU] if x >= 0][:NU] for l in range(NL)])

B, K, LAM = 16, 8, 0.97
MIB = 11.9


def vram_events(V):
    """per token: (misses list, promotions list of (layer, cand, victim))"""
    ema = [[0.0] * NE for _ in range(NL)]
    cache = [set(range(V)) for _ in range(NL)]
    ev = []
    hits = looks = 0
    for per in tokens:
        miss = []
        for l in range(NL):
            for e in per[l]:
                looks += 1
                if e in cache[l]:
                    hits += 1
                else:
                    miss.append((l, e))
        for l in range(NL):
            row = ema[l]
            for i in range(NE):
                row[i] *= LAM
            for e in per[l]:
                row[e] += 1.0 - LAM
        cands = []
        for l in range(NL):
            row = ema[l]
            unc = sorted((i for i in range(NE) if i not in cache[l]), key=lambda i: -row[i])[:K]
            cac = sorted(cache[l], key=lambda i: row[i])[:K]
            for c, v in zip(unc, cac):
                if row[c] - row[v] > 0:
                    cands.append((row[c] - row[v], l, c, v))
        cands.sort(key=lambda x: -x[0])
        prom = []
        for _, l, c, v in cands[:B]:
            cache[l].discard(v)
            cache[l].add(c)
            prom.append((l, c, v))
        ev.append((miss, prom))
    init = [(l, e) for l in range(NL) for e in range(V)]
    return ev, init, hits / looks


def run(ev, init, R, mode, warm_from):
    ram = OrderedDict()
    resident = set(init)
    ssd = ssd_late = 0
    demote = 0

    def put(k):
        ram[k] = True
        ram.move_to_end(k)
        while len(ram) > R:
            ram.popitem(last=False)

    for t, (miss, prom) in enumerate(ev):
        n = 0
        for k in miss:                      # host leg reads the missed experts
            if k in ram:
                ram.move_to_end(k)
            else:
                n += 1
                put(k)
        for l, c, v in prom:                # copy to VRAM, victim leaves
            kc, kv = (l, c), (l, v)
            if mode == "inclusive":
                if kc in ram:
                    ram.move_to_end(kc)
                else:
                    n += 1
                    put(kc)
            else:
                if kc in ram:
                    del ram[kc]
                else:
                    n += 1                  # read straight into VRAM
                put(kv)                     # copy down
                demote += 1
            resident.discard(kv)
            resident.add(kc)
        ssd += n
        if t >= warm_from:
            ssd_late += n
    return ssd / len(ev), ssd_late / (len(ev) - warm_from), demote / len(ev)


for V in (14, 19, 30):
    ev, init, hit = vram_events(V)
    print("V = %d VRAM slots per layer (%.1f GiB), simulated VRAM hit %.1f%%, %d tokens" % (V, V * NL * MIB / 1024, 100 * hit, N_TOK))
    print("  RAM experts  GiB  | SSD reads/token  inclusive   exclusive   ratio  | tokens 100+  incl  excl  ratio | demotion copies/token")
    for R in (1000, 1930, 2520, 3200, 3700, 4500):
        i_all, i_late, _ = run(ev, init, R, "inclusive", 100)
        e_all, e_late, dem = run(ev, init, R, "exclusive", 100)
        print("  %7d  %6.1f  | %25.1f  %9.1f  %6.2f  | %15.1f %5.1f %5.2f | %6.1f" % (
            R, R * MIB / 1024, i_all, e_all, e_all / i_all, i_late, e_late, e_late / i_late, dem))
    print("")
