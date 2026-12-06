"""Host-only replay of expert placement designs on hybrid routing traces (MOETRC01).

Capacities are given as shares of the model's expert set, so a trace of one model can stand in for a
theoretical model: VRAM share v and RAM share r (RAM = what is left for experts in system memory).

Designs:
  today    : moving VRAM cache (engine pair policy: EMA 0.97 per token, 8 candidates per layer, the B largest
             gains per token, applied from the next token; equal slots per layer). RAM = LRU over experts,
             inclusive (every host read and every promotion copy stays in RAM until aged out).
  unique   : the same moving VRAM cache; RAM holds only experts not in VRAM, an evicted VRAM expert is copied
             back down. With v + r >= 1 nothing is read from SSD; the cost is the copy-back traffic.
  core C   : a fixed GPU-only core (share c) chosen from calibration counts and never in RAM, plus a moving
             cache (share v - c) over the other experts. RAM = LRU over the experts outside the core
             (moving-cache copies stay in RAM, nothing is copied back). c = v is a fully fixed cache.

Metrics are counted after a warm-up of --warm tokens: VRAM hit rate over expert uses, SSD expert reads per
token, GPU promotions per token (RAM or SSD -> VRAM copies), copy-backs per token (VRAM -> RAM).

Limits: speed is not modelled; the RAM tier is a strict LRU (the OS file cache is not); with a short trace the
SSD figure is dominated by experts missing from the warm start, not by steady-state capacity.
Check: --model-gb <n_expert> --vram-gb 19 --plain-init --core-gb 0 --warm 0 reproduces the VRAM hit rate of
tier_replay_v41.py at 19 slots per layer.
"""
import argparse
import struct
from collections import OrderedDict

import numpy as np

LAM, K = 0.97, 8


def load(path):
    raw = open(path, "rb").read()
    assert raw[:8] == b"MOETRC01", path + ": not a hybrid routing trace"
    nl, nu, ne, mu = struct.unpack("<4i", raw[8:24])
    rec = 4 + nl * mu * 4
    n = (len(raw) - 24) // rec
    a = np.frombuffer(raw, dtype="<i4", offset=24, count=n * (1 + nl * mu)).reshape(n, 1 + nl * mu)
    ids = a[:, 1:].reshape(n, nl, mu)[:, :, :nu]
    return ids, nl, ne


def counts(ids, nl, ne):
    c = np.zeros((nl, ne), dtype=np.float64)
    for t in range(ids.shape[0]):
        for l in range(nl):
            for e in ids[t, l]:
                if e >= 0:
                    c[l, e] += 1
    return c


def pick_core(cal, n_core, per_layer):
    nl, ne = cal.shape
    core = np.zeros((nl, ne), dtype=bool)
    if n_core <= 0:
        return core
    if per_layer:
        q = [n_core // nl + (1 if l < n_core % nl else 0) for l in range(nl)]
        for l in range(nl):
            core[l, np.argsort(-cal[l], kind="stable")[:q[l]]] = True
    else:
        flat = np.argsort(-cal.ravel(), kind="stable")[:n_core]
        core.ravel()[flat] = True
    return core


def simulate(ids, nl, ne, cal, v, r, design, c, B, warm, per_layer_core, plain=False, log=None):
    total = nl * ne
    n_core = int(round(c * total)) if design == "core" else 0
    core = pick_core(cal, n_core, per_layer_core)
    n_move = max(0, int(round(v * total)) - int(core.sum()))
    q = [n_move // nl + (1 if l < n_move % nl else 0) for l in range(nl)]
    prior = cal / max(cal.max(), 1.0)
    res = core.copy()
    cache = np.zeros((nl, ne), dtype=bool)
    for l in range(nl):
        order = [i for i in (range(ne) if plain else np.argsort(-cal[l], kind="stable")) if not core[l, i]]
        cache[l, order[:q[l]]] = True
    res |= cache
    ema = np.zeros((nl, ne)) if plain else prior * (1.0 - LAM) * 4.0

    R = int(round(r * total))
    ram = OrderedDict()
    # RAM starts warm with the most used experts it is allowed to hold (the model has been loaded)
    for flat in np.argsort(-cal.ravel(), kind="stable")[::-1]:
        l, e = divmod(int(flat), ne)
        if core[l, e] or (design == "unique" and res[l, e]):
            continue
        ram[(l, e)] = True
    while len(ram) > R:
        ram.popitem(last=False)

    def put(k):
        ram[k] = True
        ram.move_to_end(k)
        while len(ram) > R:
            ram.popitem(last=False)

    hits = looks = ssd = promos = back = 0
    pending = []
    for t in range(ids.shape[0]):
        count = t >= warm
        for l, cd, vc in pending:
            kc, kv = (l, cd), (l, vc)
            if kc in ram:
                if design == "unique":
                    del ram[kc]
                else:
                    ram.move_to_end(kc)
            else:
                ssd += count
                if design != "unique":
                    put(kc)
            if design == "unique":
                put(kv)
                back += count
            cache[l, vc] = False
            res[l, vc] = False
            cache[l, cd] = True
            res[l, cd] = True
            promos += count
        row = ids[t]
        for l in range(nl):
            for e in row[l]:
                if e < 0:
                    continue
                looks += count
                if res[l, e]:
                    hits += count
                    continue
                k = (l, int(e))
                if k in ram:
                    ram.move_to_end(k)
                else:
                    ssd += count
                    put(k)
        ema *= LAM
        for l in range(nl):
            sel = row[l][row[l] >= 0]
            ema[l, sel] += 1.0 - LAM
        pending = []
        if n_move > 0:
            cands = []
            for l in range(nl):
                if q[l] == 0:
                    continue
                unc = np.where(res[l], -np.inf, ema[l])
                cac = np.where(cache[l], ema[l], np.inf)
                k = min(K, q[l])
                iu = np.argsort(-unc, kind="stable")[:k]
                ic = np.argsort(cac, kind="stable")[:k]
                for a, b in zip(iu, ic):
                    gain = unc[a] - cac[b]
                    if gain > 0:
                        cands.append((gain, l, int(a), int(b)))
            cands.sort(key=lambda x: -x[0])
            pending = [(l, a, b) for _, l, a, b in cands[:B]]
            if log is not None and t >= warm:
                log.append([x[0] for x in pending])
    n = ids.shape[0] - warm
    return dict(hit=100.0 * hits / looks, ssd=ssd / n, promo=promos / n, back=back / n,
                miss=(looks - hits) / n, uses=looks / n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--calib", help="trace whose counts choose the core and the warm start (default: first --calib-tokens of the trace itself)")
    p.add_argument("--calib-tokens", type=int, default=0, help="with no --calib: use these first tokens as calibration and evaluate the rest")
    p.add_argument("--calib-last", action="store_true", help="calibrate on the LAST --calib-tokens tokens and evaluate the ones before them")
    p.add_argument("--model-gb", type=float, default=63.0, help="expert size of the theoretical model")
    p.add_argument("--vram-gb", type=float, default=15.0)
    p.add_argument("--ram-gb", type=float, default=50.0)
    p.add_argument("--core-gb", default="5,9,11,13,15")
    p.add_argument("--B", type=int, default=16)
    p.add_argument("--warm", type=int, default=64)
    p.add_argument("--plain-init", action="store_true", help="start like tier_replay_v41.py: experts 0..V-1, empty scores (a check)")
    a = p.parse_args()

    ids, nl, ne = load(a.trace)
    if a.calib:
        cids, cnl, cne = load(a.calib)
        assert (cnl, cne) == (nl, ne), "calibration trace of another model"
        cal = counts(cids, nl, ne)
        how = "calibrated on %s" % a.calib
    elif a.calib_tokens and a.calib_last:
        cal = counts(ids[-a.calib_tokens:], nl, ne)
        ids = ids[:-a.calib_tokens]
        how = "calibrated on the last %d tokens, evaluated on the ones before" % a.calib_tokens
    elif a.calib_tokens:
        cal = counts(ids[:a.calib_tokens], nl, ne)
        ids = ids[a.calib_tokens:]
        how = "calibrated on the first %d tokens, evaluated on the rest" % a.calib_tokens
    else:
        cal = counts(ids, nl, ne)
        how = "ORACLE: calibrated on the evaluated tokens themselves"
    v, r = a.vram_gb / a.model_gb, a.ram_gb / a.model_gb
    print("%s: %d tokens, %d layers x %d experts; %s" % (a.trace, ids.shape[0], nl, ne, how))
    print("shares: VRAM %.3f, RAM %.3f of the experts (%g GB model, %g GB VRAM, %g GB RAM); B %d, warm-up %d tokens"
          % (v, r, a.model_gb, a.vram_gb, a.ram_gb, a.B, a.warm))
    rows = [("today: moving 15, RAM inclusive", "today", 0.0, False),
            ("unique moving, copy-back", "unique", 0.0, False)]
    for g in [float(x) for x in a.core_gb.split(",")]:
        rows.append(("core %4.1f + moving %4.1f (global)" % (g, a.vram_gb - g), "core", g / a.model_gb, False))
        rows.append(("core %4.1f + moving %4.1f (per layer)" % (g, a.vram_gb - g), "core", g / a.model_gb, True))
    print("%-38s %7s %9s %9s %9s %9s %10s" % ("design", "VRAMhit", "miss/tok", "SSD/tok", "promo/tok", "back/tok", "RAM need"))
    for name, design, c, per_layer in rows:
        m = simulate(ids, nl, ne, cal, v, r, design, c, a.B, a.warm, per_layer, a.plain_init)
        if design == "today":
            need = a.model_gb
        elif design == "unique":
            need = a.model_gb - a.vram_gb
        else:
            need = a.model_gb - c * a.model_gb
        print("%-38s %6.1f%% %9.1f %9.2f %9.1f %9.1f %7.0f GB" % (name, m["hit"], m["miss"], m["ssd"], m["promo"], m["back"], need))
    print("expert uses per token: %.0f" % m["uses"])


if __name__ == "__main__":
    main()
