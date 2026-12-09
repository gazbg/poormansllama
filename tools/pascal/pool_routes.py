#!/usr/bin/env python3
"""How many of a layer's experts the tokens of one turn route to, from an LLAMA_MOE_HYBRID_TRACE dump of prompt tokens (-b 4 -ub 4).

  python3 -I tools/pascal/pool_routes.py TRACE.bin [window ...]

For every window length: the experts used by a window of consecutive tokens, averaged over layers and windows, as a share of all experts.

stdlib only.
"""
import struct
import sys


def main():
    data = open(sys.argv[1], "rb").read()
    assert data[:8] == b"MOETRC01"
    n_layer, n_used, n_expert, max_used = struct.unpack_from("<4i", data, 8)
    rec = 4 + 4 * n_layer * max_used
    rows = []
    off = 24
    while off + rec <= len(data):
        ids = struct.unpack_from(f"<{n_layer * max_used}i", data, off + 4)
        rows.append([[e for e in ids[l * max_used:l * max_used + n_used] if e >= 0] for l in range(n_layer)])
        off += rec
    # a layer whose routing was never recorded (the last one runs its experts only for the token that is read out) is left out
    layers = [l for l in range(n_layer) if any(r[l] for r in rows)]
    print(f"{len(rows)} traced tokens, {len(layers)} of {n_layer} layers with routing records, {n_used} of {n_expert} experts per token")
    for w in [int(x) for x in sys.argv[2:]] or [256, 600, 1000, 3000]:
        shares = []
        for start in range(0, len(rows) - w + 1, w):
            win = rows[start:start + w]
            per_layer = [len(set().union(*(set(r[l]) for r in win))) / n_expert for l in layers]
            shares.append(sum(per_layer) / len(layers))
        if shares:
            print(f"window {w:5d} tokens: {sum(shares) / len(shares):6.1%} of the experts used ({len(shares)} windows)")
    # guessing the set before the router has run: copy the experts of the last P tokens, fetch the rest after the router
    print("guess from the previous P tokens, for a chunk of N tokens: share of the bank copied (guess + misses), share of the needed experts that arrive late")
    for n, p in ((600, 600), (600, 3000), (1000, 1000), (1000, 3000), (2048, 3000)):
        copied, late = [], []
        for start in range(p, len(rows) - n + 1, n):
            for l in layers:
                guess = set().union(*(set(r[l]) for r in rows[start - p:start]))
                need = set().union(*(set(r[l]) for r in rows[start:start + n]))
                copied.append(len(guess | need) / n_expert)
                late.append(len(need - guess) / len(need))
        if copied:
            print(f"  N {n:5d}  P {p:5d}: {sum(copied) / len(copied):6.1%} copied, {sum(late) / len(late):6.1%} late")


if __name__ == "__main__":
    main()
