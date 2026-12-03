#!/usr/bin/env python3
"""T-POOL-01 criterion 3: the host bytes of every staged bank equal the share of its experts that are not in the cache.

Usage: python tools/pool/bank-check.py [--experts 256] LOG [LOG ...]
Reads the per-bank lines that LLAMA_LM_REUSE_LOG=1 writes ("lm-prefill: reuse bank N: R resident experts, card C B, host H B, bank B B") and checks, per bank,
C + H = B, H = B * (experts - R) / experts and (without in-place reading) C = B * R / experts. H counts the bytes of the host copy commands that were submitted.
Exit 1 on a mismatch or when a log has no such line.
"""
import argparse
import re
import sys

LINE = re.compile(r"lm-prefill: reuse bank (\d+): (-?\d+) resident experts, card (\d+) B, host (\d+) B, bank (\d+) B( \(in place\))?")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=256)
    ap.add_argument("logs", nargs="+")
    a = ap.parse_args()
    rc = 0
    for path in a.logs:
        text = open(path, "rb").read().replace(b"\x00", b"").decode("utf-8", "replace")
        rows = [(int(m[0]), int(m[1]), int(m[2]), int(m[3]), int(m[4]), bool(m[5])) for m in LINE.findall(text)]
        bad = []
        for il, res, card, host, bank, inplace in rows:
            r = max(res, 0)    # -1: a bank without a resident table entry is copied from the host
            ok = host * a.experts == bank * (a.experts - r) and (inplace or (card + host == bank and card * a.experts == bank * r))
            if not ok:
                bad.append((il, res, card, host, bank, inplace))
        res = [r for _, r, *_ in rows]
        print("%s: %d bank lines, %d layers, resident experts per bank %s..%s, host bytes %d of %d bank bytes (%.1f%%), mismatches %d" % (
            path, len(rows), len({x[0] for x in rows}), min(res, default="-"), max(res, default="-"), sum(x[3] for x in rows), sum(x[4] for x in rows),
            100.0 * sum(x[3] for x in rows) / max(1, sum(x[4] for x in rows)), len(bad)))
        for b in bad[:5]:
            print("   mismatch:", b)
        if not rows or bad:
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
