"""Where does the GPU time of a stock prefill go? (host-only, reads an `nsys export --type sqlite` file of route-trace)

Prints, for the whole profile and per window between consecutive `ffn_moe_topk` callbacks is not possible from nsys alone, so it reports totals:
kernel time (sum of durations, and the union of busy intervals on the device), memcpy time and bytes by direction, and the top kernels by total time.
U1 of docs/plans/deepseek-v41-support-plan.md = kernel busy time / (n_layer * number of prefill sweeps).

  python nsys_pp_split.py prof.sqlite [--top 20] [--t0-s X --t1-s Y]   (window in seconds from the first kernel)
"""
import argparse
import sqlite3
from collections import defaultdict


def union_len(iv):
    iv.sort()
    tot = 0
    cs, ce = None, None
    for s, e in iv:
        if cs is None:
            cs, ce = s, e
        elif s <= ce:
            ce = max(ce, e)
        else:
            tot += ce - cs
            cs, ce = s, e
    if cs is not None:
        tot += ce - cs
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--t0-s", type=float, default=None)
    ap.add_argument("--t1-s", type=float, default=None)
    a = ap.parse_args()
    con = sqlite3.connect(a.sqlite)
    con.text_factory = lambda b: b.decode("utf-8", "replace")   # the profile's StringIds hold console text that is not always valid UTF-8
    names = dict(con.execute("SELECT id, value FROM StringIds"))
    k = [(s, e, names.get(n, str(n))) for s, e, n in
         con.execute("SELECT start, end, COALESCE(demangledName, shortName) FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")]
    if not k:
        print("no kernels")
        return
    base = k[0][0]
    lo = base + int(a.t0_s * 1e9) if a.t0_s is not None else -1
    hi = base + int(a.t1_s * 1e9) if a.t1_s is not None else 1 << 62
    k = [x for x in k if lo <= x[0] < hi]
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
    m = []
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        m = [(s, e, kind, b) for s, e, kind, b in con.execute("SELECT start, end, copyKind, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start") if lo <= s < hi]
    span = (max(x[1] for x in k) - min(x[0] for x in k)) / 1e9
    ksum = sum(e - s for s, e, _ in k) / 1e9
    kbusy = union_len([(s, e) for s, e, _ in k]) / 1e9
    print("window %.1f s: %d kernels, sum %.2f s, device busy (union) %.2f s" % (span, len(k), ksum, kbusy))
    kinds = {1: "H2D", 2: "D2H", 8: "D2D", 10: "P2P"}
    agg = defaultdict(lambda: [0, 0, 0])
    for s, e, kind, b in m:
        r = agg[kinds.get(kind, str(kind))]
        r[0] += 1
        r[1] += e - s
        r[2] += b
    for kname, (n, t, b) in sorted(agg.items()):
        print("memcpy %-4s %8d copies  %8.2f s  %8.2f GB  %6.2f GB/s while copying" % (kname, n, t / 1e9, b / 1e9, (b / 1e9) / max(t / 1e9, 1e-9)))
    by = defaultdict(lambda: [0, 0])
    for s, e, n in k:
        short = n.split("(")[0][-90:]
        by[short][0] += 1
        by[short][1] += e - s
    print("top kernels by total time:")
    for n, (c, t) in sorted(by.items(), key=lambda x: -x[1][1])[:a.top]:
        print("  %8.3f s  %7d calls  %s" % (t / 1e9, c, n))


if __name__ == "__main__":
    main()
