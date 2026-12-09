#!/usr/bin/env python3
"""Per-request GPU time split of a pool_ab.py --nsys session.

For the window of every request: the union of kernel intervals, the time in which a host-to-device copy ran and no kernel did (the most
that sending fewer bytes could save), the time with neither, and the bytes copied host-to-device and inside the card.

  python3 -I tools/pascal/pool_nsys.py build/pascal/pool-ab/LABEL

stdlib only.
"""
import json
import os
import sqlite3
import subprocess
import sys


def union(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def length(iv):
    return sum(e - s for s, e in iv)


def subtract(a, b):
    # parts of the intervals in a that no interval in b covers; both already merged
    out, j = [], 0
    for s, e in a:
        cur = s
        while j < len(b) and b[j][1] <= cur:
            j += 1
        k = j
        while k < len(b) and b[k][0] < e:
            if b[k][0] > cur:
                out.append([cur, b[k][0]])
            cur = max(cur, b[k][1])
            k += 1
        if cur < e:
            out.append([cur, e])
    return out


def main():
    d = sys.argv[1]
    db = os.path.join(d, "report.sqlite")
    if not os.path.exists(db):
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite=true", "-o", db, os.path.join(d, "report.nsys-rep")], check=True,
                       stdout=subprocess.DEVNULL)
    con = sqlite3.connect(db)
    epoch = con.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
    reqs = json.load(open(os.path.join(d, "requests.json")))["requests"]
    print(f"{'request':14s} {'wall':>7s} {'kernel':>7s} {'copyonly':>8s} {'idle':>7s} {'h2d GiB':>8s} {'d2d GiB':>8s}  copyonly share")
    for r in reqs:
        lo, hi = r["start_ns"] - epoch, r["end_ns"] - epoch
        kern = union(con.execute("select max(start,?), min(end,?) from CUPTI_ACTIVITY_KIND_KERNEL where end > ? and start < ?", (lo, hi, lo, hi)).fetchall())
        rows = con.execute("select max(start,?), min(end,?), bytes, copyKind from CUPTI_ACTIVITY_KIND_MEMCPY where end > ? and start < ?", (lo, hi, lo, hi)).fetchall()
        h2d = union([(s, e) for s, e, _, k in rows if k == 1])
        only = subtract(h2d, kern)
        busy = union([tuple(x) for x in kern] + [tuple(x) for x in h2d])
        wall = (hi - lo) / 1e9
        hb = sum(b for _, _, b, k in rows if k == 1) / 2**30
        db_ = sum(b for _, _, b, k in rows if k == 8) / 2**30
        print(f"{r['name']:14s} {wall:7.2f} {length(kern) / 1e9:7.2f} {length(only) / 1e9:8.2f} {wall - length(busy) / 1e9:7.2f} {hb:8.2f} {db_:8.2f}  {length(only) / 1e9 / wall:.1%}")


if __name__ == "__main__":
    main()
