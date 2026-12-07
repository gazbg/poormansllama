#!/usr/bin/env python3
"""DeepSeek-V4.1 disk probe: how fast can a layer-major sweep read WHOLE expert banks?

A layer-major prefill reads each layer's three expert banks once per prompt (1.1-1.5 GB
each in V4.1 IQ1_M).  This reads whole banks, unbuffered (FILE_FLAG_NO_BUFFERING, so the
page cache is bypassed and the numbers are device numbers), cut into `chunk` pieces that
`qd` threads pull from a shared list, and prints GB/s plus the implied time for all 40
layers (123 GiB) from the measured rate.  Only layers whose three banks are in the
extent table are used (a partial download has fewer).

  python bank_sweep_bench.py --extents extents-v41.json --layers 4 --chunk-mib 16 64 --qd 1 2 4 8
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import disk_read_bench as d  # noqa: E402


def bank_chunks(ext, layers, chunk):
    base = os.path.dirname(ext["files"][0])
    out = []
    total = 0
    for il in layers:
        for kind in ("gate", "up", "down"):
            b = ext["banks"][str(il)][kind]
            p = os.path.join(base, b["file"])
            off, left = b["abs"], b["bytes"]
            while left > 0:
                n = min(chunk, left)
                out.append((p, off, n))
                off += n
                left -= n
                total += n
    return out, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extents", required=True)
    ap.add_argument("--layers", type=int, default=4, help="complete layers to read per point")
    ap.add_argument("--chunk-mib", type=int, nargs="+", default=[16, 64])
    ap.add_argument("--qd", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    ext = json.load(open(a.extents))
    full = sorted(int(k) for k, v in ext["banks"].items() if len(v) == 3)
    # spread the sample over the layers present: different banks, different file regions
    step = max(1, len(full) // a.layers)
    layers = full[::step][: a.layers]
    allbytes = sum(b["bytes"] for v in ext["banks"].values() for b in v.values())
    res = {"layers": layers, "points": []}
    print("layers", layers, "of", len(full), "complete; expert bytes in table %.1f GiB" % (allbytes / 2**30), flush=True)
    for chunk_mib in a.chunk_mib:
        for qd in a.qd:
            items, total = bank_chunks(ext, layers, chunk_mib << 20)
            t0 = time.perf_counter()
            wall, got = d.run_pool(lambda it: d.read_at(*it), items, qd)
            gbs = total / wall / 1e9
            r = {"chunk_MiB": chunk_mib, "qd": qd, "MB": round(total / 1e6), "wall_s": round(wall, 3),
                 "GB_s": round(gbs, 2), "sweep_123GiB_s": round(123.1 * 2**30 / 1e9 / gbs, 1)}
            res["points"].append(r)
            print(r, flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
