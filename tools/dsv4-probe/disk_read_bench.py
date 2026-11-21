#!/usr/bin/env python3
"""DeepSeek-V4 disk probe, step 2: what does this disk really deliver for expert-shaped reads?

Windows only (ctypes, no dependencies).  Uses the expert extents that gguf_extents.py wrote and issues the
reads a disk-backed expert tier would issue, with FILE_FLAG_NO_BUFFERING so the OS cache cannot flatter the
result:

  expert    random (layer, expert): the gate, up and down slices are read as THREE reads (their banks are not
            adjacent in the file), qd = number of threads reading different experts at once
  seq       one long sequential stream in 8 MiB reads
  rand4k    random 4 KiB reads (the page size an mmap fault asks for)
  mmap-seq  first touch of a cold range through a plain memory mapping, one touch per 4 KiB page (what the
            stock engine does when a tensor lives in a model that does not fit in RAM)
  mmap-rand first touch of random cold 4 KiB pages through a mapping

Every number is wall-clock for the stated work; nothing is extrapolated.  The disk is whatever the files sit on.
"""
import argparse
import ctypes
import json
import mmap
import os
import random
import statistics
import sys
import threading
import time
from ctypes import wintypes
from concurrent.futures import ThreadPoolExecutor

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
k32.CreateFileW.restype = wintypes.HANDLE
k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.c_void_p, wintypes.DWORD]
k32.SetFilePointerEx.restype = wintypes.BOOL
k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
k32.ReadFile.restype = wintypes.BOOL
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.CloseHandle.argtypes = [wintypes.HANDLE]

INVALID = ctypes.c_void_p(-1).value
NO_BUF = 0x20000000
A4K = 4096
tls = threading.local()


def align_down(x, a=A4K):
    return x // a * a


def align_up(x, a=A4K):
    return (x + a - 1) // a * a


def handle(path):
    cache = getattr(tls, "h", None)
    if cache is None:
        cache = tls.h = {}
    h = cache.get(path)
    if h is None:
        h = k32.CreateFileW(path, 0x80000000, 1, None, 3, NO_BUF, None)
        if h is None or h == INVALID:
            raise OSError("CreateFileW %s: %d" % (path, ctypes.get_last_error()))
        cache[path] = h
    return h


def buf(n):
    b = getattr(tls, "b", None)
    if b is None or tls.bn < n:
        tls.bn = align_up(n) + A4K
        b = tls.b = k32.VirtualAlloc(None, tls.bn, 0x3000, 0x04)
    return b


def read_at(path, off, n):
    """Unbuffered read of [off, off+n); returns bytes actually transferred (aligned)."""
    o = align_down(off)
    ln = align_up(off + n) - o
    h = handle(path)
    if not k32.SetFilePointerEx(h, o, None, 0):
        raise OSError("seek: %d" % ctypes.get_last_error())
    got = wintypes.DWORD(0)
    if not k32.ReadFile(h, buf(ln), ln, ctypes.byref(got), None):
        raise OSError("ReadFile %s@%d+%d: %d" % (path, o, ln, ctypes.get_last_error()))
    return got.value


def pick_experts(ext, count, rng, layers=None):
    """-> list of [(path, off, n) x3] for random experts."""
    facts = ext["facts"]
    n_exp = facts["n_expert"]
    base = os.path.dirname(ext["files"][0])
    banks = ext["banks"]
    # partial downloads: a layer whose banks straddle a missing shard has fewer than 3 kinds
    ls = [int(k) for k in banks if len(banks[k]) == 3] if layers is None else layers
    out = []
    for _ in range(count):
        il = rng.choice(ls)
        e = rng.randrange(n_exp)
        three = []
        for kind in ("gate", "up", "down"):
            b = banks[str(il)][kind]
            sl = b["bytes"] // n_exp
            three.append((os.path.join(base, b["file"]), b["abs"] + e * sl, sl))
        out.append(three)
    return out


def run_pool(fn, items, qd):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=qd) as ex:
        res = list(ex.map(fn, items))
    return time.perf_counter() - t0, res


def bench_expert(ext, qd, n, rng):
    items = pick_experts(ext, n, rng)

    def one(three):
        t = time.perf_counter()
        tot = 0
        for p, o, ln in three:
            tot += read_at(p, o, ln)
        return time.perf_counter() - t, tot

    wall, res = run_pool(one, items, qd)
    tot = sum(r[1] for r in res)
    lat = sorted(r[0] * 1000 for r in res)
    return {"qd": qd, "experts": n, "wall_s": round(wall, 3), "MB_s": round(tot / wall / 1e6),
            "ms_per_expert_wall": round(wall / n * 1000, 2), "lat_p50_ms": round(statistics.median(lat), 2),
            "lat_p95_ms": round(lat[int(len(lat) * .95) - 1], 2), "MB_per_expert": round(tot / n / 1e6, 2)}


def bench_seq(path, size, rng, mib=2048, chunk=8 << 20, qd=1):
    start = align_down(rng.randrange(0, max(1, size - mib * (1 << 20))), 1 << 20)
    chunks = [(path, start + i * chunk, chunk) for i in range(mib * (1 << 20) // chunk)]
    wall, res = run_pool(lambda c: read_at(*c), chunks, qd)
    return {"qd": qd, "MiB": mib, "chunk_MiB": chunk >> 20, "wall_s": round(wall, 3), "MB_s": round(sum(res) / wall / 1e6)}


def bench_rand4k(path, size, rng, n, qd):
    offs = [(path, align_down(rng.randrange(0, size - 8192)), 4096) for _ in range(n)]
    wall, res = run_pool(lambda c: read_at(*c), offs, qd)
    return {"qd": qd, "reads": n, "wall_s": round(wall, 3), "IOPS": round(n / wall), "MB_s": round(sum(res) / wall / 1e6, 1)}


def bench_mmap_seq(path, size, rng, mib=256):
    start = align_down(rng.randrange(0, size - mib * (1 << 20)), 1 << 20)
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        t0 = time.perf_counter()
        s = 0
        for o in range(start, start + mib * (1 << 20), A4K):
            s += mm[o]
        wall = time.perf_counter() - t0
        mm.close()
    return {"MiB": mib, "wall_s": round(wall, 3), "MB_s": round(mib * (1 << 20) / wall / 1e6, 1)}


def bench_mmap_rand(path, size, rng, n=2000):
    pages = [align_down(rng.randrange(0, size - 8192)) for _ in range(n)]
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        t0 = time.perf_counter()
        s = 0
        for o in pages:
            s += mm[o]
        wall = time.perf_counter() - t0
        mm.close()
    return {"pages": n, "wall_s": round(wall, 3), "IOPS": round(n / wall), "MB_s": round(n * A4K / wall / 1e6, 2)}


_maps = {}


def _map(path):
    """One shared copy-on-write mapping per file (never written; ACCESS_COPY only gives ctypes a buffer address)."""
    m = _maps.get(path)
    if m is None:
        k32.CreateFileMappingW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.LPCWSTR]
        k32.CreateFileMappingW.restype = wintypes.HANDLE
        k32.MapViewOfFile.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, ctypes.c_size_t]
        k32.MapViewOfFile.restype = ctypes.c_void_p
        fh = k32.CreateFileW(path, 0x80000000, 1, None, 3, 0, None)   # buffered handle: this is the mmap path
        if fh is None or fh == INVALID:
            raise OSError("CreateFileW %s: %d" % (path, ctypes.get_last_error()))
        mh = k32.CreateFileMappingW(fh, None, 0x02, 0, 0, None)        # PAGE_READONLY
        if not mh:
            raise OSError("CreateFileMapping: %d" % ctypes.get_last_error())
        addr = k32.MapViewOfFile(mh, 0x04, 0, 0, 0)                    # FILE_MAP_READ, whole file
        if not addr:
            raise OSError("MapViewOfFile: %d" % ctypes.get_last_error())
        m = _maps[path] = (fh, mh, addr)
    return m[2]


def bench_mmap_expert(ext, threads, n, rng):
    """First touch of random experts through a memory mapping: ctypes.memmove runs the page faults with the GIL
    released, so `threads` experts fault in parallel the way the CPU team's threads do in the stock engine."""
    items = pick_experts(ext, n, rng)
    for three in items:
        for p, _, _ in three:
            _map(p)

    def one(three):
        if getattr(tls, "dst", None) is None:
            tls.dst = ctypes.create_string_buffer(16 << 20)
        t = time.perf_counter()
        tot = 0
        for p, o, ln in three:
            ctypes.memmove(tls.dst, _map(p) + o, ln)
            tot += ln
        return time.perf_counter() - t, tot

    wall, res = run_pool(one, items, threads)
    tot = sum(r[1] for r in res)
    lat = sorted(r[0] * 1000 for r in res)
    return {"threads": threads, "experts": n, "wall_s": round(wall, 3), "MB_s": round(tot / wall / 1e6),
            "ms_per_expert_wall": round(wall / n * 1000, 2), "lat_p50_ms": round(statistics.median(lat), 2),
            "lat_p95_ms": round(lat[int(len(lat) * .95) - 1], 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mmap-expert-only", action="store_true")
    ap.add_argument("--extents", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--experts", type=int, default=240, help="experts per expert-bench point (240 = one token)")
    ap.add_argument("--qd", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip-mmap", action="store_true")
    a = ap.parse_args()

    ext = json.load(open(a.extents))
    rng = random.Random(a.seed)
    big = max(ext["files"], key=os.path.getsize)
    size = os.path.getsize(big)
    res = {"disk_file": big, "file_GiB": round(size / 2**30, 1), "seed": a.seed}
    print("file", big, "%.1f GiB" % (size / 2**30), flush=True)

    if a.mmap_expert_only:
        res["mmap_expert"] = []
        for th in a.qd:
            r = bench_mmap_expert(ext, th, a.experts, rng)
            res["mmap_expert"].append(r)
            print("mmap-expert", r, flush=True)
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)
            print("wrote", a.out)
        return

    # mmap first: it must see cold pages, and the unbuffered tests below never populate the cache
    if not a.skip_mmap:
        res["mmap_seq"] = bench_mmap_seq(big, size, rng)
        print("mmap-seq   ", res["mmap_seq"], flush=True)
        res["mmap_rand"] = bench_mmap_rand(big, size, rng)
        print("mmap-rand  ", res["mmap_rand"], flush=True)

    res["seq"] = []
    for qd in (1, 4):
        r = bench_seq(big, size, rng, qd=qd)
        res["seq"].append(r)
        print("seq        ", r, flush=True)

    res["rand4k"] = []
    for qd in (1, 32):
        r = bench_rand4k(big, size, rng, 4000 if qd == 1 else 20000, qd)
        res["rand4k"].append(r)
        print("rand4k     ", r, flush=True)

    res["expert"] = []
    for qd in a.qd:
        r = bench_expert(ext, qd, a.experts, rng)
        res["expert"].append(r)
        print("expert     ", r, flush=True)

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
