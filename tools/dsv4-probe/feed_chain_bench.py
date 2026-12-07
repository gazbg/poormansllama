#!/usr/bin/env python3
"""DeepSeek-V4.1 feed-chain probe: NVMe -> pinned host buffer -> VRAM, for whole expert banks.

The layer-major sweep needs each layer's three banks (1.1-1.5 GB each) on the device once per
prompt.  The fork's feed worker copies from the mmap'd tensor (a page-fault read path).  This
measures the alternative chain: unbuffered reads straight into cudaHostAlloc'd (pinned) chunks,
each chunk handed to a cudaMemcpyAsync as soon as it lands.

Three numbers per point, so the bottleneck is named, not guessed:
  disk-only   reads into the pinned chunks, no copy
  h2d-only    copies one pinned chunk to the device repeatedly (the PCIe ceiling)
  chain       reads + copies pipelined (what a sweep would see)

Needs CUDA: run it through tools/with-gpu-lock.ps1.  A copy lands in a scratch device buffer
that is freed at the end; nothing is kept.

  python feed_chain_bench.py --extents extents-v41.json --layers 3 --chunk-mib 64 --qd 4 --out out.json
"""
import argparse
import ctypes
import json
import os
import queue
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import disk_read_bench as d  # noqa: E402
from bank_sweep_bench import bank_chunks  # noqa: E402

CUDART = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\x64\cudart64_13.dll"
rt = ctypes.WinDLL(CUDART)
rt.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
rt.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
rt.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
rt.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
rt.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
rt.cudaFree.argtypes = [ctypes.c_void_p]
rt.cudaFreeHost.argtypes = [ctypes.c_void_p]
H2D = 1


def ck(r, what):
    if r != 0:
        raise RuntimeError("%s failed: cuda error %d" % (what, r))


def read_into(path, off, n, dst):
    """Unbuffered read of [off, off+n) into the pinned buffer at dst (n is chunk-aligned except the tail)."""
    o = d.align_down(off)
    ln = d.align_up(off + n) - o
    h = d.handle(path)
    if not d.k32.SetFilePointerEx(h, o, None, 0):
        raise OSError("seek")
    got = d.wintypes.DWORD(0)
    if not d.k32.ReadFile(h, dst, ln, ctypes.byref(got), None):
        raise OSError("ReadFile %d" % ctypes.get_last_error())
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extents", required=True)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--chunk-mib", type=int, default=64)
    ap.add_argument("--qd", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    ext = json.load(open(a.extents))
    full = sorted(int(k) for k, v in ext["banks"].items() if len(v) == 3)
    step = max(1, len(full) // a.layers)
    layers = full[::step][: a.layers]
    chunk = a.chunk_mib << 20
    items, total = bank_chunks(ext, layers, chunk)
    nbuf = a.qd * 2
    slot = chunk + 2 * d.A4K
    pinned = []
    for _ in range(nbuf):
        p = ctypes.c_void_p()
        ck(rt.cudaHostAlloc(ctypes.byref(p), slot, 0), "cudaHostAlloc")
        pinned.append(p.value)
    dev = ctypes.c_void_p()
    ck(rt.cudaMalloc(ctypes.byref(dev), slot), "cudaMalloc")
    stream = ctypes.c_void_p()
    ck(rt.cudaStreamCreate(ctypes.byref(stream)), "cudaStreamCreate")
    res = {"layers": layers, "chunk_MiB": a.chunk_mib, "qd": a.qd, "bytes": total}
    print("layers", layers, "bytes %.2f GB" % (total / 1e9), "chunk", a.chunk_mib, "MiB", "qd", a.qd, flush=True)

    # h2d only: the same pinned chunk to the device, len(items) times
    t0 = time.perf_counter()
    for it in items:
        ck(rt.cudaMemcpyAsync(dev, pinned[0], it[2], H2D, stream), "h2d")
    ck(rt.cudaStreamSynchronize(stream), "sync")
    w = time.perf_counter() - t0
    res["h2d_only_GB_s"] = round(total / w / 1e9, 2)
    print("h2d-only   %.2f GB/s" % res["h2d_only_GB_s"], flush=True)

    free_q = queue.Queue()
    for p in pinned:
        free_q.put(p)

    def run(copy):
        q = queue.Queue()
        err = []

        def reader(sub):
            try:
                for it in sub:
                    p = free_q.get()
                    read_into(it[0], it[1], it[2], p)
                    q.put((p, it[2]))
            except Exception as e:  # noqa: BLE001
                err.append(e)
                q.put(None)

        subs = [items[i::a.qd] for i in range(a.qd)]
        ths = [threading.Thread(target=reader, args=(s,)) for s in subs]
        t = time.perf_counter()
        for th in ths:
            th.start()
        done = 0
        while done < len(items):
            r = q.get()
            if r is None:
                raise err[0]
            p, n = r
            if copy:
                ck(rt.cudaMemcpyAsync(dev, p, n, H2D, stream), "h2d")
                ck(rt.cudaStreamSynchronize(stream), "sync")
            free_q.put(p)
            done += 1
        for th in ths:
            th.join()
        return time.perf_counter() - t

    w = run(False)
    res["disk_only_GB_s"] = round(total / w / 1e9, 2)
    print("disk-only  %.2f GB/s" % res["disk_only_GB_s"], flush=True)
    w = run(True)
    res["chain_GB_s"] = round(total / w / 1e9, 2)
    res["chain_sweep_123GiB_s"] = round(123.1 * 2**30 / 1e9 / res["chain_GB_s"], 1)
    print("chain      %.2f GB/s  -> 123.1 GiB sweep %.1f s" % (res["chain_GB_s"], res["chain_sweep_123GiB_s"]), flush=True)

    ck(rt.cudaFree(dev), "free")
    for p in pinned:
        ck(rt.cudaFreeHost(ctypes.c_void_p(p)), "freehost")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
        print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
