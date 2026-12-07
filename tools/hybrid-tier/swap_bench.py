#!/usr/bin/env python3
"""E1 / E8 of docs/plans/dsv4-exclusive-expert-tiers-plan.md: what does an expert SWAP cost between pinned host memory and VRAM?

An expert is three slices (up, gate, down: ~2.9 MB each, 8.6 MB). A swap moves one expert up (H2D) and one down (D2H). Measured with pinned buffers, expert-sized
copies and two streams (cudart through ctypes; needs the GPU mutex):
  h2d       H2D only, N experts back to back (one stream)
  d2h       D2H only
  seq       swaps one after the other: D2H then H2D, same stream
  conc      swaps with the D2H and the H2D on two streams, started together (the plan's design: opposite directions of the link)
  conc3     the same with every expert as three slice copies instead of one contiguous copy (the real layout in the file / cache)
  pair      the H2D of the newcomer waits (event) for the D2H of the victim that frees its VRAM slot: the order the design needs when there is no spare VRAM slot
usage: python -I tools/hybrid-tier/swap_bench.py [--expert-mb 8.6] [--n 64] [--out FILE]
"""
import argparse
import ctypes
import json
import os
import time

H2D, D2H = 1, 2


def load():
    for p in [os.path.join(os.environ.get("CUDA_PATH", ""), "bin", "cudart64_12.dll"), r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin\cudart64_12.dll"]:
        if os.path.exists(p):
            return ctypes.WinDLL(p)
    raise SystemExit("no cudart")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert-mb", type=float, default=8.6)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="")
    ap.add_argument("--pageable", action="store_true", help="host buffers are ordinary pageable memory instead of cudaHostAlloc (E1b)")
    a = ap.parse_args()
    rt = load()
    vp = ctypes.c_void_p
    rt.cudaHostAlloc.argtypes = [ctypes.POINTER(vp), ctypes.c_size_t, ctypes.c_uint]
    rt.cudaMalloc.argtypes = [ctypes.POINTER(vp), ctypes.c_size_t]
    rt.cudaMemcpyAsync.argtypes = [vp, vp, ctypes.c_size_t, ctypes.c_int, vp]
    rt.cudaStreamCreateWithFlags.argtypes = [ctypes.POINTER(vp), ctypes.c_uint]
    rt.cudaStreamSynchronize.argtypes = [vp]
    rt.cudaEventCreate.argtypes = [ctypes.POINTER(vp)]
    rt.cudaEventRecord.argtypes = [vp, vp]
    rt.cudaStreamWaitEvent.argtypes = [vp, vp, ctypes.c_uint]
    rt.cudaDeviceSynchronize.restype = ctypes.c_int

    eb = int(a.expert_mb * 1e6)
    eb -= eb % 256
    n = a.n
    total = eb * n * 2          # two regions of n experts per side (swap in / swap out)

    keep = []

    def host(sz):
        if a.pageable:
            # ordinary (pageable) committed memory, touched: what a promotion copies from today (a mapped model file), and a RAM tier that is not page-locked
            buf = ctypes.create_string_buffer(sz)
            keep.append(buf)
            return ctypes.addressof(buf)
        p = vp()
        assert rt.cudaHostAlloc(ctypes.byref(p), sz, 0) == 0
        return p.value

    def dev(sz):
        p = vp()
        assert rt.cudaMalloc(ctypes.byref(p), sz) == 0
        return p.value

    h_in, h_out = host(eb * n), host(eb * n)       # RAM tier: experts to move up / room for experts moved down
    d_up, d_dn = dev(eb * n), dev(eb * n)          # VRAM: slots receiving the newcomers / slots holding the victims
    s1, s2 = vp(), vp()
    rt.cudaStreamCreateWithFlags(ctypes.byref(s1), 1)
    rt.cudaStreamCreateWithFlags(ctypes.byref(s2), 1)
    ev = vp()
    rt.cudaEventCreate(ctypes.byref(ev))

    def sync():
        rt.cudaStreamSynchronize(s1)
        rt.cudaStreamSynchronize(s2)

    def timed(fn):
        best = None
        for _ in range(a.reps):
            sync()
            t0 = time.perf_counter()
            fn()
            sync()
            dt = time.perf_counter() - t0
            best = dt if best is None else min(best, dt)
        return best

    def cp(dst, src, nb, kind, s):
        rt.cudaMemcpyAsync(vp(dst), vp(src), nb, kind, s)

    sl = (eb // 3) // 256 * 256         # three slices (the last takes the rest)

    def h2d():
        for i in range(n):
            cp(d_up + i * eb, h_in + i * eb, eb, H2D, s1)

    def d2h():
        for i in range(n):
            cp(h_out + i * eb, d_dn + i * eb, eb, D2H, s1)

    def seq():
        for i in range(n):
            cp(h_out + i * eb, d_dn + i * eb, eb, D2H, s1)
            cp(d_up + i * eb, h_in + i * eb, eb, H2D, s1)

    def conc():
        for i in range(n):
            cp(h_out + i * eb, d_dn + i * eb, eb, D2H, s2)
            cp(d_up + i * eb, h_in + i * eb, eb, H2D, s1)

    def conc3():
        for i in range(n):
            for k in range(3):
                o = k * sl
                nb = sl if k < 2 else eb - 2 * sl
                cp(h_out + i * eb + o, d_dn + i * eb + o, nb, D2H, s2)
                cp(d_up + i * eb + o, h_in + i * eb + o, nb, H2D, s1)

    def pair():
        # the newcomer lands in the slot the victim leaves: H2D (s1) waits for the D2H (s2) of the same slot
        for i in range(n):
            cp(h_out + i * eb, d_dn + i * eb, eb, D2H, s2)
            rt.cudaEventRecord(ev, s2)
            rt.cudaStreamWaitEvent(s1, ev, 0)
            cp(d_dn + i * eb, h_in + i * eb, eb, H2D, s1)

    res = {"expert_bytes": eb, "n": n}
    for name, fn, nexp in [("h2d", h2d, n), ("d2h", d2h, n), ("seq", seq, n), ("conc", conc, n), ("conc3", conc3, n), ("pair", pair, n)]:
        dt = timed(fn)
        per = dt / nexp * 1e3
        moved = eb * nexp * (2 if name in ("seq", "conc", "conc3", "pair") else 1)
        res[name] = {"ms_per_expert_or_swap": round(per, 3), "GBps_total": round(moved / dt / 1e9, 2)}
        print("%-6s %.3f ms per %s, %.2f GB/s moved in total" % (name, per, "swap" if name in ("seq", "conc", "conc3", "pair") else "expert", moved / dt / 1e9), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
