#!/usr/bin/env python3
"""E4 of docs/plans/dsv4-exclusive-expert-tiers-plan.md: how much host memory can be page-locked (cudaHostAlloc), how long it takes, what it does to the
rest of the machine, and whether a host-to-device copy from it still runs at PCIe speed. Needs the GPU mutex (it creates a CUDA context):
  powershell tools/with-gpu-lock.ps1 -Command "python -I tools/hybrid-tier/pin_probe.py --target-gib 56 --out build/dsv4-probe/tier/pin.json" -VerdictTag pin-probe -AllowUnprovenanced

Steps of --step-gib are allocated until --target-gib or the first failure; after every step the physical memory counters are read. At the end the largest block is
copied to the GPU (cudaMemcpy) to time the bandwidth, then everything is freed.
"""
import argparse
import ctypes
import json
import os
import time


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]


def mem():
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return {"total_gib": m.ullTotalPhys / 2**30, "avail_gib": m.ullAvailPhys / 2**30, "load_pct": m.dwMemoryLoad}


def load_cudart():
    for p in [os.path.join(os.environ.get("CUDA_PATH", ""), "bin", "cudart64_12.dll"), r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin\cudart64_12.dll",
              r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\x64\cudart64_13.dll"]:
        if os.path.exists(p):
            return ctypes.WinDLL(p), p
    raise SystemExit("no cudart found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-gib", type=float, default=56)
    ap.add_argument("--step-gib", type=float, default=2)
    ap.add_argument("--out", default="")
    ap.add_argument("--hold-s", type=float, default=5.0)
    ap.add_argument("--min-avail-gib", type=float, default=6.0, help="stop before the available physical memory would drop below this (the machine stays usable)")
    a = ap.parse_args()
    rt, path = load_cudart()
    rt.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
    rt.cudaFreeHost.argtypes = [ctypes.c_void_p]
    rt.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    rt.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    rt.cudaFree.argtypes = [ctypes.c_void_p]
    rt.cudaDeviceSynchronize.restype = ctypes.c_int
    res = {"cudart": path, "start": mem(), "steps": []}
    print("start", res["start"], flush=True)
    held = []
    total = 0.0
    step = int(a.step_gib * 2**30)
    t_all = time.time()
    while total < a.target_gib:
        if mem()["avail_gib"] - a.step_gib < a.min_avail_gib:
            res["stopped_by_floor_gib"] = total
            print("stopping at %.0f GiB: the next step would leave less than %.1f GiB available" % (total, a.min_avail_gib), flush=True)
            break
        p = ctypes.c_void_p()
        t0 = time.time()
        r = rt.cudaHostAlloc(ctypes.byref(p), step, 0)
        dt = time.time() - t0
        m = mem()
        if r != 0:
            res["failed_at_gib"] = total
            res["error"] = int(r)
            print("cudaHostAlloc failed at %.1f GiB held, error %d, memory %s" % (total, r, m), flush=True)
            break
        held.append(p.value)
        total += a.step_gib
        res["steps"].append({"held_gib": total, "alloc_s": round(dt, 3), **m})
        print("pinned %.0f GiB ok (%.2f s for this step) avail %.1f GiB load %d%%" % (total, dt, m["avail_gib"], m["load_pct"]), flush=True)
    res["held_gib"] = total
    res["alloc_total_s"] = round(time.time() - t_all, 2)
    if held:
        dev = ctypes.c_void_p()
        nb = 256 << 20
        if rt.cudaMalloc(ctypes.byref(dev), nb) == 0:
            # the first and the last block: H2D and D2H bandwidth from pinned memory
            for label, ptr in (("first", held[0]), ("last", held[-1])):
                rt.cudaMemcpy(dev, ctypes.c_void_p(ptr), nb, 1)       # warm up
                rt.cudaDeviceSynchronize()
                t0 = time.time()
                for _ in range(8):
                    rt.cudaMemcpy(dev, ctypes.c_void_p(ptr), nb, 1)
                rt.cudaDeviceSynchronize()
                h2d = 8 * nb / (time.time() - t0) / 1e9
                t0 = time.time()
                for _ in range(8):
                    rt.cudaMemcpy(ctypes.c_void_p(ptr), dev, nb, 2)
                rt.cudaDeviceSynchronize()
                d2h = 8 * nb / (time.time() - t0) / 1e9
                res["bw_" + label] = {"h2d_GBps": round(h2d, 2), "d2h_GBps": round(d2h, 2)}
                print("%s block: H2D %.2f GB/s, D2H %.2f GB/s" % (label, h2d, d2h), flush=True)
            rt.cudaFree(dev)
    time.sleep(a.hold_s)
    res["end_while_held"] = mem()
    for p in held:
        rt.cudaFreeHost(ctypes.c_void_p(p))
    time.sleep(1.0)
    res["after_free"] = mem()
    print("held %.0f GiB; after free %s" % (total, res["after_free"]), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
