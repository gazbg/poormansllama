#!/usr/bin/env python3
"""Hold N GiB of committed, touched RAM until a stop file appears: a stand-in for 'the owner's applications are open' in a memory-pressure measurement.

  python -I tools/dsv4-probe/ram_ballast.py --gib 20 --stop-file build/dsv4-probe/ballast.stop

It only takes the memory (it is not locked: Windows may page it out under pressure, which is also what happens to a real application). It prints one line when the memory is held
and one when it ends. Never run it with a size that leaves the machine below ~6 GiB available (--min-avail-gib enforces that).
"""
import argparse
import ctypes
import os
import time


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]


def avail_gib():
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 2**30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gib", type=float, required=True)
    ap.add_argument("--stop-file", required=True)
    ap.add_argument("--min-avail-gib", type=float, default=6.0)
    ap.add_argument("--max-seconds", type=float, default=7200.0)
    a = ap.parse_args()
    if os.path.exists(a.stop_file):
        os.remove(a.stop_file)
    held = []
    step = 1 << 30
    got = 0.0
    while got < a.gib:
        if avail_gib() - 1.0 < a.min_avail_gib:
            print("ballast: stopping at %.0f GiB, the next GiB would leave less than %.1f GiB available" % (got, a.min_avail_gib), flush=True)
            break
        b = bytearray(step)
        for off in range(0, step, 4096):
            b[off] = 1
        held.append(b)
        got += 1.0
    print("ballast: holding %.0f GiB, %.1f GiB available" % (got, avail_gib()), flush=True)
    t0 = time.time()
    while not os.path.exists(a.stop_file) and time.time() - t0 < a.max_seconds:
        time.sleep(1.0)
    print("ballast: released after %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
