#!/usr/bin/env python3
"""Sample a process at 10-20 Hz without administrator rights: the machine's available memory, the process' working set, page-fault and hard-fault counters, and for every thread its scheduler state and WAIT REASON
(NtQuerySystemInformation, SystemProcessInformation). Used to find out what the threads of llama-server wait for during a decode stall (plan 12.21).

  python -I tools/dsv4-probe/thread_sampler.py --name llama-server.exe --out build/dsv4-probe/srv/<tag>.threads.jsonl --stop-file <file> --hz 20

One JSON line per sample: t (epoch seconds), avail (MiB), ws (bytes), prv (private bytes), pf (page faults, cumulative), hf (hard faults, cumulative), run (threads running or ready),
wr ({wait reason: number of waiting threads}), top (the up to 6 threads in a memory wait as [tid, reason]). Waits until the process exists; stops when the stop file exists or the process is gone.
Wait reasons (KWAIT_REASON): 0 Executive, 1 FreePage, 2 PageIn, 3 PoolAllocation, 4 DelayExecution, 5 Suspended, 6 UserRequest, 7 WrExecutive, 8 WrFreePage, 9 WrPageIn, 10 WrPoolAllocation, 11 WrDelayExecution,
12 WrSuspended, 13 WrUserRequest, 14 WrEventPair, 15 WrQueue, 16 WrLpcReceive, 17 WrLpcReply, 18 WrVirtualMemory, 19 WrPageOut, 20 WrRendezvous.
"""
import argparse
import ctypes
import json
import os
import struct
import sys
import time
from ctypes import wintypes

ntdll = ctypes.WinDLL("ntdll")
kernel32 = ctypes.WinDLL("kernel32")
ntdll.NtQuerySystemInformation.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)]
ntdll.NtQuerySystemInformation.restype = ctypes.c_long


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]


def avail_mib():
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys // 1048576


STATUS_INFO_LENGTH_MISMATCH = -1073741820  # 0xC0000004 as a signed long
buf = ctypes.create_string_buffer(1 << 21)


def snapshot():
    global buf
    while True:
        need = ctypes.c_ulong(0)
        st = ntdll.NtQuerySystemInformation(5, buf, len(buf), ctypes.byref(need))
        if st == STATUS_INFO_LENGTH_MISMATCH or st == -1073741820:
            buf = ctypes.create_string_buffer(max(len(buf) * 2, need.value + (1 << 16)))
            continue
        if st != 0:
            raise OSError("NtQuerySystemInformation failed: 0x%08x" % (st & 0xffffffff))
        return buf.raw[:need.value] if need.value else buf.raw


def find(raw, name):
    """yield the SYSTEM_PROCESS_INFORMATION entry (offset) of every process whose image name equals `name`"""
    off = 0
    n = len(raw)
    name_l = name.lower()
    while off + 256 <= n:
        nxt, nthreads = struct.unpack_from("<II", raw, off)
        ln, _mx = struct.unpack_from("<HH", raw, off + 56)
        bufp = struct.unpack_from("<Q", raw, off + 64)[0]
        img = ""
        if ln and bufp:
            try:
                img = ctypes.wstring_at(bufp, ln // 2)
            except Exception:
                img = ""
        if img.lower() == name_l:
            yield off
        if nxt == 0:
            break
        off += nxt


def sample(raw, off):
    nthreads = struct.unpack_from("<I", raw, off + 4)[0]
    hf = struct.unpack_from("<I", raw, off + 16)[0]
    pf = struct.unpack_from("<I", raw, off + 128)[0]
    ws = struct.unpack_from("<Q", raw, off + 144)[0]
    prv = struct.unpack_from("<Q", raw, off + 200)[0]
    run = 0
    wr = {}
    top = []
    for i in range(nthreads):
        to = off + 256 + i * 80
        wait_ms = struct.unpack_from("<I", raw, to + 24)[0]
        tid = struct.unpack_from("<Q", raw, to + 48)[0]
        state = struct.unpack_from("<I", raw, to + 68)[0]
        reason = struct.unpack_from("<I", raw, to + 72)[0]
        if state in (1, 2, 3, 7):
            run += 1
        elif state == 5:
            wr[reason] = wr.get(reason, 0) + 1
            if reason in (1, 2, 8, 9, 18, 19) and len(top) < 6:      # the memory waits only (WaitTime is an absolute tick count, not a duration: it is not recorded)
                top.append([int(tid), int(reason)])
    return {"ws": ws, "prv": prv, "pf": pf, "hf": hf, "run": run, "wr": wr, "top": top}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="llama-server.exe")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--wait-s", type=float, default=900.0, help="how long to wait for the process to appear")
    a = ap.parse_args()
    period = 1.0 / max(0.5, a.hz)
    t_wait = time.time()
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        seen = False
        while True:
            if a.stop_file and os.path.exists(a.stop_file):
                break
            t = time.time()
            try:
                raw = snapshot()
                offs = list(find(raw, a.name))
            except OSError as e:
                print("sampler:", e, file=sys.stderr)
                time.sleep(period)
                continue
            if offs:
                seen = True
                rec = sample(raw, offs[0])
                rec["t"] = round(t, 3)
                rec["avail"] = int(avail_mib())
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                n += 1
                if n % 200 == 0:
                    f.flush()
            else:
                if seen:
                    break
                if t - t_wait > a.wait_s:
                    break
            dt = period - (time.time() - t)
            if dt > 0:
                time.sleep(dt)
    print("sampler: %d samples" % n)


if __name__ == "__main__":
    main()
