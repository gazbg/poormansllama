#!/usr/bin/env python3
"""Windows paging and process I/O counters through ntdll (no admin, stdlib only).

System: pages read from disk to resolve hard faults (paging file and mapped files), pages written to the paging file
("dirty" pages), pages written back to mapped files, available and committed memory, paging file use.
One process: hard faults, page faults, private bytes, private working set, working set, bytes read with file reads.

  python tools/hybrid-tier/win_paging_counters.py [PID]     print one snapshot (own process by default)
"""
import ctypes
import json
import os
import struct
import sys
import threading
import time

PAGE = 4096
_nt = ctypes.WinDLL("ntdll")
_nt.NtQuerySystemInformation.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)]
_nt.NtQuerySystemInformation.restype = ctypes.c_long

_LENGTH_MISMATCH = -1073741820      # 0xC0000004


def _query(cls, size):
    while True:
        buf = ctypes.create_string_buffer(size)
        need = ctypes.c_ulong(0)
        st = _nt.NtQuerySystemInformation(cls, buf, size, ctypes.byref(need))
        if st == _LENGTH_MISMATCH:
            size = max(size * 2, need.value + 65536)
            continue
        if st != 0:
            raise OSError("NtQuerySystemInformation(%d) failed: 0x%08X" % (cls, st & 0xFFFFFFFF))
        return buf


def system_counters():
    # SYSTEM_PERFORMANCE_INFORMATION: four LARGE_INTEGERs, then ULONGs
    # the class wants the exact structure size on some builds: ask for it first
    need = ctypes.c_ulong(0)
    probe = ctypes.create_string_buffer(8)
    _nt.NtQuerySystemInformation(2, probe, 8, ctypes.byref(need))
    buf = _query(2, need.value or 1024)
    u32 = lambda off: struct.unpack_from("<I", buf, off)[0]
    out = {
        "io_read_bytes": struct.unpack_from("<q", buf, 8)[0],
        "available_bytes": u32(44) * PAGE,
        "committed_bytes": u32(48) * PAGE,
        "commit_limit_bytes": u32(52) * PAGE,
        "page_read_pages": u32(80),
        "page_read_ios": u32(84),
        "pagefile_write_pages": u32(96),
        "pagefile_write_ios": u32(100),
        "mapped_write_pages": u32(104),
    }
    pf = _query(18, 4096)
    off, total, used, peak = 0, 0, 0, 0
    while True:
        nxt, t, u, p = struct.unpack_from("<IIII", pf, off)
        total, used, peak = total + t, used + u, peak + p
        if nxt == 0:
            break
        off += nxt
    out.update(pagefile_size_bytes=total * PAGE, pagefile_used_bytes=used * PAGE, pagefile_peak_bytes=peak * PAGE)
    out["system_cache_bytes"] = struct.unpack_from("<Q", _query(21, 128), 0)[0]       # working set of the system file cache
    return out


def idle_check(seconds=5.0):
    """what the machine reads by itself: MB/s (hard-fault pages plus file reads) and the system cache working set"""
    a = system_counters()
    time.sleep(seconds)
    b = system_counters()
    pages = (b["page_read_pages"] - a["page_read_pages"]) % (1 << 32)
    return {"read_mb_s": (pages * PAGE + b["io_read_bytes"] - a["io_read_bytes"]) / 1e6 / seconds,
            "system_cache_gb": b["system_cache_bytes"] / 1e9, "available_gb": b["available_bytes"] / 1e9}


def process_counters(pid):
    # SYSTEM_PROCESS_INFORMATION, x64 layout
    buf = _query(5, 1 << 20)
    off = 0
    while True:
        nxt = struct.unpack_from("<I", buf, off)[0]
        if struct.unpack_from("<Q", buf, off + 80)[0] == pid:
            q = lambda o: struct.unpack_from("<Q", buf, off + o)[0]
            u = lambda o: struct.unpack_from("<I", buf, off + o)[0]
            return {
                "ws_private_bytes": q(8),
                "hard_faults": u(16),
                "page_faults": u(128),
                "ws_bytes": q(144),
                "private_bytes": q(200),
                "file_read_bytes": q(232),
            }
        if nxt == 0:
            return None
        off += nxt


def snapshot(pid):
    return {"time": time.time(), "sys": system_counters(), "proc": process_counters(pid)}


def delta(a, b, group, name):
    """b - a of a cumulative counter; the 32-bit ones wrap"""
    d = b[group][name] - a[group][name]
    if d < 0 and (name.endswith("_pages") or name.endswith("_ios") or name.endswith("_faults")):
        d += 1 << 32
    return d


class Sampler(threading.Thread):
    def __init__(self, pid, path, period=1.0):
        super().__init__(daemon=True)
        self.pid, self.path, self.period = pid, path, period
        self.done = threading.Event()

    def run(self):
        with open(self.path, "w", encoding="utf-8") as f:
            while not self.done.wait(self.period):
                try:
                    s = snapshot(self.pid)
                except OSError as e:
                    s = {"time": time.time(), "error": str(e)}
                f.write(json.dumps(s) + "\n")
                f.flush()

    def stop(self):
        self.done.set()
        self.join(timeout=10)


if __name__ == "__main__":
    print(json.dumps(snapshot(int(sys.argv[1]) if len(sys.argv) > 1 else os.getpid()), indent=1))
