#!/usr/bin/env python3
"""Read a kernel ETW trace (etw_capture2.ps1) and answer the pre-registered readings R1-R4 for each post-pass FREEZE (a lean host request >= 1 s) it contains (plan 12.34, rounds 192/193).
Host-only, no administrator rights: it consumes the .etl through the Windows ETW consumer API (OpenTraceW / ProcessTrace) with ctypes, because tracerpt cannot decode context switches.

  python -I tools/dsv4-probe/etw_freeze.py --tag p193-etw --etl build/dsv4-probe/etw2/freeze-w1-*.etl [more .etl]       (run from the repo root; --tag = the harness run under build/dsv4-probe/srv)

The freeze windows come from the server log ("lean request ... took N ms", N >= 1000) mapped to wall-clock time through the harness json (request 1 start + the pass-1 end), accurate to about 1 s;
inside the trace the window is then refined to the waits of the server's ACTIVE threads (>= 20% CPU in the 1.5 s before). Readings:
  R1  llama-server active threads with ONE wait spanning >= 50% of the freeze, and their wait reasons;
  R2  who readied the longest-blocked one at the freeze end (process, thread), and the modules of that thread's profile samples in the 200 ms before;
  R3  hard faults of server threads inside the freeze (count, total service time);
  R4  CPU profile samples of ALL CPUs by module during the freeze against the 1 s before it (idle excluded).
"""
import argparse
import bisect
import collections
import ctypes
import glob
import json
import re
import struct
import sys
from ctypes import wintypes

WAIT = ["Executive", "FreePage", "PageIn", "PoolAllocation", "DelayExecution", "Suspended", "UserRequest", "WrExecutive", "WrFreePage", "WrPageIn", "WrPoolAllocation", "WrDelayExecution", "WrSuspended",
        "WrUserRequest", "WrEventPair", "WrQueue", "WrLpcReceive", "WrLpcReply", "WrVirtualMemory", "WrPageOut", "WrRendezvous", "WrKeyedEvent", "WrTerminated", "WrProcessInSwap", "WrCpuRateControl",
        "WrCalloutStack", "WrKernel", "WrResource", "WrPushLock", "WrMutex", "WrQuantumEnd", "WrDispatchInt", "WrPreempted", "WrYieldExecution", "WrFastMutex", "WrGuardedMutex", "WrRundown",
        "WrAlertByThreadId", "WrDeferredPreempt", "WrPhysicalFault", "WrIoRing", "WrMdlCache"]


class GUID(ctypes.Structure):
    _fields_ = [("d1", ctypes.c_uint32), ("d2", ctypes.c_uint16), ("d3", ctypes.c_uint16), ("d4", ctypes.c_ubyte * 8)]


class EVENT_DESCRIPTOR(ctypes.Structure):
    _fields_ = [("Id", ctypes.c_uint16), ("Version", ctypes.c_ubyte), ("Channel", ctypes.c_ubyte), ("Level", ctypes.c_ubyte), ("Opcode", ctypes.c_ubyte), ("Task", ctypes.c_uint16), ("Keyword", ctypes.c_uint64)]


class EVENT_HEADER(ctypes.Structure):
    _fields_ = [("Size", ctypes.c_uint16), ("HeaderType", ctypes.c_uint16), ("Flags", ctypes.c_uint16), ("EventProperty", ctypes.c_uint16), ("ThreadId", ctypes.c_uint32), ("ProcessId", ctypes.c_uint32),
                ("TimeStamp", ctypes.c_int64), ("ProviderId", GUID), ("Desc", EVENT_DESCRIPTOR), ("ProcessorTime", ctypes.c_uint64), ("ActivityId", GUID)]


class EVENT_RECORD(ctypes.Structure):
    _fields_ = [("Header", EVENT_HEADER), ("ProcessorIndex", ctypes.c_uint16), ("LoggerId", ctypes.c_uint16), ("ExtendedDataCount", ctypes.c_uint16), ("UserDataLength", ctypes.c_uint16),
                ("ExtendedData", ctypes.c_void_p), ("UserData", ctypes.c_void_p), ("UserContext", ctypes.c_void_p)]


CALLBACK = ctypes.WINFUNCTYPE(None, ctypes.POINTER(EVENT_RECORD))


class EVENT_TRACE_LOGFILEW(ctypes.Structure):
    _fields_ = [("LogFileName", ctypes.c_wchar_p), ("LoggerName", ctypes.c_wchar_p), ("CurrentTime", ctypes.c_int64), ("BuffersRead", ctypes.c_uint32), ("ProcessTraceMode", ctypes.c_uint32),
                ("CurrentEvent", ctypes.c_ubyte * 88), ("LogfileHeader", ctypes.c_ubyte * 280), ("BufferCallback", ctypes.c_void_p), ("BufferSize", ctypes.c_uint32), ("Filled", ctypes.c_uint32),
                ("EventsLost", ctypes.c_uint32), ("EventRecordCallback", CALLBACK), ("IsKernelTrace", ctypes.c_uint32), ("Context", ctypes.c_void_p)]


assert ctypes.sizeof(EVENT_HEADER) == 80 and ctypes.sizeof(EVENT_RECORD) == 112
G = {0x3d6fa8d0: "Process", 0x3d6fa8d1: "Thread", 0x3d6fa8d3: "PageFault", 0x3d6fa8d4: "DiskIo", 0x2cb15d1d: "Image", 0xce1dbfb4: "PerfInfo"}
EPOCH = 116444736000000000


def read_etl(path):
    D = {"cs": [], "ready": [], "sample": [], "hf": [], "images": [], "tpid": {}, "pname": {}, "tstart": {}, "first": None, "last": None, "n": 0}

    def cb(p):
        r = p.contents
        h = r.Header
        cls = G.get(h.ProviderId.d1)
        if cls is None:
            return
        op = h.Desc.Opcode
        t = (h.TimeStamp - EPOCH) / 1e7
        D["n"] += 1
        if D["first"] is None:
            D["first"] = t
        D["last"] = t
        n = r.UserDataLength
        if cls == "Thread":
            if op == 36 and n >= 20:        # CSwitch
                b = ctypes.string_at(r.UserData, 20)
                new, old = struct.unpack_from("<II", b, 0)
                reason, state = b[12], b[14]
                D["cs"].append((t, r.ProcessorIndex & 0xFF, new, old, reason, state))
            elif op == 50 and n >= 4:       # ReadyThread
                D["ready"].append((t, r.ProcessorIndex & 0xFF, struct.unpack_from("<I", ctypes.string_at(r.UserData, 4))[0]))
            elif op in (1, 3, 4) and n >= 8:
                pid, tid = struct.unpack_from("<II", ctypes.string_at(r.UserData, 8))
                D["tpid"][tid] = pid
                if n >= 56:
                    D["tstart"][tid] = struct.unpack_from("<Q", ctypes.string_at(r.UserData, 56), 48)[0]
        elif cls == "PerfInfo" and op == 46 and n >= 12:
            b = ctypes.string_at(r.UserData, 12)
            ip, tid = struct.unpack_from("<QI", b)
            D["sample"].append((t, r.ProcessorIndex & 0xFF, ip, tid))
        elif cls == "PageFault" and op == 32 and n >= 40:
            b = ctypes.string_at(r.UserData, 40)
            init = struct.unpack_from("<q", b, 0)[0]          # raw trace clock (QPC, 10 MHz), NOT system time: calibrated after reading
            tid, bytes_ = struct.unpack_from("<II", b, 32)
            D["hf"].append((init / 1e7, t, tid, bytes_))
        elif cls == "Process" and op in (1, 3, 4) and n >= 24:
            b = ctypes.string_at(r.UserData, n)
            pid = struct.unpack_from("<I", b, 8)[0]
            m = re.search(rb"([A-Za-z0-9_.\-]+\.exe)\x00", b[24:])
            if m:
                D["pname"][pid] = m.group(1).decode()
        elif cls == "Image" and op in (2, 3, 4, 10) and n > 56:
            b = ctypes.string_at(r.UserData, n)
            base, size = struct.unpack_from("<QQ", b, 0)
            pid = struct.unpack_from("<I", b, 16)[0]
            name = b[56:].decode("utf-16-le", errors="ignore").split("\x00")[0]
            D["images"].append((base, size, pid, name.rsplit("\\", 1)[-1].lower()))

    adv = ctypes.windll.advapi32
    adv.OpenTraceW.restype = ctypes.c_uint64
    adv.OpenTraceW.argtypes = [ctypes.POINTER(EVENT_TRACE_LOGFILEW)]
    adv.ProcessTrace.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    adv.CloseTrace.argtypes = [ctypes.c_uint64]
    lf = EVENT_TRACE_LOGFILEW()
    lf.LogFileName = path
    lf.ProcessTraceMode = 0x10000000            # PROCESS_TRACE_MODE_EVENT_RECORD (timestamps stay system time)
    fn = CALLBACK(cb)
    lf.EventRecordCallback = fn
    h = adv.OpenTraceW(ctypes.byref(lf))
    if h in (0xFFFFFFFFFFFFFFFF, 0xFFFFFFFF):
        raise OSError("OpenTraceW failed: %d" % ctypes.GetLastError())
    handle = ctypes.c_uint64(h)
    rc = adv.ProcessTrace(ctypes.byref(handle), 1, None, None)
    adv.CloseTrace(h)
    if rc not in (0, 1223):
        raise OSError("ProcessTrace failed: %d" % rc)
    if D["hf"]:
        base = min(t - i for i, t, _, _ in D["hf"])                 # offset raw clock -> system time = the fastest fault of the trace (a few microseconds)
        D["hf"] = [(i + base, t, tid, b) for i, t, tid, b in D["hf"]]
        D["hf_max_s"] = max(t - i for i, t, _, _ in D["hf"])
    return D


class Exports:
    """Nearest function start from the PE's .pdata, named when an export starts there (no symbol file: internal functions show as sub_<rva>)."""
    def __init__(self, path):
        b = open(path, "rb").read()
        pe = struct.unpack_from("<I", b, 0x3C)[0]
        nsec = struct.unpack_from("<H", b, pe + 6)[0]
        optsz = struct.unpack_from("<H", b, pe + 20)[0]
        opt = pe + 24
        dirs = opt + 112
        secs = [struct.unpack_from("<IIII", b, opt + optsz + 40 * i + 8) for i in range(nsec)]   # (vsize, vaddr, rawsize, rawptr)
        def off(rva):
            for vs, va, rs, rp in secs:
                if va <= rva < va + max(vs, rs):
                    return rp + rva - va
            return None
        er, es = struct.unpack_from("<II", b, dirs)
        pr, ps = struct.unpack_from("<II", b, dirs + 8 * 3)
        self.names = {}
        if er:
            o = off(er)
            nf, nn, af, an, ao = struct.unpack_from("<IIIII", b, o + 20)
            for i in range(nn):
                nr = struct.unpack_from("<I", b, off(an) + 4 * i)[0]
                od = struct.unpack_from("<H", b, off(ao) + 2 * i)[0]
                fr = struct.unpack_from("<I", b, off(af) + 4 * od)[0]
                e = b.index(bytes(1), off(nr))
                self.names[fr] = b[off(nr):e].decode("ascii", "replace")
        o = off(pr)
        self.starts = sorted(struct.unpack_from("<I", b, o + 12 * i)[0] for i in range(ps // 12))

    def name(self, rva):
        i = bisect.bisect_right(self.starts, rva) - 1
        if i < 0:
            return "?"
        s = self.starts[i]
        return self.names.get(s, "sub_%x" % s)


_EXP = {}


def symbol(mods, ip):
    """module!function for an instruction pointer (kernel images from System32, drivers when the file is there)."""
    L = mods.k if ip >= 0xFFFF000000000000 else mods.u
    i = bisect.bisect_right(L, (ip, 1 << 64, "")) - 1
    if i < 0 or not (L[i][0] <= ip < L[i][1]):
        return mods.of(ip)
    base, _, name = L[i]
    if name not in _EXP:
        _EXP[name] = None
        for d in ("C:/Windows/System32/", "C:/Windows/System32/drivers/"):
            try:
                _EXP[name] = Exports(d + name)
                break
            except OSError:
                pass
    return name + "!" + _EXP[name].name(ip - base) if _EXP[name] else name


class Modules:
    def __init__(self, images, spid):
        self.k, self.u = [], []
        seen = set()
        for base, size, pid, name in images:
            key = (base, pid)
            if key in seen:
                continue
            seen.add(key)
            if base >= 0xFFFF000000000000:
                self.k.append((base, base + size, name))
            elif pid == spid:
                self.u.append((base, base + size, name))
        self.k.sort()
        self.u.sort()

    def of(self, ip):
        L = self.k if ip >= 0xFFFF000000000000 else self.u
        i = bisect.bisect_right(L, (ip, 1 << 64, "")) - 1
        if i >= 0 and L[i][0] <= ip < L[i][1]:
            return L[i][2]
        return "?kernel" if ip >= 0xFFFF000000000000 else "?user-other"


def freezes_from_run(tag):
    base = "build/dsv4-probe/srv/" + tag
    d = json.load(open(base + ".json"))
    log = open(base + ".log", "rb").read().decode("utf-8", "replace").splitlines()

    def ts(s):
        m = re.match(r"(\d+)\.(\d+)\.(\d+)\.(\d+)", s)
        return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 1e3 + int(m.group(4)) / 1e6
    pass_end = next(ts(l) for l in log if "lm-prefill: pass 1:" in l)
    r1 = d["requests"][0]
    off = r1["t_start"] - (pass_end - r1["prompt_ms"] / 1000.0)        # epoch = log time + off (about +-1 s)
    out = []
    for l in log:
        m = re.search(r"lean request #(\d+) took ([0-9.]+) ms", l)
        if m and float(m.group(2)) >= 1000:
            out.append({"req": int(m.group(1)), "dur": float(m.group(2)) / 1000.0, "end": ts(l) + off})
    return out


def analyze(D, fz, verbose):
    spids = [p for p, n in D["pname"].items() if n.lower() == "llama-server.exe"]
    if not spids:
        print("  no llama-server.exe process in the trace")
        return
    spid = spids[0]
    sthr = {t for t, p in D["tpid"].items() if p == spid}
    mods = Modules(D["images"], spid)
    # waits of server threads: from a switch-out with state Waiting (5) to the next switch-in
    out_at, waits, run_iv, in_at = {}, collections.defaultdict(list), collections.defaultdict(list), {}
    for t, cpu, new, old, reason, state in D["cs"]:
        if old in sthr:
            if old in in_at:
                run_iv[old].append((in_at.pop(old), t))
            if state == 5:
                out_at[old] = (t, reason)
        if new in sthr:
            in_at[new] = t
            if new in out_at:
                t0, rs = out_at.pop(new)
                waits[new].append((t0, t, rs))
    for tid, (t0, rs) in out_at.items():
        waits[tid].append((t0, D["last"], rs))
    end_est, dur = fz["end"], fz["dur"]
    # active threads: >= 20% CPU in the 1.5 s before the estimated start
    s0 = end_est - dur
    active = []
    for tid, iv in run_iv.items():
        busy = sum(max(0.0, min(b, s0 - 0.2) - max(a, s0 - 1.7)) for a, b in iv)
        if busy >= 0.3:
            active.append(tid)
    # refine the window: the longest wait of an active thread that ends within 2 s of the estimate and lasts >= 0.5 x dur
    cand = []
    for tid in active:
        for a, b, rs in waits.get(tid, []):
            if b - a >= 0.5 * dur and abs(b - end_est) <= 2.0:
                cand.append((b - a, a, b, rs, tid))
    cand.sort(reverse=True)
    if cand:
        _, a0, b0, _, _ = cand[0]
        w0, w1 = a0, b0
    else:
        w0, w1 = s0, end_est
    print("  freeze lean #%d: log %.2f s long; window in trace %.3f .. %.3f (%.2f s, %s); %d active server threads" % (
        fz["req"], dur, w0 - D["first"], w1 - D["first"], w1 - w0, "from a blocked thread" if cand else "ESTIMATE ONLY", len(active)))
    # R1
    r1 = []
    for tid in active:
        best = max(((min(b, w1) - max(a, w0), rs, a, b) for a, b, rs in waits.get(tid, []) if min(b, w1) > max(a, w0)), default=None)
        if best and best[0] >= 0.5 * (w1 - w0):
            r1.append((best[0], tid, best[1], best[2], best[3]))
    r1.sort(reverse=True)
    reasons = collections.Counter(WAIT[x[2]] if x[2] < len(WAIT) else str(x[2]) for x in r1)
    ran = {tid: sum(max(0.0, min(b, w1) - max(a, w0)) for a, b in run_iv.get(tid, [])) / (w1 - w0) for tid in active}
    print("  R1 active threads blocked >= 50%% of the freeze: %d of %d; wait reasons %s" % (len(r1), len(active), dict(reasons)))
    print("     active threads' CPU share during the freeze: %s" % sorted((round(v, 2) for v in ran.values()), reverse=True))
    # per-thread table (not part of R1-R4): CPU share, CPUs, and where each active thread's samples are during the freeze
    smp = collections.defaultdict(list)
    for t_, c_, ip, tid_ in D["sample"]:
        if tid_ in sthr and w0 <= t_ <= w1:
            smp[tid_].append((c_, ip))
    rows = []
    for tid in active:
        s = smp.get(tid, [])
        m = collections.Counter(mods.of(ip) for _, ip in s)
        cpus = collections.Counter(c for c, _ in s).most_common(2)
        kern = sum(v for k, v in m.items() if k.endswith(".sys") or k in ("ntoskrnl.exe", "hal.dll", "?kernel"))
        rows.append((kern / max(1, len(s)), tid, len(s), cpus, m.most_common(3), s))
    rows.sort(reverse=True, key=lambda x: x[0])
    print("  threads (kernel share first): tid cpu-share samples cpus modules")
    for k_, tid, n_, cpus, mm, s in rows[:5]:
        print("     %6d run %.2f n %5d cpus %s %s" % (tid, ran.get(tid, 0.0), n_, cpus, mm))
        if k_ > 0.5:
            fn = collections.Counter(symbol(mods, ip) for _, ip in s)
            print("            top kernel functions: %s" % fn.most_common(6))
    print("     other active threads: kernel share %s" % [round(x[0], 2) for x in rows[5:]])
    # R3
    hf = [(a, b, tid) for a, b, tid, _ in D["hf"] if tid in sthr and b >= w0 and a <= w1]
    hf_t = sum(min(b, w1) - max(a, w0) for a, b, _ in hf)
    blocked = {x[1] for x in r1}
    hf_blk = sum(min(b, w1) - max(a, w0) for a, b, tid in hf if tid in blocked)
    longest = max((b - a for a, b, _ in hf), default=0.0)
    print("  R3 hard faults of server threads inside the freeze: %d, total %.3f s, longest %.3f s; on blocked threads %.3f s (= %.0f%% of the freeze x blocked threads)" % (
        len(hf), hf_t, longest, hf_blk, 100.0 * hf_blk / ((w1 - w0) * max(1, len(blocked)))))
    # per-thread-on-CPU timeline for readier attribution
    cpu_cur = collections.defaultdict(list)
    for t, cpu, new, old, reason, state in D["cs"]:
        cpu_cur[cpu].append((t, new))

    def running_on(cpu, t):
        L = cpu_cur.get(cpu, [])
        i = bisect.bisect_right(L, (t, 1 << 33)) - 1
        return L[i][1] if i >= 0 else None

    def pname(tid):
        p = D["tpid"].get(tid)
        return "%s(pid %s)" % (D["pname"].get(p, "System" if p == 4 else "?"), p)
    samples_t = [s[0] for s in D["sample"]]

    def samples(a, b):
        return D["sample"][bisect.bisect_left(samples_t, a):bisect.bisect_right(samples_t, b)]
    # R2
    for k, (length, tid, rs, a, b) in enumerate(r1[:6]):
        rd = [(t, cpu) for t, cpu, rt in D["ready"] if rt == tid and a < t <= b + 0.001]
        if rd:
            t, cpu = rd[-1]
            who = running_on(cpu, t)
            ms = collections.Counter(mods.of(ip) for ts_, c_, ip, st in samples(t - 0.2, t) if st == who and who != 0)
            print("  R2 blocked thread %d (%s %.2f s, reason %s): readied %.1f ms before it ran, by tid %s %s on CPU %d; that thread's samples in the 200 ms before: %s" % (
                tid, "wait", b - a, WAIT[rs] if rs < len(WAIT) else rs, (b - t) * 1000, who, pname(who) if who else "-", cpu, ms.most_common(4)))
        else:
            print("  R2 blocked thread %d (wait %.2f s, reason %s): no ReadyThread seen" % (tid, b - a, WAIT[rs] if rs < len(WAIT) else rs))
    # R4
    def prof(a, b):
        c = collections.Counter(mods.of(ip) for t_, c_, ip, tid_ in samples(a, b) if tid_ != 0)
        return c, sum(c.values())
    during, nd = prof(w0 + 0.01, w1 - 0.01)
    before, nb = prof(w0 - 1.0, w0 - 0.01)
    fmt = lambda c, n, d: ", ".join("%s %.0f%% (%.2f cores)" % (m, 100.0 * v / max(1, n), v / 1000.0 / d) for m, v in c.most_common(7))
    print("  R4 non-idle samples DURING (%.2f cores): %s" % (nd / 1000.0 / max(0.001, w1 - w0), fmt(during, nd, w1 - w0)))
    print("     non-idle samples 1 s BEFORE (%.2f cores): %s" % (nb / 1000.0 / 0.99, fmt(before, nb, 0.99)))
    # who burns CPU during the freeze, by process
    proc = collections.Counter(D["pname"].get(D["tpid"].get(tid_), "System" if D["tpid"].get(tid_) == 4 else "?") for t_, c_, ip, tid_ in samples(w0, w1) if tid_ != 0)
    print("     processes sampled during the freeze: %s" % proc.most_common(6))
    # system-thread activity that overlaps the freeze: hard faults by any thread, and the longest-running System threads with their modules
    sysc = collections.Counter(tid_ for t_, c_, ip, tid_ in samples(w0, w1) if D["tpid"].get(tid_) == 4)
    for tid_, v in sysc.most_common(3):
        ms = collections.Counter(mods.of(ip) for t2, c2, ip, st in samples(w0, w1) if st == tid_)
        print("     System thread %d: %.2f s of CPU during the freeze: %s" % (tid_, v / 1000.0, ms.most_common(4)))
        st_ = D["tstart"].get(tid_)
        ips = [ip for t2, c2, ip, st in samples(w0, w1) if st == tid_]
        print("        start routine %s; functions: %s" % (symbol(mods, st_) if st_ else "?", collections.Counter(symbol(mods, ip) for ip in ips).most_common(8)))
        bins = [sum(1 for t2, c2, ip, st in samples(w0 - 1.0 + 0.25 * k, w0 - 0.75 + 0.25 * k) if st == tid_) / 250.0 for k in range(int((w1 - w0 + 2.0) / 0.25))]
        print("        CPU share per 0.25 s from 1 s before the freeze to 1 s after: %s" % [round(x, 1) for x in bins])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--etl", nargs="+", required=True)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    fz = freezes_from_run(a.tag)
    print("freezes in the log (>= 1 s host requests):", [(f["req"], round(f["dur"], 2)) for f in fz])
    paths = []
    for p in a.etl:
        paths += sorted(glob.glob(p)) or [p]
    for p in paths:
        D = read_etl(p)
        print("== %s: %d kernel events, %.1f s, %d context switches, %d samples, %d hard faults" % (p.replace("\\", "/").split("/")[-1], D["n"], D["last"] - D["first"], len(D["cs"]), len(D["sample"]), len(D["hf"])))
        inside = [f for f in fz if D["first"] + 1.0 <= f["end"] - f["dur"] and f["end"] <= D["last"] + 1.0]
        if not inside:
            print("  no freeze inside this trace")
        for f in inside:
            analyze(D, f, a.verbose)


if __name__ == "__main__":
    main()
