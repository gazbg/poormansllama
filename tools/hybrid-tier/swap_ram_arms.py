#!/usr/bin/env python3
"""Decode arms for the RAM-tier swap on a model larger than RAM: one llama-server session per arm.

  python tools/hybrid-tier/swap_ram_arms.py run --exe EXE --model GGUF --out DIR --order T,P,S,S,P,T   (under tools/with-gpu-lock.ps1)
  python tools/hybrid-tier/swap_ram_arms.py table --out DIR
  python tools/hybrid-tier/swap_ram_arms.py paging --out DIR      where the disk reads of each decode request come from
  python tools/hybrid-tier/swap_ram_arms.py split --out DIR        disk reads of each decode request in its prefill and in its decode

Arms: T = today (experts read through the file mapping), P = engine-owned RAM expert pool (experts stay in RAM while
in VRAM), S = pool with swapping (RAM holds only experts that are not in VRAM; an evicted expert is copied back),
SV = S with every copied-back expert and every published slot compared with the model file (exactness, no timing),
C = stock decode with the experts on the CPU (--cpu-moe -fit off), no hybrid engine,
N = T with the whole expert set page-locked (LLAMA_MOE_HYBRID_PIN_MIB=--pin-mib),
Q = T with a q8_0 KV cache, K = C with a q8_0 KV cache.
Each session: one warm-up request, then the measured ones. Per request the prompt is evaluated first (n_predict 0) and
the decode request reuses it, so its disk reads are those of decoding. Disk bytes are the machine's physical-disk read
counter. stdlib only.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time

# files a session writes into its arm directory; an earlier session's copies are moved aside, never deleted (quarantine_earlier)
SESSION_FILES = ("hybrid.jsonl", "result.json", "server.log", "counters.jsonl", "free_mib.txt")

PROMPTS = [
    "Write a detailed explanation of how a four-stroke engine works, covering the camshaft and the crankshaft.",
    "Write a thread-safe LRU cache in C++17 with time-based expiry and explain every design choice.",
    "Tell a long story about a lighthouse keeper who finds a letter dated fifty years in the future.",
    "Prove that the sum of the first n squares is n(n+1)(2n+1)/6 and show every step of the induction.",
]


def disk_read_bytes():
    cmd = "(Get-CimInstance Win32_PerfRawData_PerfDisk_PhysicalDisk -Filter \"Name='_Total'\").DiskReadBytesPersec"
    out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=60).stdout.strip()
    return int(out)


def config(a, arm, d):
    args = ["-m", a.model, "-c", str(a.ctx), "-np", "1", "-fa", "on", "--swa-full", "--ctx-checkpoints", "0", "--cache-ram", "0"]
    args += ["--cpu-moe", "-ngl", "99", "-fit", "off"] if arm in ("C", "K") else ["--hybrid-moe", "-fitt", str(a.fitt)]
    if arm in ("Q", "K"):
        args += ["-ctk", "q8_0", "-ctv", "q8_0"]
    args += [x for e in a.extra for x in e.split()]
    env = {"LLAMA_MOE_HYBRID_LOG": os.path.join(d, "hybrid.jsonl")}
    if arm == "N":
        env["LLAMA_MOE_HYBRID_PIN_MIB"] = str(a.pin_mib)
    if arm not in ("T", "C", "N", "Q", "K"):
        env["LLAMA_MOE_HYBRID_POOL_MIB"] = str(a.pool_mib)
        env["LLAMA_HYBRID_TRIM_AVAIL_MIB"] = "0"       # a trim would page the pool out
    if arm in ("S", "SV"):
        env["LLAMA_MOE_HYBRID_SWAP"] = "1"
    if arm == "SV":
        env["LLAMA_MOE_HYBRID_SWAP_VERIFY"] = "1"
        env["LLAMA_MOE_HYBRID_PUBLISH_VERIFY"] = "1"
    env.update(dict(kv.split("=", 1) for kv in a.env))
    return {"exe": os.path.abspath(a.exe), "args": args, "env": env}


def last_log(d):
    last = None
    p = os.path.join(d, "hybrid.jsonl")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8", errors="replace"):
            if line.startswith('{"t":'):
                try:
                    last = json.loads(line)
                except ValueError:
                    pass
    return last


def quarantine_earlier(d, names):
    """Move the files of an earlier session in arm directory d into d/_prev-<YYYYmmdd-HHMMSS>/, so that reusing --out never destroys recorded evidence
    (nothing is deleted). Returns that folder, or None when there was nothing to move."""
    found = [f for f in names if os.path.exists(os.path.join(d, f))]
    if not found:
        return None
    base = os.path.join(d, "_prev-" + time.strftime("%Y%m%d-%H%M%S"))
    q, n = base, 1
    while os.path.exists(q):
        q, n = "%s-%d" % (base, n), n + 1
    os.makedirs(q)
    for f in found:
        os.rename(os.path.join(d, f), os.path.join(q, f))
    print("moved %s of an earlier session from %s into %s" % (", ".join(found), d, q), flush=True)
    return q


def readline_timeout(stream, timeout_s):
    """One line of a child's pipe ('' at end of file), or None when none arrives within timeout_s. The read runs on a daemon thread, so a child that
    hangs without printing cannot block this process, which holds the GPU mutex, for longer than the timeout."""
    box = []
    t = threading.Thread(target=lambda: box.append(stream.readline()), daemon=True)
    t.start()
    t.join(max(0.0, timeout_s))
    return box[0] if box else None


def start_ballast(a):
    """A smaller-RAM proxy: LOCKED memory (VirtualLock) held by a helper for the whole session. Returns the process once it holds at least
    --ballast-gib, None (after stopping it) when it holds less, and raises when it prints no 'holding N GiB' line within --ballast-timeout."""
    stop = os.path.abspath(os.path.join(a.out, "ballast.stop"))
    os.makedirs(a.out, exist_ok=True)
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dsv4-probe", "ram_ballast.py")
    ballast = subprocess.Popen([sys.executable, "-I", script, "--gib", str(a.ballast_gib), "--stop-file", stop, "--lock", "--max-seconds", "14400"],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    deadline = time.time() + a.ballast_timeout
    held = None
    while held is None:
        line = readline_timeout(ballast.stdout, deadline - time.time())
        if line is None:
            open(stop, "w").close()
            ballast.terminate()
            ballast.wait(timeout=60)
            raise RuntimeError("REFUSED: the ballast printed no 'holding N GiB' line within %.0f s (--ballast-timeout); it was terminated" % a.ballast_timeout)
        if not line:
            break                                   # it exited without a 'holding' line
        print(line.strip(), flush=True)
        m = re.search(r"holding ([0-9.]+) GiB", line)
        if m:
            held = float(m.group(1))
    # ram_ballast.py takes whole GiB steps, so a fractional request is held as the next whole GiB (7.5 -> 8): require at least the request
    if held is None or held < a.ballast_gib - 0.01:
        open(stop, "w").close()
        try:
            ballast.wait(timeout=60)
        except subprocess.TimeoutExpired:
            ballast.terminate()
            ballast.wait(timeout=60)
        print("REFUSED: the ballast holds %s, %g GiB were asked" % ("nothing" if held is None else "%g GiB" % held, a.ballast_gib), flush=True)
        return None
    if held > a.ballast_gib + 0.01:
        print("note: the ballast holds %g GiB for the %g GiB asked (it takes whole GiB)" % (held, a.ballast_gib), flush=True)
    return ballast


def stop_ballast(a, ballast):
    open(os.path.abspath(os.path.join(a.out, "ballast.stop")), "w").close()
    line = readline_timeout(ballast.stdout, 60)
    print(line.strip() if line else "ballast: %s" % ("no release line within 60 s" if line is None else "had already exited"), flush=True)
    try:
        ballast.wait(timeout=60)
    except subprocess.TimeoutExpired:
        ballast.terminate()
        ballast.wait(timeout=60)
        print("ballast: terminated, it did not exit within 60 s of the stop file", flush=True)


def run(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from server_mt import Server
    import win_paging_counters as wpc

    os.environ.setdefault("SERVER_GRACEFUL_STOP", "0")
    ballast = None
    if a.ballast_gib > 0:
        ballast = start_ballast(a)
        if ballast is None:
            return 3
    try:
        return run_arms(a, wpc, Server)
    finally:
        if ballast:
            stop_ballast(a, ballast)


def run_arms(a, wpc, Server):
    q = wpc.idle_check()
    print("machine before the first arm: reads %.0f MB/s, system cache %.1f GB, available %.1f GB" % (q["read_mb_s"], q["system_cache_gb"], q["available_gb"]), flush=True)
    if not a.allow_noisy and (q["read_mb_s"] > 50 or q["system_cache_gb"] > 8):
        print("REFUSED: something else is reading or holds the file cache; arms would not be comparable (--allow-noisy overrides)")
        return 3
    seen = {}
    for arm in a.order.split(","):
        seen[arm] = seen.get(arm, 0) + 1
        d = os.path.abspath(os.path.join(a.out, "%s%d" % (arm, seen[arm])))
        os.makedirs(d, exist_ok=True)
        quarantine_earlier(d, SESSION_FILES)
        srv = Server(config(a, arm, d), d, a.port)
        res = {"arm": arm, "requests": []}
        sampler = None
        try:
            t0 = time.time()
            srv.start(ready_timeout=1800)
            res["start_s"] = time.time() - t0
            sampler = wpc.Sampler(srv.proc.pid, os.path.join(d, "counters.jsonl"))
            sampler.start()
            prefix = ""
            if a.prefix_file:
                prefix = open(a.prefix_file, encoding="utf-8", errors="replace").read()
                prefix = (prefix[: a.prefix_chars] if a.prefix_chars else prefix) + "\n\n"
            prompts = PROMPTS[: a.requests + 1]
            if a.prompt_file:
                prompts = [open(a.prompt_file, encoding="utf-8", errors="replace").read()] * (a.requests + 1)
            for i, text in enumerate(prompts):
                text = text if a.prompt_file else prefix + text
                body = {"prompt": text, "n_predict": 0, "cache_prompt": True, "temperature": 0.0}
                prompt_ms, prompt_n, cache_n = 0.0, None, None
                if not a.no_prompt_request:
                    st, js = srv.api("/completion", body)
                    if st != 200:
                        raise RuntimeError("prompt request %d: status %s %s" % (i, st, js))
                    prompt_ms = js.get("timings", {}).get("prompt_ms", 0.0)
                    prompt_n, cache_n = js.get("timings", {}).get("prompt_n"), js.get("timings", {}).get("cache_n")
                before, log0 = disk_read_bytes(), last_log(d)
                c0 = wpc.snapshot(srv.proc.pid)
                body["n_predict"] = a.tokens
                body["ignore_eos"] = True
                st, js = srv.api("/completion", body)
                if st != 200:
                    raise RuntimeError("decode request %d: status %s %s" % (i, st, js))
                c1 = wpc.snapshot(srv.proc.pid)
                after, log1 = disk_read_bytes(), last_log(d)
                tm = js.get("timings", {})
                r = {"warmup": i == 0 and not a.no_warmup, "prompt_ms": prompt_ms, "prompt_n": prompt_n, "cache_n": cache_n, "predicted_n": tm.get("predicted_n"), "predicted_ms": tm.get("predicted_ms"),
                     "decode_prompt_n": tm.get("prompt_n"), "decode_prompt_ms": tm.get("prompt_ms"), "decode_cache_n": tm.get("cache_n"), "disk_gb": (after - before) / 1e9, "log_before": log0, "log_after": log1, "counters_before": c0, "counters_after": c1,
                     "text": js.get("content", "")}
                res["requests"].append(r)
                print("%-3s req %d%s: prompt %s new + %s cached in %.1f s, decode request reprocessed %s, %s tokens in %.1f s = %.2f tok/s, disk read %.2f GB" % (
                    arm, i, " (warm-up)" if r["warmup"] else "", prompt_n, cache_n, prompt_ms / 1e3, r["decode_prompt_n"], r["predicted_n"], r["predicted_ms"] / 1e3,
                    1e3 * r["predicted_n"] / r["predicted_ms"], r["disk_gb"]), flush=True)
                json.dump(res, open(os.path.join(d, "result.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        finally:
            if sampler:
                sampler.stop()
            srv.stop()
    return 0


def table(a):
    arms = {}
    for name in sorted(os.listdir(a.out)):
        p = os.path.join(a.out, name, "result.json")
        if os.path.exists(p):
            res = json.load(open(p, encoding="utf-8"))
            arms.setdefault(res["arm"], []).append((name, res))
    med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else sum(sorted(v)[len(v) // 2 - 1: len(v) // 2 + 1]) / 2
    print("%-4s %9s %12s %16s" % ("arm", "requests", "ms/token", "disk MB/token"))
    for arm, runs in arms.items():
        reqs = [r for _, res in runs for r in res["requests"] if not r["warmup"]]
        if not reqs:
            continue
        ms = med([r["predicted_ms"] / r["predicted_n"] for r in reqs])
        mb = med([1e3 * r["disk_gb"] / r["predicted_n"] for r in reqs])
        print("%-4s %9d %12.2f %16.2f" % (arm, len(reqs), ms, mb))
        for name, res in runs:
            print("     %-4s %s" % (name, "  ".join("%.1f ms %.1f MB" % (r["predicted_ms"] / r["predicted_n"], 1e3 * r["disk_gb"] / r["predicted_n"])
                                                    for r in res["requests"] if not r["warmup"])))
    names = {n: res for runs in arms.values() for n, res in runs}
    ref = next((res for n, res in names.items() if res["arm"] == "P"), None)
    if ref:
        for n, res in names.items():
            same = [x["text"] == y["text"] for x, y in zip(ref["requests"], res["requests"])]
            print("text of %-4s equals the first P session in %d of %d requests" % (n, sum(same), len(same)))
    return 0


def paging(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import win_paging_counters as wpc
    print("GB per decode request. disk = physical-disk reads; pool = loads of the engine's RAM pool; file = server file reads; "
          "fault = pages read to resolve hard faults (machine); pf-out = pages written to the paging file")
    print("%-4s %-5s %7s %6s %6s %6s %6s %7s %7s %9s %9s %11s" % (
        "run", "req", "ms/tok", "disk", "pool", "file", "fault", "pf-out", "map-out", "srv-hflt", "pf-used", "priv/ws-priv"))
    for name in sorted(os.listdir(a.out)):
        p = os.path.join(a.out, name, "result.json")
        if not os.path.exists(p):
            continue
        for i, r in enumerate(json.load(open(p, encoding="utf-8"))["requests"]):
            c0, c1 = r["counters_before"], r["counters_after"]
            pages = lambda k: wpc.delta(c0, c1, "sys", k) * wpc.PAGE / 1e9
            pool = ((r["log_after"] or {}).get("pool_read_gb", 0.0) - (r["log_before"] or {}).get("pool_read_gb", 0.0))
            print("%-4s %-5s %7.1f %6.1f %6.1f %6.1f %6.1f %7.2f %7.2f %9d %9.2f %5.1f/%5.1f" % (
                name, "warm" if r["warmup"] else i, r["predicted_ms"] / r["predicted_n"], r["disk_gb"], pool,
                wpc.delta(c0, c1, "proc", "file_read_bytes") / 1e9, pages("page_read_pages"), pages("pagefile_write_pages"), pages("mapped_write_pages"),
                wpc.delta(c0, c1, "proc", "hard_faults"), c1["sys"]["pagefile_used_bytes"] / 1e9,
                c1["proc"]["private_bytes"] / 1e9, c1["proc"]["ws_private_bytes"] / 1e9))
    return 0


def split(a):
    """Per decode request: disk reads in the prefill window (request start + the request's prompt_ms) and in the decode window (the rest), from the ~1 Hz counter series
    (linear interpolation between samples, so each window is +-1 s), with prefill time, decode ms/token, the engine's pool loads and hit rate."""
    def at(series, t):
        if t <= series[0][0]:
            return series[0][1]
        for (t0, v0), (t1, v1) in zip(series, series[1:]):
            if t0 <= t <= t1:
                return v0 + (v1 - v0) * (t - t0) / max(1e-9, t1 - t0)
        return series[-1][1]
    print("GB of physical-disk reads per decode request, split at the end of its prefill (+-1 s: 1 Hz counters)")
    print("%-5s %-5s %8s %9s %8s %9s %7s %9s" % ("run", "req", "prefill", "pf-disk", "ms/tok", "dec-disk", "pool", "avail-min"))
    for name in sorted(os.listdir(a.out)):
        p = os.path.join(a.out, name, "result.json")
        cp = os.path.join(a.out, name, "counters.jsonl")
        if not os.path.exists(p) or not os.path.exists(cp):
            continue
        series, avail = [], []
        for line in open(cp, encoding="utf-8"):
            try:
                c = json.loads(line)
            except ValueError:
                continue
            series.append((c["time"], c["sys"]["io_read_bytes"]))
            avail.append((c["time"], c["sys"]["available_bytes"]))
        if len(series) < 2:
            continue
        for i, r in enumerate(json.load(open(p, encoding="utf-8"))["requests"]):
            t0, t2 = r["counters_before"]["time"], r["counters_after"]["time"]
            t1 = min(t2, t0 + (r.get("decode_prompt_ms") or 0.0) / 1e3)
            pf = (at(series, t1) - at(series, t0)) / 1e9
            dec = (at(series, t2) - at(series, t1)) / 1e9
            la, lb = r["log_after"] or {}, r["log_before"] or {}
            pool = la.get("pool_read_gb", 0.0) - lb.get("pool_read_gb", 0.0)
            amin = min([v for t, v in avail if t0 - 1 <= t <= t2 + 1] or [0]) / 2**30
            print("%-5s %-5s %7.1fs %9.2f %8.2f %9.2f %7.2f %9.1f" % (name, "warm" if r["warmup"] else i, (r.get("decode_prompt_ms") or 0.0) / 1e3, pf,
                                                               r["predicted_ms"] / r["predicted_n"], dec, pool, amin))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--exe", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--order", default="T,P,S,S,P,T")
    r.add_argument("--tokens", type=int, default=200)
    r.add_argument("--requests", type=int, default=3, help="measured requests after the warm-up (at most %d with the built-in prompts, any number with --prompt-file)" % (len(PROMPTS) - 1))
    r.add_argument("--pool-mib", type=int, default=36864)
    r.add_argument("--fitt", type=int, default=1024)
    r.add_argument("--pin-mib", type=int, default=33792)
    r.add_argument("--ctx", type=int, default=8192)
    r.add_argument("--extra", action="append", default=[], help="extra server arguments for every arm (one string, split at spaces)")
    r.add_argument("--prefix-file", help="text put before every prompt")
    r.add_argument("--prefix-chars", type=int, default=0, help="only the first N characters of the prefix file")
    r.add_argument("--prompt-file", help="the whole prompt of every request (instead of prefix + built-in prompts)")
    r.add_argument("--no-prompt-request", action="store_true", help="no separate prompt request: the decode request prefills")
    r.add_argument("--no-warmup", action="store_true", help="the first request is measured too")
    r.add_argument("--env", action="append", default=[], help="extra NAME=VALUE for every arm")
    r.add_argument("--allow-noisy", action="store_true", help="run although the machine reads by itself or holds a large system cache")
    r.add_argument("--port", type=int, default=18080)
    r.add_argument("--ballast-gib", type=float, default=0.0, help="hold this much LOCKED RAM for the whole session (tools/dsv4-probe/ram_ballast.py --lock): a smaller-RAM proxy")
    r.add_argument("--ballast-timeout", type=float, default=600.0, help="seconds to wait for the ballast's 'holding N GiB' line before terminating it (the GPU mutex is held meanwhile)")
    s = sub.add_parser("split")
    s.add_argument("--out", required=True)
    t = sub.add_parser("table")
    t.add_argument("--out", required=True)
    g = sub.add_parser("paging")
    g.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        # checked before any ballast or server starts: PROMPTS[: requests + 1] would silently run fewer requests than asked
        if a.requests < 0:
            r.error("--requests must be >= 0, got %d" % a.requests)
        if not a.prompt_file and a.requests + 1 > len(PROMPTS):
            r.error("--requests %d needs %d prompts, the built-in list has %d (one warm-up + at most %d measured; --prefix-file only prefixes them); "
                    "use --requests <= %d or --prompt-file" % (a.requests, a.requests + 1, len(PROMPTS), len(PROMPTS) - 1, len(PROMPTS) - 1))
    return {"run": run, "table": table, "paging": paging, "split": split}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
