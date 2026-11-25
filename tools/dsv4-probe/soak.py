#!/usr/bin/env python3
"""Owner-run soak of a hybrid / layer-major llama-server (plan docs/plans/dsv4-exclusive-expert-tiers-plan.md 12.34, rounds 186 and 189).

Starts the server like npn_equiv.py, then loops one request every --period-s seconds (the gap is idle time: the working-set trim, the cache regrow and the page
cache are exercised between requests). Most requests are NEEDLE requests (a --tokens prompt with the vault code, n_predict --n-predict, greedy); every
--long-every-th request is a LONG-ANSWER request (the open question, n_predict --long-n) so the decode speed and the stall tokens are exercised too. Four different
prompt slices rotate (the host prompt cache never answers for the pass); every prompt is built BEFORE the server starts.

Recorded: <out>.jsonl (one record per request: wall, prompt/decode speed, answer correct, available memory, idle VRAM before the request, AC line), <out>.counters.csv
(typeperf every --sample-s: available memory, paging-file usage, page faults, pages input, modified list, and the server's Private Bytes / Working Set / Handles / Threads),
<out>.log (the server log) and <out>.summary.json (rewritten at every scan, so a Ctrl-C or a crash leaves a verdict of what ran so far).

PASS CONTRACT (fixed before any long run; every item is reported, an item that cannot be evaluated yet is 'n/a' and does not fail):
  1. every needle answer contains the code; every request returned 200; the server is still healthy at the end;
  2. no log line matches the failure patterns (BAD below);
  3. with --lm-prefill in the server args: at least 90% as many 'lm-prefill: pass' log lines as requests (the pass really ran);
  4. wall drift: per prompt slice, the median wall of the last 10% of its needle requests <= 1.25 x the median of its first 10% (the cold first request of a slice is skipped);
  5. decode: the median predicted_per_second of the last 10% of the long requests >= 0.8 x that of the 10%-20% stretch (needs >= 20 long requests);
  6. idle VRAM (nvidia-smi memory.used before each request): median of the last 10% minus median of the 10%-20% stretch <= 100 MiB (needs >= 20 requests: the first requests include the warm-up);
  7. the server's Private Bytes: median of the last 10% of the samples <= 1.10 x the median of the 10%-20% stretch; paging-file usage rises by <= 5 points (needs >= 60 samples).
Exit codes: 0 PASS, 1 FAIL, 2 harness error, 130 interrupted (the summary then covers the requests that ran).

Run it through the GPU mutex wrapper, exactly like the smoke test (TimeoutSeconds is the mutex WAIT, not a kill timer; stop the run with Ctrl-C, the server and typeperf
are in a Job object and die with this process even if the console is closed):

  1. put the server arguments on ONE line in a file, e.g. build/dsv4-probe/soak/run1.args:
       -ngl 99 --cpu-moe -fit off -fa on -np 1 -ub 2048 --cache-ram 0 -t 16 --lm-prefill --lm-prefill-min 64 --ctx-checkpoints 0
  2. powershell -NoProfile -File tools/with-gpu-lock.ps1 -VerdictTag soak-run1 -AllowUnprovenanced -TimeoutSeconds 7200 -Command "python -I tools/dsv4-probe/soak.py --exe C:/path/llama-server.exe --model C:/path/model.gguf --tokens 4000 --ctx 32768 --hours 24 --period-s 900 --out build/dsv4-probe/soak/run1 --server-args-file build/dsv4-probe/soak/run1.args > build/dsv4-probe/soak/run1.txt 2>&1"
  (paths without spaces; the double quotes around the whole -Command string are the only quotes)

Add --hybrid-moe -fitt 1024 to the server args to soak the hybrid decode. Nothing here downloads, kills another process, or changes system settings.
"""
import argparse
import csv
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server_needle as sn  # noqa: E402

BAD = [r"SWITCHED OFF", r"FAILED", r"decline", r"ordinary path", r"illegal", r"CUDA error", r"GGML_ASSERT", r"abort", r"out of memory", r"no room for"]
COUNTERS = [r"\Memory\Available MBytes", r"\Paging File(_Total)\% Usage", r"\Memory\Page Faults/sec", r"\Memory\Pages Input/sec", r"\Memory\Modified Page List Bytes",
            r"\Process(llama-server)\Private Bytes", r"\Process(llama-server)\Working Set", r"\Process(llama-server)\Handle Count", r"\Process(llama-server)\Thread Count"]


def available_mb():
    """Available physical memory in MiB (GlobalMemoryStatusEx, instant; None off Windows)."""
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return round(m.ullAvailPhys / 1048576.0, 1)
    except Exception:
        return None


def ac_line():
    try:
        import ctypes

        class PS(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte), ("BatteryLifePercent", ctypes.c_ubyte), ("SystemStatusFlag", ctypes.c_ubyte),
                        ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]
        s = PS()
        ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
        return {0: "battery", 1: "mains"}.get(s.ACLineStatus, "unknown")
    except Exception:
        return None


def vram_used_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        return float(out[0])
    except Exception:
        return None


def make_job():
    """A Windows Job object that kills its processes when this process ends for ANY reason (Ctrl-C, closed console, crash). Returns a function that adds a process; a no-op elsewhere."""
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        k.CreateJobObjectW.restype = wintypes.HANDLE
        job = k.CreateJobObjectW(None, None)

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong), ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD), ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

        class IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in ("a", "b", "c", "d", "e", "f")]

        class EXT(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
        info = EXT()
        info.BasicLimitInformation.LimitFlags = 0x2000          # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise OSError("SetInformationJobObject failed")

        def add(proc):
            k.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle)))
        return add
    except Exception as e:
        print("soak: no job object (%s): an orphaned server is possible if this process is killed" % e)
        return lambda proc: None


def keep_awake():
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)   # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no sleep while the soak runs
    except Exception:
        pass


def scan_log(path, start=0):
    """Scan only COMPLETE lines (the offset advances to the last newline), so a half-written line is never split."""
    try:
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read()
    except OSError:
        return start, []
    cut = data.rfind(b"\n") + 1
    text = data[:cut].decode("utf-8", errors="replace")
    hits = [l.strip()[:240] for l in text.splitlines() if any(re.search(p, l, re.I) for p in BAD)]
    return start + cut, hits


def med(xs):
    return statistics.median(xs) if xs else None


def base_recent(xs, min_n):
    """(baseline, recent) = the samples in 10%-20% of the run (after the model load and the first requests) and the LAST 10%; None when there are fewer than min_n samples."""
    if len(xs) < min_n:
        return None
    k = max(1, len(xs) // 10)
    return xs[k:2 * k], xs[-k:]


def stamp_epoch(s):
    """typeperf's naive local timestamp "MM/DD/YYYY HH:MM:SS.mmm" -> epoch seconds (the same clock as time.time(); no DST change inside a run is assumed)."""
    try:
        return time.mktime(time.strptime(s.strip().strip('"')[:19], "%m/%d/%Y %H:%M:%S"))
    except ValueError:
        return None


def counters_check(path, after_epoch=0.0):
    """Private Bytes and paging-file drift from the typeperf csv (samples after the server was healthy, so the model load is not in them); n/a when there are too few samples."""
    out = {"private_bytes": "n/a", "paging_file": "n/a"}
    try:
        rows = list(csv.reader(open(path, encoding="utf-8", errors="replace")))
        h0 = next(i for i, r in enumerate(rows) if len(r) > 1 and "PDH-CSV" in r[0])        # typeperf writes a blank line first
        rows = rows[h0:]
        head = rows[0]
        pb = next((i for i, h in enumerate(head) if "Private Bytes" in h), None)
        pf = next((i for i, h in enumerate(head) if "Paging File" in h), None)

        def col(i):
            v = []
            for r in rows[1:]:
                try:
                    ts = stamp_epoch(r[0])
                    if ts is not None and ts < after_epoch:
                        continue
                    v.append(float(r[i]))
                except (ValueError, IndexError):
                    pass
            return v
        if pb is not None:
            v = col(pb)
            br = base_recent(v, 60)
            if br:
                a, b = br
                out["private_bytes"] = {"first": med(a), "last": med(b), "ratio": round(med(b) / med(a), 3) if med(a) else None}
        if pf is not None:
            v = col(pf)
            br = base_recent(v, 60)
            if br:
                a, b = br
                out["paging_file"] = {"first": med(a), "last": med(b), "rise_points": round(med(b) - med(a), 2)}
    except Exception as e:
        out["error"] = str(e)
    return out


def verdict(res, recs, a, pos_log_text, interrupted, rc):
    checks = {}
    needle = [r for r in recs if r["kind"] == "needle"]
    longs = [r for r in recs if r["kind"] == "long"]
    checks["answers"] = (bool(recs) and all(r.get("status") == 200 for r in recs) and all(r["ok"] for r in needle))
    checks["log_scan"] = not res["bad_lines"]
    if "--lm-prefill" in a.server_args:
        n_pass = len(re.findall(r"lm-prefill: pass", pos_log_text))
        checks["pass_ran"] = n_pass >= 0.9 * len(recs)
        res["pass_lines"] = n_pass
    else:
        checks["pass_ran"] = "n/a"
    ratios = {}
    for s in range(4):
        w = [r["wall_s"] for r in needle if r["slice"] == s and "wall_s" in r and "error" not in r]
        if len(w) >= 4:
            w = w[1:]                                   # the first request of a slice is cold
            m = max(1, len(w) // 10)
            ratios[s] = round(med(w[-m:]) / med(w[:m]), 3)
    res["drift_ratio_per_slice"] = ratios
    checks["wall_drift"] = (max(ratios.values()) <= 1.25) if ratios else "n/a"
    pps = [r["predicted_per_second"] for r in longs if r.get("predicted_per_second")]
    br = base_recent(pps, 20)
    if br:
        a_, b_ = br
        res["decode_ratio"] = round(med(b_) / med(a_), 3)
        checks["decode_drift"] = res["decode_ratio"] >= 0.8
    else:
        checks["decode_drift"] = "n/a"
    vr = [r["vram_idle_mib_before"] for r in recs if r.get("vram_idle_mib_before") is not None]
    br = base_recent(vr, 20)
    if br:
        a_, b_ = br
        res["vram_drift_mib"] = round(med(b_) - med(a_), 1)
        checks["vram_drift"] = res["vram_drift_mib"] <= 100
    else:
        checks["vram_drift"] = "n/a"
    c = counters_check(a.out + ".counters.csv", res.get("ready_epoch", 0.0))
    res["counters"] = c
    checks["private_bytes"] = (c["private_bytes"]["ratio"] <= 1.10) if isinstance(c["private_bytes"], dict) and c["private_bytes"]["ratio"] else "n/a"
    checks["paging_file"] = (c["paging_file"]["rise_points"] <= 5) if isinstance(c["paging_file"], dict) else "n/a"
    checks["healthy_at_end"] = bool(res.get("healthy_at_end")) or interrupted
    res["checks"] = checks
    failed = [k for k, v in checks.items() if v is False]
    res["failed_checks"] = failed
    if interrupted:
        res["verdict"] = "INTERRUPTED (the checks cover the requests that ran)"
        return 130
    if rc != 0:
        res["verdict"] = "HARNESS ERROR"
        return 2
    res["verdict"] = "FAIL" if failed else "PASS"
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=4000)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--n-predict", type=int, default=8)
    ap.add_argument("--long-every", type=int, default=4, help="every N-th request is a long-answer request (0 = none)")
    ap.add_argument("--long-n", type=int, default=200)
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--max-requests", type=int, default=0)
    ap.add_argument("--period-s", type=float, default=900.0, help="seconds between the START of two requests (the rest is idle)")
    ap.add_argument("--sample-s", type=int, default=30)
    ap.add_argument("--scan-every", type=int, default=5)
    ap.add_argument("--max-consec-errors", type=int, default=2)
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--server-args", default="")
    ap.add_argument("--server-args-file", default="", help="a text file holding the server arguments on one line (no shell quoting: the wrapper runs the command through cmd.exe, where nested quotes break)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--request-timeout", type=int, default=3600)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.server_args_file:
        a.server_args = (a.server_args + " " + open(a.server_args_file, encoding="utf-8").read().strip()).strip()
    if available_mb() is None:
        print("soak: the available-memory call failed on this machine; refusing to start (the memory columns would be empty)")
        return 2
    step = int(a.tokens * sn.CHARS_PER_TOKEN)
    p_needle = [sn.build_prompt(a.tokens, 0.5, False, offset=s * step) for s in range(4)]      # built BEFORE the server starts: a wrong cwd fails here, not after the model load
    p_long = [sn.build_prompt(a.tokens, 0.5, True, offset=s * step) for s in range(4)]
    add_to_job = make_job()
    keep_awake()
    env = dict(os.environ)
    env["LLAMA_LM_LOG"] = "1"
    logf = open(a.out + ".log", "wb")
    srv = subprocess.Popen([a.exe, "-m", a.model, "--port", str(a.port), "-c", str(a.ctx)] + shlex.split(a.server_args, posix=False), stdout=logf, stderr=subprocess.STDOUT, env=env)
    add_to_job(srv)
    cnt = open(a.out + ".counters.csv", "wb")
    tp = subprocess.Popen(["typeperf"] + COUNTERS + ["-si", str(a.sample_s)], stdout=cnt, stderr=subprocess.DEVNULL)
    add_to_job(tp)
    rec = open(a.out + ".jsonl", "w", encoding="utf-8")
    base = f"http://127.0.0.1:{a.port}"
    res = {"requests": 0, "wrong": 0, "errors": 0, "bad_lines": [], "started_ac_line": ac_line(), "cmd": [a.exe, "-m", a.model, "-c", str(a.ctx)] + shlex.split(a.server_args, posix=False)}
    recs, pos, rc, interrupted, consec = [], 0, 0, False, 0
    t0 = time.time()

    def write_summary():
        logtxt = open(a.out + ".log", "rb").read().decode("utf-8", errors="replace") if os.path.exists(a.out + ".log") else ""
        res["requests"] = len(recs)
        res["wrong"] = sum(1 for r in recs if not r["ok"] and r["kind"] == "needle")
        res["errors"] = sum(1 for r in recs if "error" in r)
        code = verdict(res, recs, a, logtxt, interrupted, rc)
        json.dump(res, open(a.out + ".summary.json", "w", encoding="utf-8"), indent=1)
        return code

    try:
        while True:
            if srv.poll() is not None:
                raise RuntimeError(f"server exited with {srv.returncode} while loading")
            if time.time() - t0 > a.load_timeout:
                raise RuntimeError("server did not become healthy in time")
            try:
                if sn.http(base + "/health", timeout=5)[0] == 200:
                    break
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
                pass
            time.sleep(2)
        t_start = time.time()
        res["ready_epoch"] = t_start
        t_end = t_start + a.hours * 3600
        i = 0
        next_start = time.time()
        while time.time() < t_end and (not a.max_requests or i < a.max_requests):
            if srv.poll() is not None:
                raise RuntimeError(f"server died after {i} requests with {srv.returncode}")
            kind = "long" if (a.long_every and i % a.long_every == a.long_every - 1) else "needle"
            sl = (i + i // 4) % 4                      # not i % 4: with --long-every 4 that would make slice 3 long-only
            r = {"i": i, "kind": kind, "slice": sl, "t": round(time.time() - t_start, 1), "avail_mb_before": available_mb(), "vram_idle_mib_before": vram_used_mib(), "ac_line": ac_line()}
            body = {"prompt": (p_long if kind == "long" else p_needle)[sl], "n_predict": a.long_n if kind == "long" else a.n_predict, "temperature": 0, "cache_prompt": False}
            t1 = time.time()
            try:
                st, d = sn.http(base + "/completion", body, timeout=a.request_timeout)
                tm = d.get("timings", {})
                r.update({"wall_s": round(time.time() - t1, 2), "status": st, "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"), "predicted_n": tm.get("predicted_n"),
                          "predicted_per_second": tm.get("predicted_per_second"), "content": d.get("content", "")[:80],
                          "ok": ("7391" in d.get("content", "")) if kind == "needle" else (tm.get("predicted_n") or 0) >= min(50, a.long_n)})
                consec = 0
            except Exception as e:
                r.update({"wall_s": round(time.time() - t1, 2), "error": str(e), "ok": False})
                consec += 1
            r["avail_mb_after"] = available_mb()
            recs.append(r)
            rec.write(json.dumps(r) + "\n")
            rec.flush()
            i += 1
            if consec >= a.max_consec_errors:
                raise RuntimeError(f"{consec} consecutive request errors: the server is hung or gone")
            if i % a.scan_every == 0:
                pos, hits = scan_log(a.out + ".log", pos)
                res["bad_lines"] += hits
                write_summary()
            next_start += a.period_s
            time.sleep(max(0.0, next_start - time.time()))
        res["healthy_at_end"] = sn.http(base + "/health", timeout=10)[0] == 200
    except KeyboardInterrupt:
        interrupted = True
        print("soak: interrupted; writing the summary of what ran")
    except Exception as e:
        res["error"] = str(e)
        rc = 2
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()
        tp.terminate()
        logf.close()
        cnt.close()
        rec.close()
    pos, hits = scan_log(a.out + ".log", pos)
    res["bad_lines"] = (res["bad_lines"] + hits)[:50]
    code = write_summary()
    print("soak:", res["verdict"], {k: res.get(k) for k in ("requests", "wrong", "errors", "pass_lines", "decode_ratio", "vram_drift_mib")}, "failed:", res["failed_checks"], "bad lines:", len(res["bad_lines"]))
    return code


if __name__ == "__main__":
    sys.exit(main())
