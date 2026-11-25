#!/usr/bin/env python3
"""Owner-run soak of a hybrid / layer-major llama-server (plan docs/plans/dsv4-exclusive-expert-tiers-plan.md 12.34, round 186).

Starts the server like npn_equiv.py, then loops: one needle request (a --tokens prompt with the vault code, n_predict --n-predict, greedy) every --period-s seconds
(the gap is idle time, so the working-set trim, the cache regrow and the page cache are exercised between requests), for --hours hours or --max-requests requests.
Every request is recorded in <out>.jsonl (wall, prompt/decode speed, answer correct, available memory before and after). A background `typeperf` samples the
memory counters every --sample-s seconds into <out>.counters.csv. At the end (and every --scan-every requests) the server log is scanned for the failure
patterns of the plan; the exit code is 0 only if every answer was right, the server stayed up and no failure pattern was found.

  python -I tools/dsv4-probe/soak.py --exe <llama-server.exe> --model <gguf> --tokens 4000 --ctx 32768 --hours 24 --period-s 900 \
      --out build/dsv4-probe/soak/run1 --server-args "-ngl 99 --cpu-moe -fit off -fa on -np 1 -ub 2048 --cache-ram 0 -t 16 --lm-prefill --hybrid-moe"

Expected pass criteria (stated BEFORE the run, 12.34 round 186): all answers contain the code; no log line matches BAD; the request wall of the last 10% of the
requests is within +25% of the first 10% (no drift); the paging-file counter does not grow by more than 5 points; the server is still healthy at the end.
Run it as the owner, with the GPU mutex (tools/with-gpu-lock.ps1) held for the whole run. Nothing here downloads, kills another process, or changes system settings.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server_needle as sn  # noqa: E402

BAD = [r"SWITCHED OFF", r"FAILED", r"decline", r"ordinary path", r"illegal", r"CUDA error", r"GGML_ASSERT", r"abort", r"out of memory", r"no room for"]
COUNTERS = [r"\Memory\Available MBytes", r"\Paging File(_Total)\% Usage", r"\Memory\Page Faults/sec", r"\Memory\Pages Input/sec", r"\Memory\Modified Page List Bytes"]


def scan_log(path, start=0):
    try:
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read()
    except OSError:
        return start, []
    text = data.decode("utf-8", errors="replace")
    hits = [l.strip()[:240] for l in text.splitlines() if any(re.search(p, l, re.I) for p in BAD)]
    return start + len(data), hits


def available_mb():
    try:
        out = subprocess.run(["typeperf", COUNTERS[0], "-sc", "1"], capture_output=True, text=True, timeout=20).stdout
        for line in out.splitlines():
            m = re.findall(r'"([0-9.]+)"\s*$', line.strip())      # the sample row: "timestamp","value" (the timestamp has slashes, so only the value matches)
            if m:
                return float(m[0])
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=4000)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--n-predict", type=int, default=8)
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--max-requests", type=int, default=0)
    ap.add_argument("--period-s", type=float, default=900.0, help="seconds between the START of two requests (the rest is idle)")
    ap.add_argument("--sample-s", type=int, default=30)
    ap.add_argument("--scan-every", type=int, default=5)
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--server-args", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--request-timeout", type=int, default=3600)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    env = dict(os.environ)
    env["LLAMA_LM_LOG"] = "1"
    logf = open(a.out + ".log", "wb")
    srv = subprocess.Popen([a.exe, "-m", a.model, "--port", str(a.port), "-c", str(a.ctx)] + shlex.split(a.server_args, posix=False), stdout=logf, stderr=subprocess.STDOUT, env=env)
    cnt = open(a.out + ".counters.csv", "wb")
    tp = subprocess.Popen(["typeperf"] + COUNTERS + ["-si", str(a.sample_s)], stdout=cnt, stderr=subprocess.DEVNULL)
    rec = open(a.out + ".jsonl", "w", encoding="utf-8")
    base = f"http://127.0.0.1:{a.port}"
    res = {"requests": 0, "wrong": 0, "errors": 0, "bad_lines": [], "walls": []}
    pos, rc = 0, 0
    try:
        t0 = time.time()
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
        step = int(a.tokens * sn.CHARS_PER_TOKEN)
        t_end = time.time() + a.hours * 3600
        i = 0
        next_start = time.time()
        while time.time() < t_end and (not a.max_requests or i < a.max_requests):
            if srv.poll() is not None:
                raise RuntimeError(f"server died after {i} requests with {srv.returncode}")
            prompt = sn.build_prompt(a.tokens, 0.5, False, offset=(i % 4) * step)     # four different slices, so the prompt cache never answers for the pass
            mem0 = available_mb()
            t1 = time.time()
            r = {"i": i, "t": round(t1 - t0, 1), "avail_mb_before": mem0}
            try:
                st, d = sn.http(base + "/completion", {"prompt": prompt, "n_predict": a.n_predict, "temperature": 0, "cache_prompt": False}, timeout=a.request_timeout)
                tm = d.get("timings", {})
                r.update({"wall_s": round(time.time() - t1, 2), "status": st, "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"), "predicted_per_second": tm.get("predicted_per_second"),
                          "content": d.get("content", "")[:80], "ok": "7391" in d.get("content", "")})
            except Exception as e:
                r.update({"wall_s": round(time.time() - t1, 2), "error": str(e), "ok": False})
                res["errors"] += 1
            r["avail_mb_after"] = available_mb()
            res["requests"] += 1
            res["wrong"] += 0 if r["ok"] else 1
            if "wall_s" in r and "error" not in r:
                res["walls"].append(r["wall_s"])
            rec.write(json.dumps(r) + "\n")
            rec.flush()
            i += 1
            if i % a.scan_every == 0:
                pos, hits = scan_log(a.out + ".log", pos)
                res["bad_lines"] += hits
            next_start += a.period_s
            time.sleep(max(0.0, next_start - time.time()))
        health = sn.http(base + "/health", timeout=10)[0]
        res["healthy_at_end"] = health == 200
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
    res["bad_lines"] += hits
    w = res["walls"]
    k = max(1, len(w) // 10)
    res["wall_first10pct"] = round(sum(w[:k]) / k, 2) if w else None
    res["wall_last10pct"] = round(sum(w[-k:]) / k, 2) if w else None
    res["drift_ok"] = bool(w) and res["wall_last10pct"] <= 1.25 * res["wall_first10pct"]
    res["verdict"] = "PASS" if (rc == 0 and res["requests"] and not res["wrong"] and not res["errors"] and not res["bad_lines"] and res["drift_ok"] and res.get("healthy_at_end")) else "FAIL"
    res["bad_lines"] = res["bad_lines"][:50]
    json.dump(res, open(a.out + ".summary.json", "w", encoding="utf-8"), indent=1)
    print("soak:", res["verdict"], {k2: res[k2] for k2 in ("requests", "wrong", "errors", "wall_first10pct", "wall_last10pct", "drift_ok", "healthy_at_end") if k2 in res}, "bad lines:", len(res["bad_lines"]))
    return 0 if res["verdict"] == "PASS" else (rc or 1)


if __name__ == "__main__":
    sys.exit(main())
