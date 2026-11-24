#!/usr/bin/env python3
"""Two CONCURRENT conversations against one llama-server (np > 1): the concurrent counterpart of server_needle.py (plan 12.22).

Starts the server (same arguments as server_needle.py), waits for /health, then runs --rounds rounds; in every round the prompts of conversation A and B (different 10k-token slices) are sent at the same time from two
threads (cache_prompt false, greedy), and the wall time, the prompt and decode timings of each request are recorded. Writes <out>.json and <out>.log (server log), and <out>.perf.csv with --perf.

  python -I tools/dsv4-probe/np2_needle.py --exe <llama-server.exe> --model <gguf> --tokens 10000 --n-predict 300 --rounds 3 --ctx 24576 --out <base> --server-args "<args including -np 2 -kvu>" [--perf]
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import server_needle as sn  # noqa: E402  (build_prompt, http, constants)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--n-predict", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--port", type=int, default=8197)
    ap.add_argument("--server-args", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--request-timeout", type=int, default=3600)
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--perf", action="store_true")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cmd = [a.exe, "-m", a.model, "--port", str(a.port), "-c", str(a.ctx)] + shlex.split(a.server_args, posix=False)
    env = dict(os.environ)
    env["LLAMA_LM_LOG"] = "1"
    logf = open(a.out + ".log", "wb")
    perf = None
    if a.perf:
        counters = [r"\Memory\Standby Cache Normal Priority Bytes", r"\Memory\Standby Cache Reserve Bytes", r"\Memory\Modified Page List Bytes", r"\Memory\Available MBytes",
                    r"\Memory\Page Reads/sec", r"\Process(llama-server)\Page Faults/sec", r"\Process(llama-server)\Working Set", r"\PhysicalDisk(_Total)\Disk Read Bytes/sec",
                    r"\Memory\Free & Zero Page List Bytes", r"\Memory\Pages Output/sec", r"\Memory\Page Writes/sec", r"\Memory\Transition Faults/sec", r"\Memory\Demand Zero Faults/sec",
                    r"\Memory\Transition Pages RePurposed/sec", r"\Paging File(_Total)\% Usage"]
        perf = subprocess.Popen(["typeperf", *counters, "-si", "1", "-o", a.out + ".perf.csv", "-y"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    srv = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    res = {"cmd": cmd, "tokens": a.tokens, "n_predict": a.n_predict, "rounds": []}
    rc = 0
    try:
        base = f"http://127.0.0.1:{a.port}"
        t0 = time.time()
        while True:
            if srv.poll() is not None:
                raise RuntimeError(f"server exited with {srv.returncode} while loading (see {a.out}.log)")
            if time.time() - t0 > a.load_timeout:
                raise RuntimeError("server did not become healthy in time")
            try:
                st, _ = sn.http(base + "/health", timeout=5)
                if st == 200:
                    break
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
                pass
            time.sleep(2)
        res["load_s"] = round(time.time() - t0, 1)
        step = int(a.tokens * sn.CHARS_PER_TOKEN)
        prompts = {cid: sn.build_prompt(a.tokens, 0.5, a.long, offset=i * step) for i, cid in enumerate("AB")}
        for r in range(a.rounds):
            out = {}

            def worker(cid):
                body = {"prompt": prompts[cid], "n_predict": a.n_predict, "temperature": 0, "cache_prompt": False}
                t1 = time.time()
                try:
                    st, d = sn.http(base + "/completion", body, timeout=a.request_timeout)
                except Exception as e:      # a failed request is recorded, not swallowed by the thread
                    out[cid] = {"wall_s": round(time.time() - t1, 2), "error": str(e)}
                    return
                t = d.get("timings", {})
                out[cid] = {"wall_s": round(time.time() - t1, 2), "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"), "predicted_n": t.get("predicted_n"),
                            "predicted_per_second": t.get("predicted_per_second"), "status": st, "content": d.get("content", "")[:160]}

            t_round = time.time()
            ths = [threading.Thread(target=worker, args=(cid,)) for cid in "AB"]
            for th in ths:
                th.start()
            for th in ths:
                th.join()
            res["rounds"].append({"round": r + 1, "wall_s": round(time.time() - t_round, 2), "A": out.get("A"), "B": out.get("B")})
            json.dump(res, open(a.out + ".json", "w", encoding="utf-8"), indent=1, ensure_ascii=True)      # after every round: a killed run keeps its results
            if any("error" in (out.get(c) or {}) for c in "AB"):
                res["error"] = "a request failed"
                rc = 2
                break
            print("round %d: wall %.1f s | A %s s %s tok | B %s s %s tok" % (r + 1, time.time() - t_round, out.get("A", {}).get("wall_s"), out.get("A", {}).get("predicted_n"),
                                                                       out.get("B", {}).get("wall_s"), out.get("B", {}).get("predicted_n")))
            time.sleep(1.0)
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
        logf.close()
        if perf is not None:
            perf.terminate()
    log = open(a.out + ".log", "rb").read().decode("utf-8", errors="replace")
    res["lm_pass_lines"] = [l for l in log.splitlines() if "lm-prefill: pass" in l or "takes the ordinary path" in l or "no room" in l][-12:]
    json.dump(res, open(a.out + ".json", "w", encoding="utf-8"), indent=1, ensure_ascii=True)
    if "error" in res:
        print("np2: FAILED:", res["error"])
    return rc


if __name__ == "__main__":
    sys.exit(main())
