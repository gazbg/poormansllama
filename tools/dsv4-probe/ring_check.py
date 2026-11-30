#!/usr/bin/env python3
"""T-RT-2 check: graded needle requests against one server, optionally with one injected ring allocation failure.

usage: ring_check.py --exe E --model M --out PREFIX --server-args "..." [--tokens 10000] [--requests 2] [--fail-request 0]

Every request is a different ~tokens-long prompt with a needle (the answer must contain 7391), prompt cache off.
With --fail-request K (1-based) that request must fail with an HTTP error, the server must stay up, and every other
request must answer. The server environment is inherited (LLAMA_LM_RING_RELEASE, LLAMA_LM_RING_FAIL_ALLOC).
Exit 0 only if every expectation holds.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from server_needle import CHARS_PER_TOKEN, build_prompt, http  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--server-args", required=True)
    ap.add_argument("--tokens", type=int, default=10000)
    ap.add_argument("--requests", type=int, default=2)
    ap.add_argument("--fail-request", type=int, default=0)
    ap.add_argument("--port", type=int, default=8197)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cmd = [a.exe, "-m", a.model, "--port", str(a.port), "-c", "262144"] + shlex.split(a.server_args, posix=False)
    env = dict(os.environ)
    env["LLAMA_LM_LOG"] = "1"
    base = f"http://127.0.0.1:{a.port}"
    res = {"cmd": cmd, "requests": [], "failures": []}
    logf = open(a.out + ".log", "wb")
    srv = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None:
                raise RuntimeError(f"server exited with {srv.returncode} while loading")
            if time.time() - t0 > 900:
                raise RuntimeError("server did not become healthy in time")
            try:
                if http(base + "/health", timeout=5)[0] == 200:
                    break
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
                pass
            time.sleep(2)
        step = int(a.tokens * CHARS_PER_TOKEN)
        for k in range(1, a.requests + 1):
            prompt = build_prompt(a.tokens, 0.5, False, offset=(k - 1) * step)
            body = {"prompt": prompt, "n_predict": 16, "temperature": 0, "cache_prompt": False}
            r = {"request": k, "expect_fail": k == a.fail_request}
            t1 = time.time()
            try:
                status, d = http(base + "/completion", body, timeout=1200)
                r.update(status=status, content=d.get("content", ""), prompt_ms=d.get("timings", {}).get("prompt_ms"))
                ok = "7391" in r["content"]
            except urllib.error.HTTPError as e:
                r.update(status=e.code, error=e.read().decode("utf-8", "replace")[:300])
                ok = False
            except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
                r.update(status=None, error=str(e)[:300])
                ok = False
            r["wall_s"] = round(time.time() - t1, 1)
            time.sleep(3)
            r["server_alive"] = srv.poll() is None
            if r["expect_fail"]:
                passed = r.get("status") not in (None, 200) and r["server_alive"]
            else:
                passed = ok and r["server_alive"]
            r["passed"] = passed
            res["requests"].append(r)
            print(f"request {k}: status {r.get('status')} expected {'failure' if r['expect_fail'] else 'answer'} -> {'PASS' if passed else 'FAIL'} "
                  f"({r['wall_s']} s) {r.get('content', r.get('error', ''))[:80]!r}")
            if not passed:
                res["failures"].append(f"request {k}")
            if not r["server_alive"]:
                break
    except Exception as e:  # recorded and reported as a failure
        res["failures"].append(str(e))
        print(f"check failed: {e}")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait()
        logf.close()
    log = open(a.out + ".log", "rb").read().decode("utf-8", "replace")
    res["ordinary_path"] = log.count("takes the ordinary path")
    res["ring_lines"] = [l.strip()[:220] for l in log.splitlines() if "ring release" in l]
    res["passes"] = log.count("lm-prefill: pass ")
    if res["ordinary_path"]:
        res["failures"].append(f"{res['ordinary_path']} batches took the ordinary path")
    json.dump(res, open(a.out + ".json", "w", encoding="utf-8"), indent=1)
    for line in res["ring_lines"]:
        print("   ", line)
    print(f"ordinary-path batches {res['ordinary_path']}, pass lines {res['passes']}; {'PASS' if not res['failures'] else 'FAIL ' + str(res['failures'])}")
    return 0 if not res["failures"] else 1


if __name__ == "__main__":
    sys.exit(main())
