#!/usr/bin/env python3
"""Start a llama-server, wait until it is healthy or exits, print the lines about slots / refusals, stop it. No inference. Plan 12.34 round 196.

  python -I tools/dsv4-probe/server_startcheck.py --exe <llama-server.exe> --model <gguf> --server-args-file <file> --out <base>
Writes <out>.log and <out>.json {state: healthy|exited, code, seconds, n_slots, lines}. Exit 0 always when the server was observed (the caller judges), 2 on a harness error.
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--server-args-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8198)
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args()
    args = open(a.server_args_file, encoding="utf-8").read().strip()
    log = a.out + ".log"
    t0 = time.time()
    with open(log, "wb") as lf:
        srv = subprocess.Popen([a.exe, "-m", a.model, "--port", str(a.port)] + shlex.split(args, posix=False), stdout=lf, stderr=subprocess.STDOUT)
        state = None
        while state is None:
            if srv.poll() is not None:
                state = "exited"
                break
            if time.time() - t0 > a.timeout:
                state = "timeout"
                break
            try:
                with urllib.request.urlopen("http://127.0.0.1:%d/health" % a.port, timeout=3) as r:
                    if r.status == 200:
                        state = "healthy"
            except Exception:
                time.sleep(1.0)
        code = srv.poll()
        if code is None:
            srv.terminate()
            try:
                srv.wait(timeout=60)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait()
    text = open(log, "rb").read().decode("utf-8", "replace")
    lines = [l.strip()[:300] for l in text.splitlines() if re.search(r"n_parallel|n_slots|needs one slot|with -np|lm-prefill: DeepSeek|failed to|ALLOW_MULTI", l)]
    m = re.search(r"n_slots = (\d+)", text)
    res = {"cmd_args": args, "state": state, "code": code, "seconds": round(time.time() - t0, 1), "n_slots": int(m.group(1)) if m else None, "lines": lines[:20]}
    json.dump(res, open(a.out + ".json", "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: res[k] for k in ("state", "code", "seconds", "n_slots")}))
    for l in res["lines"]:
        print("  " + l)
    return 0 if state in ("healthy", "exited") else 2


if __name__ == "__main__":
    sys.exit(main())
