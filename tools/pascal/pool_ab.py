#!/usr/bin/env python3
"""A/B driver for the hybrid expert cache around the layer-major prefill (slot buffers against --hybrid-moe-pool).

One server session per call. Requests: cold prompts of fixed token counts (cache_prompt false), then an agent-like conversation that
grows turn by turn (cache_prompt true). For every request it keeps the wall time, the server timings and the log lines the server wrote
while the request ran. With --nsys the server runs under nsys and the report window of each request is kept for pool_nsys.py.

  python3 -I tools/pascal/pool_ab.py --label NAME --bin DIR --model GGUF --flags "..." [--env K=V]... [--sizes 1000,4000] [--reps 2]
      [--turns 600,1500,3000] [--first 8000] [--gpu 0] [--nsys]

stdlib only.
"""
import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEXTS = ("docs/currentstate.md", "docs/plans/qwen4-layer-major.md", "docs/plans/unified-expert-pool-plan.md", "AGENTS.md",
         "docs/plans/llama-server-integration.md", "docs/plans/generic-prefill-layer-residency-plan.md")


def post(port, path, body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def text(rev):
    # pinned to a commit: editing the docs between two arms must not change the prompts
    out = []
    for p in TEXTS:
        r = subprocess.run(["git", "-C", REPO, "show", f"{rev}:{p}"], capture_output=True, text=True)
        if r.returncode == 0:
            out.append(r.stdout)
    return "\n".join(out)


class Log:
    def __init__(self, path):
        self.path = path
        self.pos = 0

    def new(self):
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read()
        self.pos += len(data)
        return [l for l in data.decode("utf-8", "replace").splitlines()
                if ("lm-prefill" in l or "moe_hybrid" in l or "hybrid-moe" in l or "lm-fuse" in l or "CUDA error" in l or "GGML_ASSERT" in l)]


def server_pid(parent):
    # with nsys the server is a child (or grandchild) of the process we started
    todo = [parent]
    while todo:
        p = todo.pop()
        try:
            with open(f"/proc/{p}/cmdline", "rb") as f:
                exe = f.read().split(b"\0")[0]
            if os.path.basename(exe) == b"llama-server":
                return p
            for t in os.listdir(f"/proc/{p}/task"):
                with open(f"/proc/{p}/task/{t}/children") as f:
                    todo += [int(c) for c in f.read().split()]
        except OSError:
            pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--flags", required=True)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--sizes", default="1000,2000,4000,8000,32000")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--first", type=int, default=8000)
    ap.add_argument("--turns", default="600,1500,3000,800,5000,1200,2500,900")
    ap.add_argument("--think", type=float, default=2.0)
    ap.add_argument("--n-predict", type=int, default=24)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--port", type=int, default=8177)
    ap.add_argument("--nsys", action="store_true")
    ap.add_argument("--warm-all", action="store_true", help="the unmeasured first prompt covers all text used, so its lookup-table pages are cached")
    ap.add_argument("--rev", default="882cda71")
    a = ap.parse_args()

    out = os.path.join(REPO, "build", "pascal", "pool-ab", a.label)
    os.makedirs(out, exist_ok=True)
    log_path = os.path.join(out, "server.log")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=a.gpu, LLAMA_LM_LOG="1")
    env.update(dict(e.split("=", 1) for e in a.env))
    cmd = [os.path.join(os.path.abspath(a.bin), "llama-server"), "-m", a.model, "--host", "127.0.0.1", "--port", str(a.port)] + shlex.split(a.flags)
    if a.nsys:
        cmd = ["nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none", "--force-overwrite=true", "-o", os.path.join(out, "report")] + cmd

    meta = {"cmd": cmd, "env": a.env, "gpu": a.gpu, "requests": []}
    logf = open(log_path, "wb")
    srv = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    log = Log(log_path)
    rc = 1
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None:
                sys.exit(f"server exited with {srv.returncode}, see {log_path}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except OSError:
                pass
            if time.time() - t0 > 600:
                sys.exit("server did not come up")
            time.sleep(1)
        print(f"loaded in {time.time() - t0:.0f} s", flush=True)
        time.sleep(3)
        meta["startup_log"] = log.new()

        toks = post(a.port, "/tokenize", {"content": text(a.rev)})["tokens"]
        sizes = [int(s) for s in a.sizes.split(",") if s]
        turns = [int(s) for s in a.turns.split(",") if s]
        need = max(sizes + [0]) + a.first + sum(turns)
        while len(toks) < need:
            toks = toks + toks

        def ask(name, prompt, cache):
            time.sleep(a.think)
            log.new()
            s_ns = time.time_ns()
            r = post(a.port, "/completion", {"prompt": prompt, "n_predict": a.n_predict, "temperature": 0, "cache_prompt": cache,
                                             "return_tokens": True, "ignore_eos": True})
            e_ns = time.time_ns()
            time.sleep(0.5)
            t = r.get("timings", {})
            row = {"name": name, "start_ns": s_ns, "end_ns": e_ns, "wall_s": (e_ns - s_ns) / 1e9, "n": len(prompt),
                   "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"), "prompt_ms": t.get("prompt_ms"),
                   "predicted_ms": t.get("predicted_ms"), "content": r.get("content", "")[:80], "tokens": r.get("tokens"), "log": log.new()}
            meta["requests"].append(row)
            print(f"{name:14s} {row['wall_s']:7.2f} s  prompt_n {row['prompt_n']} cache {row['cache_n']} prompt {row['prompt_ms']:.0f} ms", flush=True)
            return r.get("tokens", [])

        # first use of the kernels is not part of any measurement
        ask("warmup", toks[:need] if a.warm_all else toks[:3000], False)
        for rep in range(a.reps):
            for n in sizes:
                ask(f"cold-{n}-r{rep}", toks[:n], False)
        if turns:
            used = a.first
            prompt = toks[:used]
            got = ask("turn-0", prompt, True)
            for i, k in enumerate(turns):
                prompt = prompt + got + toks[used:used + k]
                used += k
                got = ask(f"turn-{i + 1}", prompt, True)
        rc = 0
    finally:
        pid = server_pid(srv.pid) if a.nsys else srv.pid
        if srv.poll() is None and pid is not None:
            os.kill(pid, signal.SIGINT)
        try:
            srv.wait(timeout=600 if a.nsys else 90)
        except subprocess.TimeoutExpired:
            srv.kill()
        logf.close()
        with open(os.path.join(out, "requests.json"), "w") as f:
            json.dump(meta, f, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
