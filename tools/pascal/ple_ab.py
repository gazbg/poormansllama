#!/usr/bin/env python3
"""Cold and warm prompt times of a model whose lookup table does not fit the OS file cache (Qwen4 per_layer_token_embd).

One server session per call. The table file is dropped from the OS cache before the server starts, so a request whose text no
earlier request used reads the table from disk ("cold"); the same request again is served from the cache ("warm").

  python3 -I tools/pascal/ple_ab.py --label NAME --bin DIR --model FIRST-SPLIT.gguf --table SECOND-SPLIT.gguf --flags "..." [--env K=V]...
      [--plan cold:32000,cold:96000,turns:8000:600:1500:3000] [--n-predict 16] [--keep-cache]

Plan items: cold:N = a prompt of N tokens of unused text, then the same prompt again ("warm"). turns:F:a:b:... = a conversation with
a first prompt of F tokens and turns of a, b, ... new tokens (cold), then the same conversation again (warm).

stdlib only.
"""
import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIRS = ("third_party/llama.cpp/src", "third_party/llama.cpp/ggml/src/ggml-cpu", "third_party/llama.cpp/common", "docs/plans",
        "third_party/llama.cpp/tools/server")


def post(port, path, body, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Text:
    """Hands out token ids of repository files at a pinned commit, every piece once."""

    def __init__(self, port, rev):
        names = subprocess.run(["git", "-C", REPO, "ls-tree", "-r", "--name-only", rev, "--"] + list(DIRS), capture_output=True, text=True, check=True)
        self.files = [n for n in names.stdout.splitlines() if n.endswith((".cpp", ".h", ".md", ".c"))]
        self.port, self.rev, self.buf, self.next = port, rev, [], 0

    def take(self, n):
        while len(self.buf) < n:
            if self.next >= len(self.files):
                sys.exit("not enough distinct text for this plan")
            r = subprocess.run(["git", "-C", REPO, "show", f"{self.rev}:{self.files[self.next]}"], capture_output=True, text=True, errors="replace")
            self.next += 1
            self.buf += post(self.port, "/tokenize", {"content": r.stdout})["tokens"]
        out, self.buf = self.buf[:n], self.buf[n:]
        return out


def drop_cache(path):
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def cached_mib(path):
    r = subprocess.run(["fincore", "-b", "-n", "-o", "RES", path], capture_output=True, text=True, check=True)
    return int(r.stdout.strip()) / 2**20


class Sampler(threading.Thread):
    """Samples /proc/meminfo every 2 s and the table's resident pages every 10 s while a request runs."""

    def __init__(self, table):
        super().__init__(daemon=True)
        self.table, self.stop_ev = table, threading.Event()
        self.min_avail = self.min_free = 1 << 40
        self.max_table = 0.0

    def run(self):
        n = 0
        while not self.stop_ev.is_set():
            mi = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, v = line.split(":")
                    mi[k] = int(v.split()[0]) / 1024
            self.min_avail = min(self.min_avail, mi["MemAvailable"])
            self.min_free = min(self.min_free, mi["MemFree"])
            if n % 5 == 0:
                self.max_table = max(self.max_table, cached_mib(self.table))
            n += 1
            self.stop_ev.wait(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--flags", required=True)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--plan", default="cold:32000,cold:96000,turns:8000:600:1500:3000:600:1500:3000")
    ap.add_argument("--n-predict", type=int, default=16)
    ap.add_argument("--think", type=float, default=2.0)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--port", type=int, default=8178)
    ap.add_argument("--rev", default="882cda71")
    ap.add_argument("--keep-cache", action="store_true", help="do not drop the table file from the OS cache first")
    a = ap.parse_args()

    out = os.path.join(REPO, "build", "pascal", "ple-ab", a.label)
    os.makedirs(out, exist_ok=True)
    log_path = os.path.join(out, "server.log")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=a.gpu, LLAMA_LM_LOG="1")
    env.update(dict(e.split("=", 1) for e in a.env))
    cmd = [os.path.join(os.path.abspath(a.bin), "llama-server"), "-m", a.model, "--host", "127.0.0.1", "--port", str(a.port)] + shlex.split(a.flags)

    if not a.keep_cache:
        drop_cache(a.table)
    meta = {"cmd": cmd, "env": a.env, "plan": a.plan, "cached_before_mib": cached_mib(a.table), "requests": []}
    logf = open(log_path, "wb")
    srv = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    pos = [0]

    def new_log():
        with open(log_path, "rb") as f:
            f.seek(pos[0])
            data = f.read()
        pos[0] += len(data)
        keys = ("lm-prefill", "ple", "CUDA error", "GGML_ASSERT", " E ")
        return [l for l in data.decode("utf-8", "replace").splitlines() if any(k in l for k in keys)]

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
        time.sleep(3)
        meta["startup_log"] = new_log()
        print(f"loaded in {time.time() - t0:.0f} s, table cached after load: {cached_mib(a.table):.0f} MiB", flush=True)
        text = Text(a.port, a.rev)

        def ask(name, prompt, cache):
            time.sleep(a.think)
            new_log()
            before = cached_mib(a.table)
            smp = Sampler(a.table)
            smp.start()
            s = time.time()
            r = post(a.port, "/completion", {"prompt": prompt, "n_predict": a.n_predict, "temperature": 0, "cache_prompt": cache,
                                             "return_tokens": True, "ignore_eos": True})
            wall = time.time() - s
            smp.stop_ev.set()
            smp.join()
            time.sleep(0.5)
            t = r.get("timings", {})
            row = {"name": name, "wall_s": wall, "n": len(prompt), "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
                   "prompt_ms": t.get("prompt_ms"), "predicted_ms": t.get("predicted_ms"), "tokens": r.get("tokens"),
                   "table_read_mib": cached_mib(a.table) - before, "min_avail_mib": smp.min_avail, "min_free_mib": smp.min_free,
                   "table_peak_mib": max(smp.max_table, before), "log": new_log()}
            meta["requests"].append(row)
            print(f"{name:16s} wall {wall:7.2f} s  prompt_n {row['prompt_n']:6} prompt {row['prompt_ms']:8.0f} ms  table +{row['table_read_mib']:6.0f} MiB", flush=True)
            return r.get("tokens", [])

        # first use of the kernels is not part of any measurement
        ask("warmup", text.take(3000), False)
        for k, item in enumerate(a.plan.split(",")):
            f = item.split(":")
            if f[0] == "cold":
                prompt = text.take(int(f[1]))
                ask(f"cold-{f[1]}-{k}", prompt, False)
                ask(f"warm-{f[1]}-{k}", prompt, False)
            elif f[0] == "turns":
                parts = [text.take(int(x)) for x in f[1:]]
                for state in ("cold", "warm"):
                    prompt = parts[0]
                    got = ask(f"{state}-first-{k}", prompt, False)
                    for i, part in enumerate(parts[1:]):
                        prompt = prompt + got + part
                        got = ask(f"{state}-t{i + 1}-{len(part)}-{k}", prompt, True)
            else:
                sys.exit(f"unknown plan item {item}")
        rc = 0
    finally:
        if srv.poll() is None:
            os.kill(srv.pid, signal.SIGINT)
        try:
            srv.wait(timeout=120)
        except subprocess.TimeoutExpired:
            srv.kill()
        logf.close()
        meta["exit"] = srv.returncode
        meta["tail_log"] = new_log()
        with open(os.path.join(out, "requests.json"), "w") as f:
            json.dump(meta, f, indent=1)
        print(f"server exit {srv.returncode}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
