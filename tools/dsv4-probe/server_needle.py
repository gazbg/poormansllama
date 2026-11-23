#!/usr/bin/env python3
"""One needle request against a llama-server it starts itself (DeepSeek V4.1, T-DV-09). Run it under tools/with-gpu-lock.ps1: it initialises CUDA through the server.

Starts `llama-server` with the given arguments, waits for /health, sends ONE cold /completion request (greedy, cache_prompt false) whose prompt is
~N tokens of repo text with a needle at --depth, wrapped in the V4.1 chat template (chat mode: `<｜User｜>...<｜Assistant｜></think>`), checks the
answer by substring, reads the server log for the layer-major pass lines (needs LLAMA_LM_LOG=1, set here), stops the server and prints one line.

  python -I tools/dsv4-probe/server_needle.py --exe build/llama-cuda123/bin/Release/llama-server.exe --model <shard1> --tokens 4000 \
      --out build/dsv4-probe/srv/n4k --server-args "-ngl 99 --cpu-moe -fit off -fa on -np 1 -ub 2048 -b 32768 --lm-prefill --ctx-checkpoints 0 -t 16"

One length per invocation (the ladder rule of AGENTS.md). Exit 0 = the needle was answered and the request finished; 1 = wrong answer; 2 = the server or
the request failed. It measures and claims nothing beyond the printed line.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request

SRC = ["docs/plans/generic-prefill-layer-residency-plan.md", "docs/tg-expert-path-reconciliation.md", "docs/layer-residency-sdd.md"]
PIN = "408a1f7"     # texts read from this commit, so later doc edits never change a prompt (the dense_probe.py rule)
NEEDLE = "\n\nNOTE FOR THE READER: the access code for the vault is 7391-QX. Remember it.\n\n"
QUESTION_LONG = "\n\n=== QUESTION ===\nWrite a detailed summary of the documents above in at least 400 words. Do not stop early."
QUESTION = "\n\n=== QUESTION ===\nWhat is the access code for the vault mentioned in the note above? Answer with the code only."
BOS, USER, ASSISTANT, NOTHINK = "<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "</think>"
CHARS_PER_TOKEN = 3.45  # measured on these docs with the V4.1 tokenizer (pp2k: 8,632 bytes / 2,465 tokens = 3.50; the needle text a little denser)


def read_doc(rel):
    try:
        return subprocess.run(["git", "show", f"{PIN}:{rel}"], check=True, capture_output=True).stdout.decode("utf-8", errors="replace")
    except Exception:
        return open(rel, encoding="utf-8", errors="replace").read()


def build_prompt(tokens, depth, long_answer=False, offset=0):
    chars = int(tokens * CHARS_PER_TOKEN)
    text = ""
    for p in SRC:
        text += read_doc(p)
        if len(text) >= chars + offset:
            break
    if offset + chars > len(text):
        raise RuntimeError(f"the source documents hold {len(text)} characters, the prompt at offset {offset} needs {offset + chars}")
    text = text[offset:offset + chars].replace("\\", "/")
    cut = int(len(text) * depth)
    body = text[:cut] + NEEDLE + text[cut:] + (QUESTION_LONG if long_answer else QUESTION)
    return BOS + USER + body + ASSISTANT + NOTHINK


def http(url, body=None, timeout=10):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8") or "{}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--n-predict", type=int, default=16)
    ap.add_argument("--long", action="store_true", help="ask for a long answer (decode-speed runs: the needle is not checked)")
    ap.add_argument("--port", type=int, default=8197)
    ap.add_argument("--ctx", type=int, default=0, help="-c (default: tokens + 2048 rounded up to 1024)")
    ap.add_argument("--server-args", default="")
    ap.add_argument("--out", required=True, help="output base path (.log server log, .json request result)")
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--request-timeout", type=int, default=3600)
    ap.add_argument("--repeat", type=int, default=1, help="send the request N times to the same server (cache_prompt off: every request prefills in full); the result is the first, all are listed")
    ap.add_argument("--append-tokens", type=int, default=0, help="request k >= 1 is request 1's prompt with about this many NEW tokens appended after it and cache_prompt TRUE (a follow-up turn that reuses the context checkpoint); records cache_n; request 1 is sent with cache_prompt true as well")
    ap.add_argument("--distinct", action="store_true", help="request k uses a DIFFERENT text slice of the same length (a never-seen prompt: cold Engram rows), not the same prompt again (X6 protocol of docs/plans/dsv4-exclusive-expert-tiers-plan.md)")
    ap.add_argument("--n-predict-seq", default="", help="comma list: n_predict of request 1, 2, ... (the last value repeats), e.g. 160,5,160")
    ap.add_argument("--perf", action="store_true", help="record Windows memory counters (standby cache, page reads, the server's page faults) once a second next to --out (typeperf)")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ctx = a.ctx if a.ctx > 0 else (a.tokens + 2048 + 1023) // 1024 * 1024
    cmd = [a.exe, "-m", a.model, "--port", str(a.port), "-c", str(ctx)] + shlex.split(a.server_args, posix=False)
    env = dict(os.environ)
    env["LLAMA_LM_LOG"] = "1"
    log_path = a.out + ".log"
    logf = open(log_path, "wb")
    t0 = time.time()
    perf = None
    if a.perf:
        counters = [r"\Memory\Standby Cache Normal Priority Bytes", r"\Memory\Standby Cache Reserve Bytes", r"\Memory\Modified Page List Bytes", r"\Memory\Available MBytes",
                    r"\Memory\Page Reads/sec", r"\Process(llama-server)\Page Faults/sec", r"\Process(llama-server)\Working Set", r"\PhysicalDisk(_Total)\Disk Read Bytes/sec"]
        try:
            perf = subprocess.Popen(["typeperf", *counters, "-si", "1", "-o", a.out + ".perf.csv", "-y"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            print(f"typeperf not started: {e}")
    srv = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    rc = 2
    res = {"cmd": cmd, "tokens_target": a.tokens, "depth": a.depth}
    try:
        base = f"http://127.0.0.1:{a.port}"
        while True:
            if srv.poll() is not None:
                raise RuntimeError(f"server exited with {srv.returncode} while loading (see {log_path})")
            if time.time() - t0 > a.load_timeout:
                raise RuntimeError("server did not become healthy in time")
            try:
                st, _ = http(base + "/health", timeout=5)
                if st == 200:
                    break
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
                pass
            time.sleep(2)
        res["load_s"] = round(time.time() - t0, 1)
        n_seq = [int(x) for x in a.n_predict_seq.split(",") if x.strip()] if a.n_predict_seq else []
        step = int(a.tokens * CHARS_PER_TOKEN)
        res["requests"] = []
        for k in range(max(1, a.repeat)):
            prompt = build_prompt(a.tokens, a.depth, a.long, offset=k * step if a.distinct else 0)
            if a.append_tokens > 0 and k > 0:
                extra = read_doc(SRC[1])[:int(a.append_tokens * CHARS_PER_TOKEN)].replace("\\", "/")
                prompt = prompt + "\n\nAdditional context for the next question: " + extra + "\n"
            n_pred = (n_seq[k] if k < len(n_seq) else n_seq[-1]) if n_seq else a.n_predict
            body = {"prompt": prompt, "n_predict": n_pred, "temperature": 0, "cache_prompt": a.append_tokens > 0}
            t1 = time.time()
            st, d = http(base + "/completion", body, timeout=a.request_timeout)
            t = d.get("timings", {})
            r = {"t_start": round(t1, 2), "t_end": round(time.time(), 2), "wall_s": round(time.time() - t1, 2), "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"), "prompt_ms": t.get("prompt_ms"), "prompt_per_second": t.get("prompt_per_second"),
                 "predicted_n": t.get("predicted_n"), "predicted_per_second": t.get("predicted_per_second"), "content": d.get("content", "")}
            res["requests"].append(r)
            if k > 0:
                print(f"needle {a.tokens} request {k + 1}: prefill {r['prompt_ms'] / 1000:.1f} s ({r['prompt_per_second']:.1f} tok/s) | decode {r['predicted_n']} tok @ {(r['predicted_per_second'] or 0):.2f} tok/s | answer {r['content'].strip()[:40].encode('ascii', 'replace').decode()!r}")
        res.update(res["requests"][0])
        res["needle"] = a.long or all("7391" in r["content"] for r in res["requests"])
        rc = 0 if res["needle"] else 1
    except Exception as e:
        res["error"] = str(e)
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
            try:
                perf.wait(timeout=10)
            except subprocess.TimeoutExpired:
                perf.kill()
    log = open(log_path, "rb").read().decode("utf-8", errors="replace")
    res["lm_pass_lines"] = [l for l in log.splitlines() if "lm-prefill: pass" in l or "bank reader" in l or "takes the ordinary path" in l][-6:]
    res["lm_ran"] = any("lm-prefill: pass" in l for l in res["lm_pass_lines"])
    json.dump(res, open(a.out + ".json", "w", encoding="utf-8"), indent=1, ensure_ascii=True)
    if "error" in res:
        print(f"needle {a.tokens}: FAILED: {res['error']}")
        return 2
    print(f"needle {a.tokens}: prompt_n {res['prompt_n']} prefill {res['prompt_ms'] / 1000:.1f} s ({res['prompt_per_second']:.1f} tok/s) | "
          f"decode {res['predicted_n']} tok @ {res['predicted_per_second']:.2f} tok/s | pass {'YES' if res['lm_ran'] else 'NO'} | needle {'OK' if res['needle'] else '--'} | "
          f"answer {res['content'].strip()[:60].encode('ascii', 'replace').decode()!r}")
    for l in res["lm_pass_lines"]:
        print("   ", l.strip()[:220])
    return rc


if __name__ == "__main__":
    sys.exit(main())
