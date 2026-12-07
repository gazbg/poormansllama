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


def trim_server_ws(pid):
    """SetProcessWorkingSetSize(process, -1, -1) on another process: empties its working set into the standby list. Returns the seconds it took, -1/-2 on failure."""
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.SetProcessWorkingSetSize.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k.OpenProcess(0x0100 | 0x0400, False, pid)      # PROCESS_SET_QUOTA | PROCESS_QUERY_INFORMATION
    if not h:
        return -1.0
    t0 = time.time()
    ok = k.SetProcessWorkingSetSize(h, ctypes.c_size_t(-1).value, ctypes.c_size_t(-1).value)
    dt = time.time() - t0
    k.CloseHandle(h)
    return round(dt, 2) if ok else -2.0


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
    ap.add_argument("--rollback-tokens", type=int, default=0, help="request k >= 1 keeps request 1's prompt up to about this many tokens (+ the question wrapper) before its end and continues with DIFFERENT text of that length (a rollback of that depth: the context checkpoint nearest before the divergence is needed); cache_prompt true, records cache_n")
    ap.add_argument("--continue-generated", action="store_true", help="request k >= 1 = request k-1's prompt + the text it GENERATED + about --append-tokens (default 200) new tokens, cache_prompt true: an append-only conversation, to test cache reuse without a checkpoint (cache_n should be about prompt_n + generated)")
    ap.add_argument("--sequence", default="", help="comma list of conversation ids, one request each (A,B,A: the first and the third are the SAME prompt, B a different one; implies a different slice per id); cache_prompt off")
    ap.add_argument("--hybrid-log", default="", help="the engine's per-token JSONL (LLAMA_MOE_HYBRID_LOG, one record per decoded token, flushed per line): the harness splits it per request and records the T0 hit rate per band of decoded tokens")
    ap.add_argument("--chat-turns", type=int, default=0, help="use /v1/chat/completions with this many user messages (each tokens/turns of repo text, a short assistant reply between); request 2 = the same messages + request 1's answer + one new user message; cache_prompt true, records cache_n")
    ap.add_argument("--distinct", action="store_true", help="request k uses a DIFFERENT text slice of the same length (a never-seen prompt: cold Engram rows), not the same prompt again (X6 protocol of docs/plans/dsv4-exclusive-expert-tiers-plan.md)")
    ap.add_argument("--n-predict-seq", default="", help="comma list: n_predict of request 1, 2, ... (the last value repeats), e.g. 160,5,160")
    ap.add_argument("--n-probs", type=int, default=0, help="/completion n_probs: record the top-N logprobs of the FIRST generated token of every request (r['first_top']), for a first-token comparison between two server configurations")
    ap.add_argument("--idle-trim", type=float, default=0.0, help="after every request but the last: trim the SERVER's working set from outside (SetProcessWorkingSetSize -1,-1: its pages go to the standby list and the memory counts as available again) and then wait this many seconds, an emulated idle gap in which the server could have trimmed itself (r['idle_trim_s'] = the trim's duration)")
    ap.add_argument("--idle-gap", type=float, default=0.0, help="after every request but the last: wait this many seconds WITHOUT trimming (the control of --idle-trim: separates the gap from the trim)")
    ap.add_argument("--cache-prompt", action="store_true", help="send cache_prompt TRUE with every request (default for --sequence is false: every request prefills in full): a conversation that comes back after others is then served from the server's host prompt cache, r['cache_n'] shows the hit")
    ap.add_argument("--tail-wait", type=float, default=0.0, help="after the last request: keep the server running idle for this many seconds before it is stopped (an idle tail: the watcher with nothing to do)")
    ap.add_argument("--perf", action="store_true", help="record Windows memory counters (standby cache, page reads, the server's page faults) once a second next to --out (typeperf)")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ctx = a.ctx if a.ctx > 0 else (a.tokens + 2048 + 1023) // 1024 * 1024
    cmd = [a.exe, "-m", a.model, "--port", str(a.port)] + ([] if a.ctx < 0 else ["-c", str(ctx)]) + shlex.split(a.server_args, posix=False)     # --ctx -1: no -c at all (the server's own default)
    env = dict(os.environ)
    env["LLAMA_LM_LOG"] = "1"
    log_path = a.out + ".log"
    logf = open(log_path, "wb")
    t0 = time.time()
    perf = None
    if a.perf:
        counters = [r"\Memory\Standby Cache Normal Priority Bytes", r"\Memory\Standby Cache Reserve Bytes", r"\Memory\Modified Page List Bytes", r"\Memory\Available MBytes",
                    r"\Memory\Page Reads/sec", r"\Process(llama-server)\Page Faults/sec", r"\Process(llama-server)\Working Set", r"\PhysicalDisk(_Total)\Disk Read Bytes/sec",
                    # appended 2026-11-24 (plan 12.22): the free list itself, the paging counters and the kind of fault (columns 9-15)
                    r"\Memory\Free & Zero Page List Bytes", r"\Memory\Pages Output/sec", r"\Memory\Page Writes/sec", r"\Memory\Transition Faults/sec", r"\Memory\Demand Zero Faults/sec",
                    r"\Memory\Transition Pages RePurposed/sec", r"\Paging File(_Total)\% Usage", r"\Process(llama-server)\Private Bytes"]
        try:
            perf = subprocess.Popen(["typeperf", *counters, "-si", "1", "-o", a.out + ".perf.csv", "-y"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            print(f"typeperf not started: {e}")
    srv = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    if sys.platform == "win32" and os.environ.get("SERVER_AFFINITY_MASK"):
        # an emulated smaller CPU (plan 12.29, audit): the process may use only these logical CPUs; its threads inherit the mask and the engine sizes its team from the physical cores it may use
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = ctypes.c_void_p
        hp = k32.OpenProcess(0x0200 | 0x0400, False, srv.pid)
        mask = int(os.environ["SERVER_AFFINITY_MASK"], 16)
        ok = bool(hp) and bool(k32.SetProcessAffinityMask(ctypes.c_void_p(hp), ctypes.c_size_t(mask)))
        print(f"server affinity mask 0x{mask:x}: {'set' if ok else 'FAILED'}")
        if hp:
            k32.CloseHandle(ctypes.c_void_p(hp))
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
        prompts_sent = []
        seq_ids = [s.strip() for s in a.sequence.split(",") if s.strip()]
        def hlog_lines():
            try:
                with open(a.hybrid_log, "rb") as hf:
                    return [x for x in hf.read().decode("utf-8", "replace").splitlines() if x.startswith("{\"t\"")]
            except OSError:
                return []
        for k in range(len(seq_ids) if seq_ids else max(1, a.repeat)):
            if seq_ids:
                prompt = build_prompt(a.tokens, a.depth, a.long, offset=(ord(seq_ids[k][0]) - ord("A")) * step)
            else:
                prompt = build_prompt(a.tokens, a.depth, a.long, offset=k * step if a.distinct else 0)
            if a.append_tokens > 0 and k > 0:
                extra = read_doc(SRC[1])[:int(a.append_tokens * CHARS_PER_TOKEN)].replace("\\", "/")
                prompt = prompt + "\n\nAdditional context for the next question: " + extra + "\n"
            n_pred = (n_seq[k] if k < len(n_seq) else n_seq[-1]) if n_seq else a.n_predict
            if a.rollback_tokens > 0 and k > 0:
                tail = (QUESTION_LONG if a.long else QUESTION) + ASSISTANT + NOTHINK
                other = read_doc(SRC[1])[20000:20000 + int(a.rollback_tokens * CHARS_PER_TOKEN)].replace("\\", "/")
                base0 = build_prompt(a.tokens, a.depth, a.long, offset=0)
                prompt = base0[:len(base0) - len(tail) - int(a.rollback_tokens * CHARS_PER_TOKEN)] + other + tail
            if a.continue_generated and k > 0:
                extra = read_doc(SRC[1])[:int((a.append_tokens or 200) * CHARS_PER_TOKEN)].replace("\\", "/")
                prompt = prompts_sent[-1] + res["requests"][-1]["content"] + "\n\nAdditional context for the next question: " + extra + "\n"
            prompts_sent.append(prompt)
            cache_on = a.append_tokens > 0 or a.rollback_tokens > 0 or a.chat_turns > 0 or a.continue_generated or a.cache_prompt
            if a.chat_turns > 0:
                msgs = [{"role": "system", "content": "You are a helpful assistant."}]
                per = int(a.tokens * CHARS_PER_TOKEN) // a.chat_turns
                text = "".join(read_doc(p) for p in SRC).replace("\\", "/")
                for i in range(a.chat_turns):
                    msgs.append({"role": "user", "content": text[i * per:(i + 1) * per] + (QUESTION_LONG if (a.long and i == a.chat_turns - 1) else (QUESTION if i == a.chat_turns - 1 else ""))})
                    if i < a.chat_turns - 1:
                        msgs.append({"role": "assistant", "content": "Noted."})
                if k > 0:
                    msgs.append({"role": "assistant", "content": res["requests"][0]["content"]})
                    msgs.append({"role": "user", "content": "Additional context: " + read_doc(SRC[1])[:int(200 * CHARS_PER_TOKEN)].replace("\\", "/")})
                body = {"messages": msgs, "max_tokens": n_pred, "temperature": 0, "cache_prompt": True}
                endpoint = "/v1/chat/completions"
            else:
                body = {"prompt": prompt, "n_predict": n_pred, "temperature": 0, "cache_prompt": cache_on}
                if a.n_probs > 0:
                    body["n_probs"] = a.n_probs
                endpoint = "/completion"
            n_log0 = len(hlog_lines()) if a.hybrid_log else 0
            t1 = time.time()
            st, d = http(base + endpoint, body, timeout=a.request_timeout)
            t = d.get("timings", {})
            r = {"t_start": round(t1, 2), "t_end": round(time.time(), 2), "wall_s": round(time.time() - t1, 2), "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"), "prompt_ms": t.get("prompt_ms"), "prompt_per_second": t.get("prompt_per_second"),
                 "predicted_n": t.get("predicted_n"), "predicted_per_second": t.get("predicted_per_second"), "content": d.get("content", "") if a.chat_turns <= 0 else (d.get("choices") or [{}])[0].get("message", {}).get("content", "")}
            if a.n_probs > 0:
                cp = d.get("completion_probabilities") or []
                first = cp[0] if cp else {}
                tops = first.get("top_logprobs") or first.get("probs") or []
                r["first_top"] = [{"id": x.get("id"), "token": x.get("token", x.get("tok_str")), "logprob": x.get("logprob", x.get("prob"))} for x in tops]
                r["first_tok"] = {"id": first.get("id"), "token": first.get("token"), "logprob": first.get("logprob")}
            if a.hybrid_log:
                time.sleep(1.0)
                recs = [json.loads(x) for x in hlog_lines()[n_log0:]]
                bands = {}
                for lo, hi in ((0, 8), (8, 24), (24, 50), (50, 100), (100, 400)):
                    sl = recs[lo:hi]
                    if sl:
                        look = sum(x["lookups"] for x in sl)
                        bands["%d-%d" % (lo, hi)] = {"n": len(sl), "t0_hit": round(sum(x["hits"] for x in sl) / max(1, look), 4), "promotions": round(sum(x["prom"] for x in sl) / len(sl), 2),
                                                     "span_ms": round(sum(x["span"] for x in sl) / len(sl) / 1000.0, 1)}
                r["hybrid_records"] = len(recs)
                r["bands"] = bands
            if seq_ids:
                r["conversation"] = seq_ids[k]
            res["requests"].append(r)
            if a.idle_gap > 0 and k + 1 < (len(seq_ids) if seq_ids else max(1, a.repeat)):
                time.sleep(a.idle_gap)
            if a.idle_trim > 0 and sys.platform == "win32" and k + 1 < (len(seq_ids) if seq_ids else max(1, a.repeat)):
                r["idle_trim_s"] = trim_server_ws(srv.pid)
                time.sleep(a.idle_trim)
            if k > 0:
                print(f"needle {a.tokens} request {k + 1}: prefill {r['prompt_ms'] / 1000:.1f} s ({r['prompt_per_second']:.1f} tok/s) | decode {r['predicted_n']} tok @ {(r['predicted_per_second'] or 0):.2f} tok/s | answer {r['content'].strip()[:40].encode('ascii', 'replace').decode()!r}")
        if a.tail_wait > 0:
            time.sleep(a.tail_wait)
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
