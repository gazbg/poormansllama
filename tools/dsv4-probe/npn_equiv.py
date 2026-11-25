#!/usr/bin/env python3
"""N concurrent conversations against one llama-server, needle correctness and first-token equivalence between a conversation run ALONE and the same one run while N-1 others are in flight (plan
docs/plans/dsv4-exclusive-expert-tiers-plan.md 12.34, the multi-slot cases left unvalidated by round 179). Same server start as np2_needle.py.

Phase 1 (needle): N different --tokens slices of the repo text, each with the needle and the short question, sent at the same time, --rounds rounds, --n-predict-needle tokens: every answer must be the code.
Phase 2 (equivalence): the same N slices with the OPEN question (the first token is a near tie, so any arithmetic difference shows): first every conversation ALONE (n_predict 2, n_probs 5), then all N at
once, --rounds rounds. The pass is deterministic and the chunking identical, so the first-token top-5 of a conversation must not depend on the others: D = |logprob difference of the solo top-1 token|.

  python -I tools/dsv4-probe/npn_equiv.py --exe <llama-server.exe> --model <gguf> --tokens 2000 --n 4 --rounds 2 --ctx 32768 --out <base> --server-args "<... -np 4 -kvu ...>"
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
import server_needle as sn  # noqa: E402


def first_top(d):
    cp = d.get("completion_probabilities") or []
    first = cp[0] if cp else {}
    tops = first.get("top_logprobs") or first.get("probs") or []
    return [{"id": x.get("id"), "token": x.get("token", x.get("tok_str")), "logprob": x.get("logprob", x.get("prob"))} for x in tops]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--port", type=int, default=8197)
    ap.add_argument("--server-args", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--request-timeout", type=int, default=3600)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    cmd = [a.exe, "-m", a.model, "--port", str(a.port), "-c", str(a.ctx)] + shlex.split(a.server_args, posix=False)
    env = dict(os.environ)
    env["LLAMA_LM_LOG"] = "1"
    logf = open(a.out + ".log", "wb")
    srv = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    res = {"cmd": cmd, "tokens": a.tokens, "n": a.n, "needle": [], "solo": {}, "conc": []}
    rc = 0
    cids = [chr(ord("A") + i) for i in range(a.n)]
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
        p_needle = {cid: sn.build_prompt(a.tokens, 0.5, False, offset=i * step) for i, cid in enumerate(cids)}
        p_open = {cid: sn.build_prompt(a.tokens, 0.5, True, offset=i * step) for i, cid in enumerate(cids)}

        def one(prompt, n_predict, probs, out, cid):
            body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0, "cache_prompt": False}
            if probs:
                body["n_probs"] = 5
            t1 = time.time()
            try:
                st, d = sn.http(base + "/completion", body, timeout=a.request_timeout)
            except Exception as e:      # recorded, not swallowed by the thread
                out[cid] = {"wall_s": round(time.time() - t1, 2), "error": str(e)}
                return
            t = d.get("timings", {})
            out[cid] = {"wall_s": round(time.time() - t1, 2), "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"), "status": st, "content": d.get("content", "")[:80],
                        "top": first_top(d) if probs else None}

        def burst(prompts, n_predict, probs):
            out = {}
            ths = [threading.Thread(target=one, args=(prompts[c], n_predict, probs, out, c)) for c in cids]
            t_round = time.time()
            for th in ths:
                th.start()
            for th in ths:
                th.join()
            return out, round(time.time() - t_round, 2)

        for r in range(a.rounds):                                   # phase 1: needle, all at once
            out, wall = burst(p_needle, 8, False)
            res["needle"].append({"round": r + 1, "wall_s": wall, "answers": {c: (out.get(c) or {}).get("content") for c in cids}, "errors": [c for c in cids if "error" in (out.get(c) or {})]})
            print("needle round %d: wall %.1f s, answers %s" % (r + 1, wall, {c: (out.get(c) or {}).get("content") for c in cids}))
            json.dump(res, open(a.out + ".json", "w", encoding="utf-8"), indent=1, ensure_ascii=True)
            time.sleep(1.0)
        for c in cids:                                              # phase 2a: each conversation ALONE
            out = {}
            one(p_open[c], 2, True, out, c)
            res["solo"][c] = out[c]
            print("solo %s: %.1f s top %s" % (c, out[c].get("wall_s"), [(x["token"], round(x["logprob"], 3)) for x in (out[c].get("top") or [])[:3]]))
        for r in range(a.rounds):                                   # phase 2b: all at once
            out, wall = burst(p_open, 2, True)
            res["conc"].append({"round": r + 1, "wall_s": wall, "out": out})
            json.dump(res, open(a.out + ".json", "w", encoding="utf-8"), indent=1, ensure_ascii=True)
            ds = []
            for c in cids:
                solo = (res["solo"][c].get("top") or [])
                cur = (out.get(c) or {}).get("top") or []
                if solo and cur:
                    lp = [x["logprob"] for x in cur if x["id"] == solo[0]["id"]]
                    ds.append(abs(lp[0] - solo[0]["logprob"]) if lp else float("nan"))
            print("open round %d: wall %.1f s, D vs solo %s, top-1 same %s" % (r + 1, wall, [round(x, 4) for x in ds],
                  [((out.get(c) or {}).get("top") or [{}])[0].get("id") == (res["solo"][c].get("top") or [{}])[0].get("id") for c in cids]))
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
    log = open(a.out + ".log", "rb").read().decode("utf-8", errors="replace")
    res["lm_pass_lines"] = [l for l in log.splitlines() if "lm-prefill: pass" in l or "takes the ordinary path" in l or "no room" in l]
    json.dump(res, open(a.out + ".json", "w", encoding="utf-8"), indent=1, ensure_ascii=True)
    if "error" in res:
        print("npn: FAILED:", res["error"])
    return rc


if __name__ == "__main__":
    sys.exit(main())
