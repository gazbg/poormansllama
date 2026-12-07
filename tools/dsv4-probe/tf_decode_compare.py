#!/usr/bin/env python3
"""Teacher-forced DECODE comparison of two llama-server configurations (plan docs/plans/dsv4-exclusive-expert-tiers-plan.md 12.33).

Why. The first generated token of a request comes from the PROMPT batch, which the hybrid engine leaves to the stock graph (the hook only takes batches of 1 .. GGML_MOE_HYBRID_MAX_WIDTH = 4
tokens), so a first-token logprob comparison says nothing about the hybrid DECODE path; and free-running generation flips at the first near tie and diverges. This tool forces the same text into
both servers and compares the logprobs they give at each of K positions, every one of them computed by a decode batch of ONE token:
  request 0: tokens[:N], request k: tokens[:N+k] with cache_prompt true. The slot's cache holds tokens[:N+k-1] plus the token request k-1 generated, so request k processes exactly ONE new
  token (the forced one) through the ordinary decode path (hybrid hook: yes if --hybrid-moe, stock graph otherwise) and returns the top-N logprobs of the NEXT token (n_predict 1).
Output: JSON with the top-N list per position. `compare` mode prints, per hybrid file against a stock file: top-1 agreement, the |logprob difference| of the stock top-1 token (median / p90 / max)
and the number of positions where the hybrid server's top-1 differs.

  run:     python -I tf_decode_compare.py run --exe E --model M --out OUT.json --server-args "..." [--tokens 300] [--k 24] [--port 8198]
  compare: python -I tf_decode_compare.py compare STOCK.json HYBRID.json [HYBRID2.json ...]
"""
import argparse
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def http(url, body=None, timeout=3600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8") or "{}")


def top_list(d):
    cp = d.get("completion_probabilities") or []
    first = cp[0] if cp else {}
    tops = first.get("top_logprobs") or first.get("probs") or []
    return [{"id": x.get("id"), "token": x.get("token", x.get("tok_str")), "logprob": x.get("logprob", x.get("prob"))} for x in tops]


def run(a):
    spec = importlib.util.spec_from_file_location("server_needle", os.path.join(HERE, "server_needle.py"))
    sn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sn)
    text = sn.build_prompt(a.tokens + a.k + 64, 0.5)
    ctx = (a.tokens + a.k + 2048 + 1023) // 1024 * 1024
    cmd = [a.exe, "-m", a.model, "--port", str(a.port), "-c", str(ctx)] + shlex.split(a.server_args, posix=False)
    log = open(a.out + ".log", "wb")
    t0 = time.time()
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ))
    base = "http://127.0.0.1:%d" % a.port
    res = {"cmd": cmd, "n": a.tokens, "k": a.k}
    rc = 2
    try:
        while True:
            if srv.poll() is not None:
                raise RuntimeError("server exited with %s while loading (see %s.log)" % (srv.returncode, a.out))
            if time.time() - t0 > 900:
                raise RuntimeError("server did not become healthy in time")
            try:
                st, _ = http(base + "/health", timeout=5)
                if st == 200:
                    break
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
                pass
            time.sleep(2)
        res["load_s"] = round(time.time() - t0, 1)
        _, tk = http(base + "/tokenize", {"content": text, "add_special": False, "parse_special": True})
        ids = tk["tokens"]
        if len(ids) < a.tokens + a.k + 1:
            raise RuntimeError("the prompt text holds only %d tokens" % len(ids))
        res["ids_head"] = ids[:8]
        res["ids_n"] = len(ids)
        pos = []
        for k in range(a.k + 1):
            body = {"prompt": ids[:a.tokens + k], "n_predict": 1, "temperature": 0.0, "n_probs": a.n_probs, "cache_prompt": True, "seed": 1}
            t1 = time.time()
            _, d = http(base + "/completion", body)
            tm = d.get("timings", {})
            pos.append({"k": k, "forced_next": ids[a.tokens + k] if a.tokens + k < len(ids) else None, "wall_s": round(time.time() - t1, 2),
                        "prompt_n": tm.get("prompt_n"), "cache_n": tm.get("cache_n"), "top": top_list(d)})
        res["positions"] = pos
        rc = 0
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
        print("FAILED:", e)
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(30)
            except Exception:  # noqa: BLE001
                srv.kill()
        json.dump(res, open(a.out, "w"), indent=1)
    if rc == 0:
        one = sum(1 for p in res["positions"][1:] if p["prompt_n"] == 1)
        print("positions %d, load %.0f s, %d of %d positions processed exactly one new token" % (len(res["positions"]), res["load_s"], one, len(res["positions"]) - 1))
    sys.exit(rc)


def lp_of(top, tok_id):
    for x in top:
        if x["id"] == tok_id:
            return x["logprob"]
    return None


def compare(a):
    ref = json.load(open(a.files[0]))
    for f in a.files[1:]:
        h = json.load(open(f))
        d1, agree, flips, missing = [], 0, [], 0
        n = 0
        for pr, ph in zip(ref["positions"], h["positions"]):
            if not pr["top"] or not ph["top"]:
                continue
            n += 1
            t_r, t_h = pr["top"][0], ph["top"][0]
            if t_r["id"] == t_h["id"]:
                agree += 1
            else:
                gap_r = t_r["logprob"] - (lp_of(pr["top"], t_h["id"]) if lp_of(pr["top"], t_h["id"]) is not None else t_r["logprob"] - 9.0)
                gap_h = t_h["logprob"] - (lp_of(ph["top"], t_r["id"]) if lp_of(ph["top"], t_r["id"]) is not None else t_h["logprob"] - 9.0)
                flips.append((pr["k"], t_r["token"], t_h["token"], round(gap_r, 3), round(gap_h, 3)))
            l_h = lp_of(ph["top"], t_r["id"])
            if l_h is None:
                missing += 1
            else:
                d1.append(abs(l_h - t_r["logprob"]))
        d1.sort()
        med = d1[len(d1) // 2] if d1 else float("nan")
        p90 = d1[int(0.9 * (len(d1) - 1))] if d1 else float("nan")
        print("%s vs %s: positions %d, top-1 agree %d, |d logprob of the stock top-1| median %.3f p90 %.3f max %.3f (%d positions had it outside the top-N)" % (
            os.path.basename(f), os.path.basename(a.files[0]), n, agree, med, p90, d1[-1] if d1 else float("nan"), missing))
        for fl in flips:
            print("   top-1 differs at k=%d: stock %r, other %r (stock gap to the other's token %.3f nats, other's gap %.3f)" % fl)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--exe", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--server-args", default="")
    r.add_argument("--tokens", type=int, default=300)
    r.add_argument("--k", type=int, default=24)
    r.add_argument("--n-probs", type=int, default=5)
    r.add_argument("--port", type=int, default=8198)
    c = sub.add_parser("compare")
    c.add_argument("files", nargs="+")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else compare(a)


if __name__ == "__main__":
    main()
