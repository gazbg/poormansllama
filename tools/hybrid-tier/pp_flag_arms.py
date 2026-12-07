#!/usr/bin/env python3
"""A/B of environment flags of the layer-major prefill pass (llama-server --hybrid-moe --lm-prefill).

run:   one server per arm of --order; per prompt length one warm-up request and --requests measured ones, each processing the whole
       prompt (cache_prompt false). Prompts are fixed token ids, identical in every arm. LLAMA_LM_LOG=1 in every arm; the pass,
       reuse and layer lines of the server log are attached to the request that produced them.
table: pooled and per-session medians of the prompt time per length and arm, against arm A, with the decision rule below, and
       whether the generated tokens equal arm A's.

Decision rule (set before the runs): an arm is FASTER at a length when its pooled median prompt time is at least 5% below arm A's
AND both of its session medians are below both of A's; SLOWER is the mirror; anything else is "no difference seen".

Defaults are the owner's usual settings: q8_0 KV (--kv) and -fitt 32 (--fitt). The sessions recorded on 2026-12-07
(docs/plans/qwen4-layer-major.md) used --kv f16 --fitt 1024 (and --swa-full, which Qwen4 ignores). --ctx-checkpoints 0 and --lm-prefill-prearm off keep one pass per
request and no idle work; they are measurement settings.

The GPU work must run under tools/with-gpu-lock.ps1; this script does not take the lock itself.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(TOOLS)

ARMS = {
    "A": {},
    "P64": {"LLAMA_LM_COPY_PIECE_MIB": "64", "LLAMA_LM_COPY_WINDOW": "2"},
    "P16": {"LLAMA_LM_COPY_PIECE_MIB": "16", "LLAMA_LM_COPY_WINDOW": "2"},
    "R": {"LLAMA_LM_REUSE_RESIDENT": "1"},
    "R64": {"LLAMA_LM_REUSE_RESIDENT": "1", "LLAMA_LM_COPY_PIECE_MIB": "64", "LLAMA_LM_COPY_WINDOW": "2"},
    "R16": {"LLAMA_LM_REUSE_RESIDENT": "1", "LLAMA_LM_COPY_PIECE_MIB": "16", "LLAMA_LM_COPY_WINDOW": "2"},
}
# arm A runs the build's own defaults; for Qwen4 these are now the card reuse, 16 MiB paced copies and CPU experts below 700 tokens. OLD restores the earlier behaviour (add --lm-prefill-min 1024 with --arm-args)
ARMS["OLD"] = {"LLAMA_LM_REUSE_RESIDENT": "0", "LLAMA_LM_COPY_PIECE_MIB": "0", "GGML_OP_OFFLOAD_MIN_BATCH": "32"}
# the ordinary path computes the routed experts of batches below the threshold on the CPU (default 32: from 32 tokens it copies them to the card)
ARMS["R16C"] = dict(ARMS["R16"], GGML_OP_OFFLOAD_MIN_BATCH="100000")
# LLAMA_LM_WRAP=0: the bank feed stops at the end of every sweep and every batch (the behaviour before the wrap-around)
ARMS.update({name + "W0": dict(env, LLAMA_LM_WRAP="0") for name, env in list(ARMS.items())})
LOG_KEYS = ("lm-prefill: pass ", "lm-prefill: reuse:", "lm-prefill: layer pieces:", "lm-prefill: layer trace", "paced", "lm_acquire", "no room for", "lm-prefill: resources", "lm-prefill: setup")
# text the prompts are cut from: documents at a fixed commit (editing them later must not change a prompt) plus the file used by the earlier Qwen4 sessions
PINNED_COMMIT = "5ae1f491"
PINNED_DOCS = ["docs/layer-residency-sdd.md", "docs/qwen38-layer-streaming-sdd.md", "docs/plans/qwen4-layer-major.md", "docs/currentstate.md"]    # appended at the end: shorter prompts are unchanged
EXTRA_FILE = "build/qwen4/webpage10k.txt"


def source_text():
    parts = [open(os.path.join(ROOT, EXTRA_FILE), encoding="utf-8", errors="replace").read()]
    for doc in PINNED_DOCS:
        parts.append(subprocess.run(["git", "-C", ROOT, "show", "%s:%s" % (PINNED_COMMIT, doc)], capture_output=True, check=True).stdout.decode("utf-8", "replace"))
    return "\n\n".join(parts)


def power_state():
    spec = importlib.util.spec_from_file_location("run_tg_arms", os.path.join(TOOLS, "run-tg-arms.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.power_state()


class LogTail:
    def __init__(self, path):
        self.path, self.pos = path, 0

    def new_lines(self):
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read()
        cut = data.rfind(b"\n") + 1
        self.pos += cut
        return [line.strip() for line in data[:cut].decode("utf-8", "replace").splitlines() if any(k in line for k in LOG_KEYS)]


def run(a):
    sys.path.insert(0, HERE)
    sys.path.insert(0, TOOLS)
    from server_mt import Server
    import win_paging_counters as wpc

    os.environ.setdefault("SERVER_GRACEFUL_STOP", "0")
    lengths = [int(x) for x in a.lengths.split(",")]
    order = a.order.split(",")
    extra = {}
    for spec in a.arm_args:
        name, _, rest = spec.partition("=")
        base, _, args_ = rest.partition(":")
        if base not in ARMS or not name or name in ARMS:
            print("REFUSED: bad --arm-args %r (NEWNAME=BASEARM:server args)" % spec)
            return 2
        ARMS[name] = dict(ARMS[base])
        extra[name] = args_
    bad = [x for x in order if x not in ARMS]
    if bad:
        print("REFUSED: unknown arm(s) %s" % ",".join(bad))
        return 2
    os.makedirs(a.out, exist_ok=True)
    if os.listdir(a.out):
        print("REFUSED: %s is not empty; use a new --out (earlier results are never overwritten)" % a.out)
        return 2
    power = power_state()
    q = wpc.idle_check()
    print("power %s; machine before the first arm: reads %.0f MB/s, system cache %.1f GB, available %.1f GB" % (
        power, q["read_mb_s"], q["system_cache_gb"], q["available_gb"]), flush=True)
    if not a.allow_noisy and (q["read_mb_s"] > 50 or q["system_cache_gb"] > 8 or power.get("ac_line") != "mains"):
        print("REFUSED: the machine is busy or on battery; arms would not be comparable (--allow-noisy overrides)")
        return 3
    text = source_text()
    print("prompt source: %d characters, sha256 %s" % (len(text), hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]), flush=True)
    tokens, seen = None, {}
    for arm in order:
        seen[arm] = seen.get(arm, 0) + 1
        d = os.path.abspath(os.path.join(a.out, "%s_%d" % (arm, seen[arm])))
        os.makedirs(d, exist_ok=True)
        env = dict(ARMS[arm], LLAMA_LM_LOG="1", LLAMA_MOE_HYBRID_LOG=os.path.join(d, "hybrid.jsonl"))
        if a.trace:
            env["LLAMA_LM_LAYER_TRACE"] = "1"
        args = ["-m", a.model, "-c", str(a.ctx), "-np", "1", "-fa", "on", "-ctk", a.kv, "-ctv", a.kv, "--ctx-checkpoints", "0", "--cache-ram", "0",
                "--hybrid-moe", "-fitt", str(a.fitt), "--lm-prefill", "--lm-prefill-prearm", "off"]
        args += a.server_args.split() + extra.get(arm, "").split()
        srv = Server({"exe": os.path.abspath(a.exe), "args": args, "env": env}, d, a.port)
        res = {"arm": arm, "env": ARMS[arm], "server_args": a.server_args + (" " + extra[arm] if arm in extra else ""), "requests": []}
        try:
            srv.start(ready_timeout=900)
            tail = LogTail(os.path.join(d, "server.log"))
            if tokens is None:
                st, js = srv.api("/tokenize", {"content": text, "add_special": False})
                if st != 200:
                    raise RuntimeError("tokenize: status %s %s" % (st, js))
                tokens = js["tokens"]
                if len(tokens) < max(lengths):
                    raise RuntimeError("REFUSED: the prompt source has %d tokens, %d are needed" % (len(tokens), max(lengths)))
                json.dump(tokens[: max(lengths)], open(os.path.join(a.out, "prompt_tokens.json"), "w"))
            tail.new_lines()    # start-up lines are not a request's
            for n in lengths:
                for i in range(a.requests + 1):
                    body = {"prompt": tokens[:n], "n_predict": a.tokens, "cache_prompt": False, "temperature": 0.0, "top_k": 1, "ignore_eos": True, "return_tokens": True, "n_probs": 3}
                    t0 = time.time()
                    st, js = srv.api("/completion", body)
                    wall = time.time() - t0
                    if st != 200:
                        raise RuntimeError("request of %d tokens: status %s %s" % (n, st, js))
                    time.sleep(a.pause)
                    tm = js.get("timings", {})
                    r = {"length": n, "warmup": i == 0, "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"), "predicted_n": tm.get("predicted_n"),
                         "predicted_ms": tm.get("predicted_ms"), "wall_s": wall, "tokens": js.get("tokens"), "text": js.get("content", ""), "first_probs": (js.get("completion_probabilities") or [None])[0], "log": tail.new_lines()}
                    res["requests"].append(r)
                    passes = sum(1 for line in r["log"] if "lm-prefill: pass " in line)
                    print("%-4s %6d tok%s: prompt %s in %.3f s (%.0f t/s), %d pass, decode %.1f ms/token, wall %.2f s" % (
                        arm, n, " (warm-up)" if r["warmup"] else "          ", r["prompt_n"], r["prompt_ms"] / 1e3, 1e3 * r["prompt_n"] / r["prompt_ms"], passes,
                        r["predicted_ms"] / max(1, r["predicted_n"]), wall), flush=True)
                    json.dump(res, open(os.path.join(d, "result.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        finally:
            srv.stop()
    return 0


def med(v):
    s = sorted(v)
    return s[len(s) // 2] if len(s) % 2 else (s[len(s) // 2 - 1] + s[len(s) // 2]) / 2


def table(a):
    sessions = {}
    for name in sorted(os.listdir(a.out)):
        p = os.path.join(a.out, name, "result.json")
        if os.path.exists(p):
            res = json.load(open(p, encoding="utf-8"))
            sessions.setdefault(res["arm"], []).append((name, res))
    ref_arm = a.ref
    if ref_arm not in sessions:
        print("no arm %s in %s" % (ref_arm, a.out))
        return 2
    lengths = sorted({r["length"] for runs in sessions.values() for _, res in runs for r in res["requests"]})
    for n in lengths:
        pick = lambda res: [r for r in res["requests"] if r["length"] == n and not r["warmup"]]
        base_sessions = [med([r["prompt_ms"] for r in pick(res)]) for _, res in sessions[ref_arm]]
        base = med([r["prompt_ms"] for _, res in sessions[ref_arm] for r in pick(res)])
        ref_tokens = pick(sessions[ref_arm][0][1])[0]["tokens"]
        print("== %d tokens" % n)
        print("%-4s %12s %8s %9s %20s %12s %10s %8s  %s" % ("arm", "prompt ms", "t/s", "vs " + ref_arm, "session medians ms", "decode ms/t", "wall s", "same", "verdict"))
        for arm in sorted(sessions, key=lambda x: (x != ref_arm, x)):
            reqs = [r for _, res in sessions[arm] for r in pick(res)]
            if not reqs:
                continue
            ms = med([r["prompt_ms"] for r in reqs])
            per = [med([r["prompt_ms"] for r in pick(res)]) for _, res in sessions[arm]]
            verdict = "reference"
            if arm != ref_arm:
                if ms <= 0.95 * base and max(per) < min(base_sessions):
                    verdict = "FASTER"
                elif ms >= 1.05 * base and min(per) > max(base_sessions):
                    verdict = "SLOWER"
                else:
                    verdict = "no difference seen"
            same = sum(1 for r in reqs if r["tokens"] == ref_tokens)
            print("%-4s %12.0f %8.0f %8.1f%% %20s %12.2f %10.2f %5d/%-2d  %s" % (
                arm, ms, 1e3 * reqs[0]["prompt_n"] / ms, 100.0 * (base / ms - 1.0), " ".join("%.0f" % x for x in per),
                med([r["predicted_ms"] / max(1, r["predicted_n"]) for r in reqs]), med([r["wall_s"] for r in reqs]), same, len(reqs), verdict))
        # exactness view: every request of the length (warm-ups too) against every request of arm A
        ref = [r for _, res in sessions[ref_arm] for r in res["requests"] if r["length"] == n]
        for arm in sorted(sessions, key=lambda x: (x != ref_arm, x)):
            reqs = [r for _, res in sessions[arm] for r in res["requests"] if r["length"] == n]
            equal = sum(1 for r in reqs if any(r["tokens"] == x["tokens"] for x in ref))
            firsts = [min(abs(top_lp(r) - top_lp(x)) for x in ref) for r in reqs if top_lp(r) is not None]
            print("     exact %-4s: %d of %d requests equal some %s request token for token; largest first-token logprob distance to the nearest %s request %s" % (
                arm, equal, len(reqs), ref_arm, ref_arm, "%.4f" % max(firsts) if firsts else "n/a"))
    return 0


def top_lp(r):
    p = r.get("first_probs")
    return None if not p else p.get("logprob", p.get("top_logprobs", [{}])[0].get("logprob"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--exe", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--order", required=True, help="comma list of arms: " + ", ".join(ARMS))
    r.add_argument("--lengths", default="2000,4000,10000,16000")
    r.add_argument("--requests", type=int, default=3, help="measured requests per length, after one warm-up")
    r.add_argument("--tokens", type=int, default=32)
    r.add_argument("--ctx", type=int, default=32768)
    r.add_argument("--fitt", type=int, default=32, help="MiB of VRAM left free")
    r.add_argument("--kv", default="q8_0", help="KV cache type for -ctk and -ctv")
    r.add_argument("--port", type=int, default=18091)
    r.add_argument("--pause", type=float, default=1.0, help="idle seconds between requests")
    r.add_argument("--trace", action="store_true", help="also LLAMA_LM_LAYER_TRACE=1 (per-layer lines)")
    r.add_argument("--allow-noisy", action="store_true")
    r.add_argument("--server-args", default="", help="more llama-server arguments for every arm, space separated")
    r.add_argument("--arm-args", action="append", default=[], metavar="NAME=BASE:ARGS", help="one more arm: BASE's environment plus ARGS (llama-server arguments)")
    t = sub.add_parser("table")
    t.add_argument("--out", required=True)
    t.add_argument("--ref", default="A", help="the reference arm")
    a = ap.parse_args()
    return run(a) if a.cmd == "run" else table(a)


if __name__ == "__main__":
    sys.exit(main())
