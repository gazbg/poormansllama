#!/usr/bin/env python3
"""Engine arms of the swap-down probe (docs/plans/unique-expert-tiers-sim.md): one llama-server session per arm, tools/pool/bench.py inside each.

  python tools/hybrid-tier/swap_engine_arms.py run   --exe EXE --model GGUF --prompt FILE:LEN --out DIR     (under tools/with-gpu-lock.ps1)
  python tools/hybrid-tier/swap_engine_arms.py table --out DIR

Per promotion budget B the sessions run in the order off, M, M, off (LLAMA_MOE_HYBRID_SWAP_DOWN, M = --mode, default 4). Each session: one warm-up request, three measured ones.
The table checks S0-S2 of the contract for mode M.
stdlib only.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

MODE = 4
BUDGETS = [16, 40]
REPS, N_PREDICT = 4, 400
# files a session writes into its directory; an earlier session's copies are moved aside, never deleted (quarantine_earlier)
SESSION_FILES = ("hybrid.jsonl", "bench.json", "server.log", "cfg.json", "free_mib.txt")


def quarantine_earlier(d, names):
    """Move the files of an earlier session in session directory d into d/_prev-<YYYYmmdd-HHMMSS>/, so that reusing --out never destroys recorded
    evidence (nothing is deleted). Returns that folder, or None when there was nothing to move."""
    found = [f for f in names if os.path.exists(os.path.join(d, f))]
    if not found:
        return None
    base = os.path.join(d, "_prev-" + time.strftime("%Y%m%d-%H%M%S"))
    q, n = base, 1
    while os.path.exists(q):
        q, n = "%s-%d" % (base, n), n + 1
    os.makedirs(q)
    for f in found:
        os.rename(os.path.join(d, f), os.path.join(q, f))
    print("moved %s of an earlier session from %s into %s" % (", ".join(found), d, q), flush=True)
    return q


def sessions():
    for b in BUDGETS:
        for i, m in enumerate([0, MODE, MODE, 0]):
            yield "B%d-%d-m%d" % (b, i + 1, m), b, m


def run(a):
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    rc = 0
    for name, b, m in sessions():
        d = os.path.abspath(os.path.join(a.out, name))
        os.makedirs(d, exist_ok=True)
        log = os.path.join(d, "hybrid.jsonl")
        quarantine_earlier(d, SESSION_FILES)
        cfg ={"exe": os.path.abspath(a.exe),
               "args": ["-m", a.model, "-c", "8192", "-np", "1", "-fa", "on", "--hybrid-moe", "--hybrid-moe-slots", str(a.slots)],
               "env": {"LLAMA_MOE_HYBRID_SWAP_DOWN": m, "LLAMA_MOE_HYBRID_B": b, "LLAMA_MOE_HYBRID_LOG": log}}
        json.dump(cfg, open(os.path.join(d, "cfg.json"), "w"), indent=1)
        print("== %s" % name, flush=True)
        r = subprocess.run([sys.executable, os.path.join(root, "tools", "pool", "bench.py"), "run", "--config", os.path.join(d, "cfg.json"), "--out", d,
                            "--prompt", a.prompt, "--reps", str(REPS), "--n-predict", str(N_PREDICT)], cwd=root)
        if r.returncode != 0:
            print("session %s failed (%d)" % (name, r.returncode), flush=True)
            rc = 1
            break
    return rc


def load(d):
    bench = json.load(open(os.path.join(d, "bench.json")))
    rows = [json.loads(x) for x in open(os.path.join(d, "hybrid.jsonl")) if x.startswith('{"t":')]
    return bench, rows


def measured(rows):
    """token records of requests 2..REPS (the requests generate the same number of tokens)"""
    n = len(rows) // REPS
    return rows[n:], rows[n - 1]


def table(a):
    texts = {}
    res = {}
    for name, b, m in sessions():
        d = os.path.join(a.out, name)
        if not os.path.exists(os.path.join(d, "bench.json")):
            continue
        bench, rows = load(d)
        reqs = [r for r in bench if r["rep"] > 1 and r["status"] == 200]
        t = [r["predicted_ms"] / r["predicted_n"] for r in reqs]
        cur, before = measured(rows)
        n = len(cur)
        s = {"name": name, "T": t, "med": statistics.median(t), "tok": n,
             "hit": sum(r["hits"] for r in cur) / max(1, sum(r["lookups"] for r in cur)),
             "prom": sum(r["prom"] for r in cur) / n, "wait": sum(r["wait"] for r in cur)}
        for k in ("span", "attn", "stall", "gap", "ydl"):
            s[k] = statistics.mean(r[k] for r in cur if r[k] >= 0)
        if "dn_timed" in cur[-1]:
            dt = cur[-1]["dn_timed"] - before["dn_timed"]
            for k in ("dn_up_ms", "dn_down_ms", "dn_joint_ms", "dn_wait_ms"):
                s[k] = (cur[-1][k] - before[k]) / max(1, dt)
            s["dn_mib"] = (cur[-1]["dn_bytes"] - before["dn_bytes"]) / n / 1048576.0
        s["text"] = [r["text"] for r in bench]
        texts.setdefault((b, m), []).append(s["text"])
        res.setdefault((b, m), []).append(s)
    print("%-12s %8s %8s %7s %6s %5s %8s %8s %8s %8s %8s | %8s %7s %7s %7s" % ("session", "ms/tok", "tok/s", "hit", "prom", "wait", "span us", "attn us", "stall us", "result", "gap us",
                                                                            "MiB/tok", "up ms", "down ms", "wait ms"))
    for key in sorted(res):
        for s in res[key]:
            print("%-12s %8.3f %8.2f %7.4f %6.2f %5d %8.0f %8.0f %8.0f %8.0f %8.0f | %s" % (
                s["name"], s["med"], 1000.0 / s["med"], s["hit"], s["prom"], s["wait"], s["span"], s["attn"], s["stall"], s["ydl"], s["gap"],
                "%8.1f %7.3f %7.3f %7.3f" % (s["dn_mib"], s["dn_up_ms"], s["dn_down_ms"], s["dn_wait_ms"]) if "dn_mib" in s else ""))
    for b in BUDGETS:
        if (b, 0) not in res:
            continue
        offs = [s["med"] for s in res[(b, 0)]]
        t0 = statistics.median([x for s in res[(b, 0)] for x in s["T"]])
        spread = (max(offs) - min(offs)) / t0
        print("\nB=%d: off %.3f ms/token (two sessions differ by %.1f%%)" % (b, t0, 100 * spread))
        for m in (MODE,):
            if (b, m) not in res:
                continue
            tm = statistics.median([x for s in res[(b, m)] for x in s["T"]])
            same = all(x == texts[(b, 0)][0] for x in texts[(b, m)] + texts[(b, 0)])
            prom0 = statistics.mean(s["prom"] for s in res[(b, 0)])
            promm = statistics.mean(s["prom"] for s in res[(b, m)])
            up = statistics.mean(s["dn_up_ms"] for s in res[(b, m)] if "dn_up_ms" in s)
            wait = statistics.mean(s["dn_wait_ms"] for s in res[(b, m)] if "dn_wait_ms" in s)
            cost = tm / t0 - 1
            bar = 0.03 if b <= 16 else 0.06
            print("  mode %d: %.3f ms/token, %+.1f%% against off; text equal to off: %s; promotions/token %.2f against %.2f" % (m, tm, 100 * cost, same, promm, prom0))
            print("  S0 %s  S1 %s (up delay %.3f ms, up span %.3f ms)  S2 %s (bar %.0f%%)%s" % (
                "pass" if same and abs(promm / prom0 - 1) <= 0.01 else "FAIL", "pass" if wait <= 0.2 * up else "FAIL", wait, up,
                "pass" if cost <= bar else "FAIL", 100 * bar, "  INCONCLUSIVE (off sessions)" if spread > 0.03 else ""))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--exe", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--prompt", required=True)
    r.add_argument("--slots", type=int, default=60)
    r.add_argument("--out", required=True)
    r.add_argument("--mode", type=int, default=4)
    r.set_defaults(func=run)
    t = sub.add_parser("table")
    t.add_argument("--out", required=True)
    t.add_argument("--mode", type=int, default=4)
    t.set_defaults(func=table)
    a = ap.parse_args()
    global MODE
    MODE = a.mode
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
