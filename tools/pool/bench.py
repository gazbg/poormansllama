#!/usr/bin/env python3
"""Speed of cold requests against one server (docs/plans/unified-expert-pool-plan.md).

  python tools/pool/bench.py run --config CFG.json --out DIR --prompt FILE:LEN [--prompt ...] [--reps 4] [--n-predict 64] [--extra-arg ...]
  python tools/pool/bench.py table DIR [DIR ...]

run: every rep sends every prompt once (a prefix of LEN tokens, as token ids, cache_prompt false, temperature 0) and records the server timings. Writes DIR/bench.json.
table: per prompt length and per directory, the median over reps 2.. of the prompt and decode rates (rep 1 of a session carries the first-use costs), and the pooled
decode rate (tokens over time). stdlib only; imports tools/server_mt.py (Server).
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run(a):
    from server_mt import Server, load_cfg
    srv = Server(load_cfg(a.config), a.out, a.port, a.extra_arg)
    res = []
    rc = 0
    try:
        srv.start()
        prompts = []
        for spec in a.prompt:
            path, _, ln = spec.rpartition(":")
            st, js = srv.api("/tokenize", {"content": open(path, "r", encoding="utf-8", errors="replace").read()})
            toks = js["tokens"]
            assert len(toks) >= int(ln), "%s has only %d tokens" % (path, len(toks))
            prompts.append(toks[:int(ln)])
        for rep in range(a.reps):
            for toks in prompts:
                t0 = time.time()
                st, js = srv.api("/completion", {"prompt": toks, "n_predict": a.n_predict, "temperature": 0, "cache_prompt": False, "seed": 1, "ignore_eos": True})
                tm = js.get("timings", {}) if isinstance(js, dict) else {}
                r = {"rep": rep + 1, "len": len(toks), "status": st, "wall": round(time.time() - t0, 3),
                     "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"), "pp_tps": tm.get("prompt_per_second"),
                     "predicted_n": tm.get("predicted_n"), "predicted_ms": tm.get("predicted_ms"), "tg_tps": tm.get("predicted_per_second"),
                     "text": js.get("content") if isinstance(js, dict) else None}
                res.append(r)
                print("rep %d len %6d status %s: pp %.0f t/s, tg %.1f t/s, wall %.2f s" % (rep + 1, len(toks), st, r["pp_tps"] or 0, r["tg_tps"] or 0, r["wall"]), flush=True)
                if st != 200:
                    rc = 1
        json.dump(res, open(os.path.join(a.out, "bench.json"), "w"), indent=1)
    finally:
        time.sleep(1.0)
        alive = srv.alive()
        srv.stop()
        if not alive:
            rc = 1
    return rc


def table(a):
    runs = {d: json.load(open(os.path.join(d, "bench.json"))) for d in a.dirs}
    lens = sorted({r["len"] for rs in runs.values() for r in rs})
    print("%-40s %7s %10s %10s %9s" % ("run", "len", "pp t/s", "tg t/s", "wall s"))
    for d, rs in runs.items():
        for ln in lens:
            sel = [r for r in rs if r["len"] == ln and r["rep"] > 1 and r["status"] == 200]
            if sel:
                print("%-40s %7d %10.1f %10.2f %9.2f" % (d, ln, statistics.median(r["pp_tps"] for r in sel), statistics.median(r["tg_tps"] or 0 for r in sel),
                                                         statistics.median(r["wall"] for r in sel)))
        sel = [r for r in rs if r["rep"] > 1 and r["status"] == 200 and r["predicted_ms"]]
        if sel:
            print("%-40s %7s %10s %10.2f   (pooled decode)" % (d, "all", "", 1000.0 * sum(r["predicted_n"] for r in sel) / sum(r["predicted_ms"] for r in sel)))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--prompt", action="append", required=True)
    r.add_argument("--reps", type=int, default=4)
    r.add_argument("--n-predict", type=int, default=64)
    r.add_argument("--extra-arg", action="append", default=[])
    r.add_argument("--port", type=int, default=18080)
    r.set_defaults(func=run)
    t = sub.add_parser("table")
    t.add_argument("dirs", nargs="+")
    t.set_defaults(func=table)
    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
