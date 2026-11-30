#!/usr/bin/env python3
"""Where does the decode excess after a layer-major pass come from? (plan 12.34, rounds 175-188; host-only, reads files a harness run already wrote)

  python -I tools/dsv4-probe/decode_excess_split.py build/dsv4-probe/srv/p187-pass build/dsv4-probe/srv/p187-only [--req 2,3] [--tail-ms 150] [--placement TAG ...]

Per tag it reads <tag>.json (needle harness: requests[i].predicted_n / predicted_per_second / hybrid_records), <tag>.hlog.jsonl (one row per decoded token of
the hybrid engine: span, gap in microseconds; the first row is the config) and <tag>.log (the 'cache resized to N slots ... in X ms' lines).

The server's decode time of a request (predicted_n / predicted_per_second) CLOSES as  sum(span) + sum(gap of tokens 1.. without the prefill gap) + the cache
regrow that follows a pass (it runs at the first decode of the request and is charged to the eval timer; verified to within 0.1 s in rounds 175/176/187).
The excess of the pass arm over the hybrid-only arm is then split into: REGROW (the resize after the pass), TAIL (tokens slower than --tail-ms, the stall
tokens) and BODY (the shift of the other tokens: mean difference x number of body tokens). Prints one block per request selected, the pooled numbers, the
closure error and the stall-token placement table. Exit code 0 when the rule of round 188 holds for THIS pair (the PASS arm's closure <= 0.1 s per request and regrow + tail >= 70% of the pooled excess), else 1.
The hybrid-only arm's closure is printed but is not part of the rule: it is 0.25-0.38 s (1.3-2.0% of the eval time) in rounds 175/176/187, cause not isolated.
"""
import argparse
import json
import re
import statistics
import sys

STALL_S = 1.5


def load(tag):
    d = json.load(open(tag + ".json", encoding="utf-8"))
    rows = [json.loads(l) for l in open(tag + ".hlog.jsonl", encoding="utf-8") if l.strip()]
    tok = [r for r in rows if "span" in r]
    log = open(tag + ".log", "rb").read().decode("utf-8", errors="replace")
    rs = [(int(m.group(1)), float(m.group(2))) for m in re.finditer(r"cache resized to (\d+) slots x \d+ layers \([0-9.]+ MiB VRAM\) in ([0-9.]+) ms", log)]
    regrow, prev, shrunk = [], None, False
    for slots, ms in rs:
        if prev is not None:
            if slots < prev:
                shrunk = True                       # the first shrink is the pass's own: everything before it is start-up
            elif shrunk and slots > prev:
                regrow.append(ms / 1000.0)          # a growth after a shrink = the regrow that follows a pass
        prev = slots
    reqs, pos = [], 0
    for i, r in enumerate(d["requests"]):
        n = r["hybrid_records"]
        blk = tok[pos:pos + n]
        pos += n
        gaps = [x["gap"] / 1e6 for x in blk]
        k = max(range(1, len(gaps)), key=lambda j: gaps[j]) if len(gaps) > 1 else None     # the prefill gap sits between token 0 and token 1
        times = [(x["span"] / 1e6) + (gaps[j] if (j >= 1 and j != k and gaps[j] > 0) else 0.0) for j, x in enumerate(blk)]
        reqs.append({"i": i + 1, "eval_s": r["predicted_n"] / r["predicted_per_second"], "times": times, "pps": r["predicted_per_second"], "regrow_s": 0.0})
    if regrow:                                       # one regrow per pass request, in order
        for q, g in zip([q for q in reqs], regrow):
            q["regrow_s"] = g
    return reqs


def split(p, o, tail_s):
    sp, so = sum(p["times"]), sum(o["times"])
    n_p, n_o = len(p["times"]), len(o["times"])
    so_scaled = so * n_p / n_o
    body_p = [t for t in p["times"] if t <= tail_s]
    body_o = [t for t in o["times"] if t <= tail_s]
    body = (statistics.mean(body_p) - statistics.mean(body_o)) * len(body_p)
    total = (p["eval_s"] - o["eval_s"])
    regrow = p["regrow_s"] - o["regrow_s"]
    tail = (sp + p["regrow_s"] - so_scaled - o["regrow_s"]) - regrow - body
    close = (sp + p["regrow_s"]) - p["eval_s"]
    return {"total": total, "regrow": regrow, "tail": tail, "body": body, "closure_p": close, "closure_o": (so + o["regrow_s"]) - o["eval_s"],
            "stall_p": sum(1 for t in p["times"] if t > STALL_S), "stall_o": sum(1 for t in o["times"] if t > STALL_S),
            "tail_tokens_p": sum(1 for t in p["times"] if t > tail_s), "tail_tokens_o": sum(1 for t in o["times"] if t > tail_s),
            "median_ms_p": 1000 * statistics.median(p["times"]), "median_ms_o": 1000 * statistics.median(o["times"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pass_tag")
    ap.add_argument("only_tag")
    ap.add_argument("--req", default="2,3")
    ap.add_argument("--tail-ms", type=float, default=150.0)
    ap.add_argument("--placement", nargs="*", default=[])
    a = ap.parse_args()
    sel = [int(x) for x in a.req.split(",")]
    P, O = load(a.pass_tag), load(a.only_tag)
    agg = {"total": 0.0, "regrow": 0.0, "tail": 0.0, "body": 0.0}
    worst_closure = 0.0
    for i in sel:
        s = split(P[i - 1], O[i - 1], a.tail_ms / 1000.0)
        for k in agg:
            agg[k] += s[k]
        worst_closure = max(worst_closure, abs(s["closure_p"]))        # the rule is about the PASS arm (the regrow is charged to its eval timer); the only arm's closure is informational
        print("request %d: median token %.1f ms (pass) against %.1f ms (only), ratio %.3f" % (i, s["median_ms_p"], s["median_ms_o"], s["median_ms_p"] / s["median_ms_o"]))
        print("request %d: excess %.2f s = regrow %.2f + tail %.2f + body %.2f | closure pass %.3f only %.3f | stall tokens (>1.5 s) pass %d only %d | tokens > %.0f ms pass %d only %d" % (
            i, s["total"], s["regrow"], s["tail"], s["body"], s["closure_p"], s["closure_o"], s["stall_p"], s["stall_o"], a.tail_ms, s["tail_tokens_p"], s["tail_tokens_o"]))
    frac = (agg["regrow"] + agg["tail"]) / agg["total"] if agg["total"] else float("nan")
    print("pooled requests %s: excess %.2f s = regrow %.2f (%.0f%%) + tail %.2f (%.0f%%) + body %.2f (%.0f%%); regrow + tail = %.0f%%; worst closure %.3f s" % (
        a.req, agg["total"], agg["regrow"], 100 * agg["regrow"] / agg["total"], agg["tail"], 100 * agg["tail"] / agg["total"], agg["body"], 100 * agg["body"] / agg["total"], 100 * frac, worst_closure))
    if a.placement:
        print("stall-token placement (tokens > %.1f s per request):" % STALL_S)
        for t in a.placement:
            try:
                R = load(t)
                print("  %-14s %s" % (t.split("/")[-1], [sum(1 for x in q["times"] if x > STALL_S) for q in R]))
            except Exception as e:
                print("  %-14s unreadable: %s" % (t, e))
    ok = worst_closure <= 0.1 and frac >= 0.70
    print("rule (pass-arm closure <= 0.1 s and regrow + tail >= 70%%): %s" % ("HOLDS" if ok else "DOES NOT HOLD"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
