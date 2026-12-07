#!/usr/bin/env python3
"""Verdicts of the deterministic equality arms (tools/pool/run-equality.sh).

  python tools/pool/eq-check.py OUTDIR [--only-present]

A pair that must be equal has equal "steps" (token, logprob and top-5 list of every generated token) for every prompt; a pair with a deliberately wrong expert source must differ.
Also prints, per arm, the number of passes and the expert-reuse lines of the server log. Exit 1 if a verdict is not the expected one or a file is missing
(--only-present: pairs whose arm directory was not run are listed as not run and do not fail).
"""
import json
import os
import re
import sys

PAIRS = [
    ("base-frozen", "off-frozen", True, "flag-off build equals the baseline build"),
    ("off-frozen", "reuse-frozen", True, "T-POOL-01: resident experts from the card"),
    ("reuse-frozen", "reuse-frozen-corrupt", False, "T-POOL-01: the check notices a wrong card source"),
    ("off-frozen", "pool-frozen", True, "T-POOL-02/03: pool decode and pool window"),
    ("reuse-frozen", "pool-frozen", True, "T-POOL-03: pool window equals slot buffers with reuse"),
    ("pool-frozen", "pool-frozen-corrupt", False, "pool window: the check notices a wrong card source"),
    ("pool-frozen", "pool-frozen-inplace", True, "T-POOL-04: resident experts read in place"),
    ("pool-frozen-inplace", "pool-frozen-inplace-corrupt", False, "in place: the check notices a wrong expert location"),
]


def load(out, arm):
    p = os.path.join(out, arm, "gen.json")
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    out = sys.argv[1]
    only = "--only-present" in sys.argv[2:]
    arms = sorted({x for p in PAIRS for x in p[:2]})
    rc = 0
    for arm in arms:
        log = os.path.join(out, arm, "server.log")
        if not os.path.exists(log):
            continue
        text = open(log, encoding="utf-8", errors="replace").read()
        passes = len(re.findall(r"lm-prefill: pass \d+:", text))
        reuse = [l.split("lm-prefill: ", 1)[1] for l in text.splitlines() if "lm-prefill: " in l and ("from the card" in l or "in place" in l)]
        print("%-28s %d pass lines; %d reuse lines%s" % (arm, passes, len(reuse), (": " + reuse[-1][:230]) if reuse else ""))
    print()
    for a, b, equal, what in PAIRS:
        A, B = load(out, a), load(out, b)
        if A is None or B is None:
            absent = only and not (os.path.isdir(os.path.join(out, a)) and os.path.isdir(os.path.join(out, b)))
            print("%-8s %-28s %-28s %s" % ("not run" if absent else "MISSING", a, b, what))
            rc |= 0 if absent else 1
            continue
        keys = sorted(A)
        same = {k: k in B and A[k]["steps"] == B[k]["steps"] and len(A[k]["steps"]) > 0 for k in keys}
        n = {k: len(A[k]["steps"]) for k in keys}
        got = all(same.values())
        ok = got if equal else not got
        rc |= 0 if ok else 1
        detail = ", ".join("%s:%s(%d)" % (k.split(":")[1], "=" if same[k] else "differs", n[k]) for k in keys)
        print("%-7s %-28s %-28s expected %-9s %s  [%s]" % ("ok" if ok else "FAIL", a, b, "equal" if equal else "different", what, detail))
    return rc


if __name__ == "__main__":
    sys.exit(main())
