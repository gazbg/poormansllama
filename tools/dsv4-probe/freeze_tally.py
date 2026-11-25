#!/usr/bin/env python3
"""Passive tally of post-pass / hybrid decode FREEZES (plan 12.34 round 195): for every server log given, the lean host requests >= 1 s (a freeze), their total seconds, the late stage, and, when
the harness json sits next to the log, the share of the request wall. Host-only, reads logs only. Rule written with the tool: remedies are reopened only if freeze seconds exceed 10% of the wall over
at least 10 comparable pass sessions.

  python -I tools/dsv4-probe/freeze_tally.py build/dsv4-probe/srv/p19*-*.log
"""
import glob
import json
import os
import re
import sys


def tally(path):
    text = open(path, "rb").read().decode("utf-8", "replace")
    out = {"n": 0, "s": 0.0, "stages": {"pickup": 0, "A": 0, "B": 0, "D": 0}, "passes": len(re.findall(r"lm-prefill: pass \d+:", text))}
    for line in re.findall(r"lean request #\d+ took [^\r\n]*", text):
        ms = float(re.search(r"took ([0-9.]+) ms", line).group(1))
        if ms < 1000:
            continue
        out["n"] += 1
        out["s"] += ms / 1000.0
        waits = {"pickup": float((re.search(r"job pickup: last thread \d+ after (\d+) us", line) or [0, 0])[1])}
        for name, us in re.findall(r"stage ([ABD]): last thread \d+ \(cpu \d+\) (\d+) us after the first", line):
            waits[name] = float(us)
        out["stages"][max(waits, key=waits.get)] += 1
    j = os.path.splitext(path)[0] + ".json"
    if os.path.exists(j):
        try:
            reqs = json.load(open(j, encoding="utf-8")).get("requests", [])
            out["wall"] = sum(r.get("wall_s", 0.0) for r in reqs)
        except (ValueError, OSError):
            pass
    return out


def main():
    paths = []
    for p in sys.argv[1:]:
        paths += sorted(glob.glob(p)) or [p]
    tot = {"n": 0, "s": 0.0, "wall": 0.0, "sessions": 0}
    for p in paths:
        r = tally(p)
        w = r.get("wall")
        print("%-28s passes %2d | freezes %2d, %5.1f s (late: %s)%s" % (os.path.basename(p), r["passes"], r["n"], r["s"],
              " ".join("%s %d" % (k, v) for k, v in r["stages"].items() if v) or "-", (" | %.1f%% of %.0f s wall" % (100 * r["s"] / w, w)) if w else ""))
        if r["passes"] and w:
            tot["n"] += r["n"]
            tot["s"] += r["s"]
            tot["wall"] += w
            tot["sessions"] += 1
    if tot["sessions"]:
        share = 100 * tot["s"] / tot["wall"]
        print("pass sessions with a wall time: %d | freezes %d, %.1f s = %.1f%% of %.0f s wall | reopen rule (>10%% over >=10 sessions): %s" % (
            tot["sessions"], tot["n"], tot["s"], share, tot["wall"], "MET" if tot["sessions"] >= 10 and share > 10 else "not met"))


if __name__ == "__main__":
    main()
