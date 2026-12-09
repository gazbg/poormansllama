#!/usr/bin/env python3
"""Per request of pool_ab.py sessions: wall time, pass time and copy waits, experts reused from the card, cache resizes.

  python3 -I tools/pascal/pool_summary.py build/pascal/pool-ab/A build/pascal/pool-ab/B ...

stdlib only.
"""
import json
import os
import re
import sys

PASS = re.compile(r"pass \d+: (\d+) tokens .*?: ([\d.]+) s .*?load wait (\d+) ms, slot wait (\d+) ms.*?compute (\d+) ms")
REUSE = re.compile(r"reuse: (\d+) resident experts .*?staged ([\d.]+) MiB card to card and ([\d.]+) MiB from the host")
RESIZE = re.compile(r"cache resized to (\d+) slots .*? in ([\d.]+) ms \((\d+) slots kept[^,]*, (?:\d+ moved, )?(\d+) uploaded")
POOLRESIZE = re.compile(r"cache resized to (\d+) slots.*?in ([\d.]+) ms")


def summarize(log):
    s = {"pass_s": 0.0, "tok": 0, "load_ms": 0, "slot_ms": 0, "reuse": 0, "card_mib": 0.0, "host_mib": 0.0, "resizes": 0, "resize_ms": 0.0, "up": 0, "slots": []}
    for line in log:
        m = PASS.search(line)
        if m:
            s["tok"] += int(m[1])
            s["pass_s"] += float(m[2])
            s["load_ms"] += int(m[3])
            s["slot_ms"] += int(m[4])
        m = REUSE.search(line)
        if m:
            s["reuse"] = max(s["reuse"], int(m[1]))
            s["card_mib"] += float(m[2])
            s["host_mib"] += float(m[3])
        m = POOLRESIZE.search(line)
        if m:
            s["resizes"] += 1
            s["resize_ms"] += float(m[2])
            s["slots"].append(int(m[1]))
            u = re.search(r"(\d+) uploaded", line)
            s["up"] += int(u[1]) if u else 0
    return s


def main():
    arms = sys.argv[1:]
    data = {}
    for d in arms:
        data[os.path.basename(d.rstrip("/"))] = {r["name"]: r for r in json.load(open(os.path.join(d, "requests.json")))["requests"]}
    for arm, reqs in data.items():
        print(f"== {arm}")
        print(f"{'request':14s} {'wall':>6s} {'pass':>6s} {'wait ms':>7s} {'resident':>8s} {'card MiB':>8s} {'host MiB':>8s} {'resizes':>7s} {'ms':>5s} {'upl':>5s}  slots")
        for name, r in reqs.items():
            s = summarize(r["log"])
            print(f"{name:14s} {r['wall_s']:6.2f} {s['pass_s']:6.2f} {s['load_ms'] + s['slot_ms']:7d} {s['reuse']:8d} {s['card_mib']:8.0f} {s['host_mib']:8.0f} "
                  f"{s['resizes']:7d} {s['resize_ms']:5.0f} {s['up']:5d}  {'>'.join(map(str, s['slots']))}")


if __name__ == "__main__":
    main()
