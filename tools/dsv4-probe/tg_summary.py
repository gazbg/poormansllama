"""Decode (TG) summary of route-trace arms: median ms/token per prompt (steps after --skip), and the hybrid engine's summary lines from the arm's log.

usage: python tg_summary.py <arm dir> [<arm dir> ...] [--skip 8]
Each arm dir holds trace-<prompt>.json files (step_ms) and out.txt (the run log).
"""
import glob
import json
import os
import statistics
import sys


def main():
    args = sys.argv[1:]
    skip = 8
    if "--skip" in args:
        i = args.index("--skip")
        skip = int(args[i + 1])
        del args[i:i + 2]
    for d in args:
        rows = []
        for f in sorted(glob.glob(os.path.join(d, "trace-*.json"))):
            j = json.load(open(f, encoding="utf-8"))
            st = j.get("step_ms", [])[skip:]
            if st:
                rows.append((j["name"], len(st), statistics.median(st), sum(st) / len(st)))
        allst = []
        for f in sorted(glob.glob(os.path.join(d, "trace-*.json"))):
            allst += json.load(open(f, encoding="utf-8")).get("step_ms", [])[skip:]
        print("== %s: %s" % (os.path.basename(d.rstrip("/\\")), " | ".join("%s med %.0f ms (n %d)" % (n, m, c) for n, c, m, _ in rows)))
        if allst:
            print("   all prompts: median %.0f ms/token (%.2f tok/s), mean %.0f ms" % (statistics.median(allst), 1000.0 / statistics.median(allst), sum(allst) / len(allst)))
        log = os.path.join(d, "out.txt")
        if os.path.exists(log):
            txt = open(log, "rb").read().decode("utf-8", errors="replace").replace("\x00", "")
            for line in txt.splitlines():
                if "moe_hybrid: tokens" in line or "expert pool:" in line:
                    print("  ", line.strip()[:240])


if __name__ == "__main__":
    main()
