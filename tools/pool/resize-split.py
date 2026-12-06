#!/usr/bin/env python3
"""Split the expert-cache resize time of pool speed sessions out of server logs.

For every request of a server.log: the prompt length, the time of the cache
resizes inside the request (before or between passes, and the regrow after the
last pass, which the server charges to its eval timer), the idle-time resize
after the previous request, and the decode rate with and without the regrow.

Usage: python tools/pool/resize-split.py [--from-request N] LOG [LOG ...]
Requests before --from-request (1-based, default 5: skip the first repetition of
four lengths) are not counted.
"""
import argparse
import re
import statistics
import sys

RESIZE = re.compile(r"cache resized to (\d+) slots x \d+ layers.*? in ([\d.]+) ms")
UPLOAD = re.compile(r"(\d+) uploaded from the host")
PASS = re.compile(r"lm-prefill: pass \d+: (\d+) tokens at position (\d+) .*?: ([\d.]+) s")
LAUNCH = re.compile(r"launch_slot_: id +\d+ \| task (\d+) \| processing task")
PROMPT = re.compile(r"prompt eval time = +([\d.]+) ms / +(\d+) tokens")
EVAL = re.compile(r"\| +eval time = +([\d.]+) ms / +(\d+) tokens")
RELEASE = re.compile(r"slot +release: id")
RESIDENT = re.compile(r"reuse: (\d+) resident experts")
ARM = re.compile(r"armed for \d+ tokens \(the idle time\): (\d+) ms \(room and allocation (\d+) ms\)")


def parse(path):
    reqs = []
    cur = None
    idle = {"resize_ms": 0.0, "arm_ms": None}
    for raw in open(path, "rb"):
        line = raw.decode("utf-8", "replace")
        if LAUNCH.search(line):
            cur = {"idle": idle, "resizes": [], "passes": 0, "after_pass": [], "residents": []}
            idle = {"resize_ms": 0.0, "arm_ms": None}
            continue
        m = RESIZE.search(line)
        if m:
            ms = float(m.group(2))
            up = UPLOAD.search(line)
            up = int(up.group(1)) if up else 0
            if cur is None:
                idle["resize_ms"] += ms
            else:
                cur["resizes"].append((cur["passes"], ms, int(m.group(1)), up))
            continue
        m = ARM.search(line)
        if m and cur is None:
            idle["arm_ms"] = int(m.group(1))
            continue
        if cur is None:
            continue
        if PASS.search(line):
            cur["passes"] += 1
            continue
        m = RESIDENT.search(line)
        if m:
            cur["residents"].append(int(m.group(1)))
            continue
        m = PROMPT.search(line)
        if m:
            cur["prompt_ms"], cur["prompt_n"] = float(m.group(1)), int(m.group(2))
            continue
        m = EVAL.search(line)
        if m:
            cur["eval_ms"], cur["eval_n"] = float(m.group(1)), int(m.group(2))
            continue
        if RELEASE.search(line):
            reqs.append(cur)
            cur = None
    return reqs


def summarize(path, first):
    reqs = parse(path)[first - 1:]
    if not reqs:
        raise SystemExit(f"{path}: no requests")
    rows = {}
    for r in reqs:
        regrow = [x for x in r["resizes"] if x[0] == r["passes"] and r["passes"] > 0]
        before = [x for x in r["resizes"] if x[0] < r["passes"]]
        regrow_ms = sum(x[1] for x in regrow)
        before_ms = sum(x[1] for x in before)
        rows.setdefault(r["prompt_n"], []).append({
            "idle_resize": r["idle"]["resize_ms"],
            "arm": r["idle"]["arm_ms"],
            "in_before": before_ms,
            "regrow": regrow_ms,
            "regrow_up": sum(x[3] for x in regrow),
            "slots_after": regrow[-1][2] if regrow else None,
            "residents": (sum(r["residents"]) / len(r["residents"]) / 40.0) if r["residents"] else None,
            "tg": r["eval_n"] / (r["eval_ms"] / 1000.0),
            "tg_ex": r["eval_n"] / ((r["eval_ms"] - regrow_ms) / 1000.0),
            "cycle": r["idle"]["resize_ms"] + before_ms + regrow_ms,
        })
    return rows


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-request", type=int, default=5)
    ap.add_argument("logs", nargs="+")
    a = ap.parse_args()
    print(f"{'log':34s} {'prompt':>6s} {'n':>2s} {'idle rsz':>8s} {'in-req':>7s} {'regrow':>7s} {'cycle':>7s} {'arm':>5s} {'up':>5s} {'slots':>5s} {'res/l':>6s} {'tg':>7s} {'tg ex':>7s}")
    for path in a.logs:
        rows = summarize(path, a.from_request)
        allr = []
        for n in sorted(rows):
            rs = rows[n]
            allr += rs
            print(f"{path[-34:]:34s} {n:6d} {len(rs):2d} {med([r['idle_resize'] for r in rs]):8.1f} {med([r['in_before'] for r in rs]):7.1f} "
                  f"{med([r['regrow'] for r in rs]):7.1f} {med([r['cycle'] for r in rs]):7.1f} {med([r['arm'] for r in rs]):5.0f} "
                  f"{med([r['regrow_up'] for r in rs]):5.0f} {med([r['slots_after'] for r in rs]):5.1f} {med([r['residents'] for r in rs]):6.1f} "
                  f"{med([r['tg'] for r in rs]):7.2f} {med([r['tg_ex'] for r in rs]):7.2f}")
        print(f"{path[-34:]:34s} {'all':>6s} {len(allr):2d} {med([r['idle_resize'] for r in allr]):8.1f} {med([r['in_before'] for r in allr]):7.1f} "
              f"{med([r['regrow'] for r in allr]):7.1f} {med([r['cycle'] for r in allr]):7.1f} {med([r['arm'] for r in allr]):5.0f} "
              f"{med([r['regrow_up'] for r in allr]):5.0f} {med([r['slots_after'] for r in allr]):5.1f} {med([r['residents'] for r in allr]):6.1f} "
              f"{med([r['tg'] for r in allr]):7.2f} {med([r['tg_ex'] for r in allr]):7.2f}")


if __name__ == "__main__":
    sys.exit(main())
