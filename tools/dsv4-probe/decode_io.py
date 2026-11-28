#!/usr/bin/env python3
"""Decode-window disk and memory figures of `server_needle.py --perf` runs.

usage: decode_io.py <out prefix> [<out prefix> ...]

For every prefix reads <prefix>.json, <prefix>.perf.csv and <prefix>.log. The first prefix is arm A; every later one
is printed as a ratio against it. The decode window of a request is the last `predicted_n / predicted_per_second`
seconds before its reply; its disk bytes are the mean of `PhysicalDisk(_Total)\\Disk Read Bytes/sec` in the window
times the window length (whole disk, not only the server). typeperf writes local time.
"""
import csv
import datetime
import json
import re
import sys

COLUMNS = {"disk": "Disk Read Bytes/sec", "repurposed": "Transition Pages RePurposed/sec", "transition": "Transition Faults/sec",
           "avail": "Available MBytes", "private": "Private Bytes"}


def number(text):
    try:
        return float(text)
    except ValueError:
        return None


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def read_perf(path):
    rows = list(csv.reader(open(path, encoding="utf-8", errors="replace")))
    header = rows[0]
    index = {}
    for key, name in COLUMNS.items():
        found = [i for i, h in enumerate(header) if name in h]
        if not found:
            raise SystemExit(f"{path}: counter '{name}' is missing")
        index[key] = found[0]
    samples = []
    for row in rows[1:]:
        try:
            ts = datetime.datetime.strptime(row[0], "%m/%d/%Y %H:%M:%S.%f").timestamp()
        except (ValueError, IndexError):
            continue
        samples.append((ts, {k: (number(row[i]) if i < len(row) else None) for k, i in index.items()}))
    return samples


def arm(prefix):
    result = json.load(open(prefix + ".json", encoding="utf-8"))
    if "error" in result:
        raise SystemExit(f"{prefix}: the run failed: {result['error']}")
    samples = read_perf(prefix + ".perf.csv")
    log = open(prefix + ".log", "rb").read().decode("utf-8", errors="replace")
    declined = len(re.findall("takes the ordinary path", log))
    ring = re.findall(r"bank read-ahead ring: (\d+ x \d+ MiB)", log)
    print(f"== {prefix}")
    print(f"   ring line: {ring[0] if ring else 'MISSING'} | declined passes: {declined}")
    total = {"bytes": 0.0, "tokens": 0, "decode_s": 0.0, "pass_s": 0.0, "wall_s": 0.0}
    for number_, r in enumerate(result["requests"], 1):
        tokens = r["predicted_n"]
        decode_s = tokens / r["predicted_per_second"]
        t1 = r["t_end"]
        window = [v for ts, v in samples if t1 - decode_s <= ts <= t1]
        col = {k: [v[k] for v in window if v[k] is not None] for k in COLUMNS}
        if not col["disk"]:
            raise SystemExit(f"{prefix}: no disk samples in the decode window of request {number_}")
        window_bytes = mean(col["disk"]) * decode_s
        total["bytes"] += window_bytes
        total["tokens"] += tokens
        total["decode_s"] += decode_s
        total["pass_s"] += r["prompt_ms"] / 1000
        total["wall_s"] += r["wall_s"]
        print(f"   req{number_}: prompt {r['prompt_n']} tok in {r['prompt_ms'] / 1000:.1f} s | decode {tokens} tok at {r['predicted_per_second']:.2f} tok/s | "
              f"SSD {window_bytes / 1e9:.1f} GB = {window_bytes / 1e9 / tokens:.3f} GB/token | repurposed {mean(col['repurposed']) / 1000:.0f}k pages/s | "
              f"transition faults {mean(col['transition']) / 1000:.0f}k/s | available {mean(col['avail']):.0f} MiB (min {min(col['avail']):.0f}) | "
              f"private {mean(col['private']) / 2 ** 30:.1f} GiB | samples {len(col['disk'])}")
        print(f"        text: {r['content'].strip()[:150].encode('ascii', 'replace').decode()!r}")
    arm_figures = {"ssd_per_token": total["bytes"] / total["tokens"], "tok_s": total["tokens"] / total["decode_s"],
                   "pass_s": total["pass_s"], "wall_s": total["wall_s"], "ring": ring[0] if ring else None, "declined": declined}
    print(f"   arm: SSD {arm_figures['ssd_per_token'] / 1e9:.3f} GB/token | decode {arm_figures['tok_s']:.3f} tok/s | passes {arm_figures['pass_s']:.1f} s | requests {arm_figures['wall_s']:.1f} s")
    return arm_figures


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    arms = [(p, arm(p)) for p in sys.argv[1:]]
    base_name, base = arms[0]
    for name, a in arms[1:]:
        print(f"== ratio {name} / {base_name}")
        print(f"   SSD bytes per decode token R = {a['ssd_per_token'] / base['ssd_per_token']:.3f}")
        print(f"   decode tok/s {a['tok_s'] / base['tok_s']:.3f} | pass time {a['pass_s'] / base['pass_s']:.3f} | request wall {a['wall_s'] / base['wall_s']:.3f}")


if __name__ == "__main__":
    main()
