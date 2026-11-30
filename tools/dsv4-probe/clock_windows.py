#!/usr/bin/env python3
"""Mean CPU performance / GPU clock state over the DECODE windows of a harness run (plan 12.34, round 187).

  python -I tools/dsv4-probe/clock_windows.py build/dsv4-probe/srv/p187-pass build/dsv4-probe/srv/p187-only

Reads <tag>.json (the needle harness: requests[i].t_start / t_end / prompt_ms, epoch seconds), <tag>.cpu.csv (typeperf: % Processor Performance, Processor
Frequency, thermal zones) and <tag>.gpu.csv (nvidia-smi: timestamp, clocks.sm, power.draw, temperature, three clocks_event_reasons). The decode window of a
request is t_start + prompt_ms/1000 .. t_end; the windows of requests 2 and 3 (index 1 and 2) are pooled. Prints one line per arm and the pre-registered rule.
"""
import csv
import json
import statistics
import sys
import time


def to_epoch(s):
    s = s.strip().strip('"')
    for fmt in ("%m/%d/%Y %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S.%f"):
        try:
            return time.mktime(time.strptime(s[:23], fmt))   # naive local time, as both tools print it
        except ValueError:
            pass
    return None


def windows(tag, idx=(1, 2)):
    d = json.load(open(tag + ".json", encoding="utf-8"))
    out = []
    for i in idx:
        r = d["requests"][i]
        out.append((r["t_start"] + (r.get("prompt_ms") or 0.0) / 1000.0, r["t_end"]))
    return out


def inside(t, ws):
    return any(lo <= t <= hi for lo, hi in ws)


def cpu_rows(tag):
    rows = list(csv.reader(open(tag + ".cpu.csv", encoding="utf-8", errors="replace")))
    head = rows[0]
    cols = {h: i for i, h in enumerate(head)}
    perf = next(i for h, i in cols.items() if "% Processor Performance" in h)
    freq = next(i for h, i in cols.items() if "Processor Frequency" in h)
    temps = [i for h, i in cols.items() if "Thermal Zone" in h]
    for r in rows[1:]:
        if len(r) <= max(perf, freq):
            continue
        t = to_epoch(r[0])
        try:
            yield t, float(r[perf]), float(r[freq]), [float(r[i]) - 273.15 for i in temps if r[i].strip()]
        except ValueError:
            continue


def gpu_rows(tag):
    for r in csv.reader(open(tag + ".gpu.csv", encoding="utf-8", errors="replace")):
        if len(r) < 7:
            continue
        t = to_epoch(r[0])
        try:
            yield t, float(r[1].split()[0]), float(r[2].split()[0]), float(r[3]), [x.strip() == "Active" for x in r[4:7]]
        except (ValueError, IndexError):
            continue


def arm(tag):
    ws = windows(tag)
    cpu = [(p, f, tt) for t, p, f, tt in cpu_rows(tag) if t is not None and inside(t, ws)]
    gpu = [(c, w, tmp, act) for t, c, w, tmp, act in gpu_rows(tag) if t is not None and inside(t, ws)]
    res = {"tag": tag, "window_s": round(sum(hi - lo for lo, hi in ws), 1), "cpu_n": len(cpu), "gpu_n": len(gpu)}
    if cpu:
        res["cpu_perf_pct"] = round(statistics.mean(p for p, _, _ in cpu), 1)
        res["cpu_mhz"] = round(statistics.mean(f for _, f, _ in cpu), 0)
        tz = [max(tt) for _, _, tt in cpu if tt]
        res["thermal_max_c"] = round(statistics.mean(tz), 1) if tz else None
    if gpu:
        res["gpu_sm_mhz"] = round(statistics.mean(c for c, _, _, _ in gpu), 0)
        res["gpu_w"] = round(statistics.mean(w for _, w, _, _ in gpu), 1)
        res["gpu_c"] = round(statistics.mean(t for _, _, t, _ in gpu), 1)
        for k, name in enumerate(("sw_power_cap", "hw_slowdown", "sw_thermal_slowdown")):
            res[name + "_active_pct"] = round(100.0 * sum(1 for *_, a in gpu if a[k]) / len(gpu), 1)
        res["any_throttle_pct"] = round(100.0 * sum(1 for *_, a in gpu if any(a)) / len(gpu), 1)
    return res


if __name__ == "__main__":
    a, b = arm(sys.argv[1]), arm(sys.argv[2])
    for r in (a, b):
        print(r)
    cpu_ratio = a.get("cpu_perf_pct", 0) / b["cpu_perf_pct"] if b.get("cpu_perf_pct") else None
    thr = a.get("any_throttle_pct", 0) >= 25 and b.get("any_throttle_pct", 100) <= 10
    print("cpu performance pass/only = %s (rule: <= 0.90)" % (None if cpu_ratio is None else round(cpu_ratio, 3)))
    print("gpu throttle: pass %s%% only %s%% (rule: >= 25 and <= 10)" % (a.get("any_throttle_pct"), b.get("any_throttle_pct")))
    print("VERDICT:", "CONFIRMED" if ((cpu_ratio is not None and cpu_ratio <= 0.90) or thr) else "NOT CONFIRMED")
