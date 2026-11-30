"""Decode seconds of harness runs (needle json + --perf csv) by available-memory band, and how many are FROZEN (server page faults < 20k/s AND machine page reads < 600/s), plan 12.34 round 191.

  python -I tools/dsv4-probe/freeze_band.py <tag> [<tag> ...]      (tags under build/dsv4-probe/srv/, run from the repo root)
"""
import csv, json, time, re, sys
S = "build/dsv4-probe/srv/"
def load(tag):
    d = json.load(open(S + tag + ".json"))
    rows = list(csv.reader(open(S + tag + ".perf.csv", encoding="utf-8", errors="replace")))
    h = next(i for i, r in enumerate(rows) if r and "PDH-CSV" in r[0]); head = rows[h]
    ci = lambda s: next(i for i, x in enumerate(head) if s in x)
    ia, ir, ipf, ifz = ci("Available MBytes"), ci("Page Reads"), ci("Process(llama-server)" + chr(92) + "Page Faults"), ci("Free & Zero")
    out = []
    for r in rows[h+1:]:
        try:
            t = time.mktime(time.strptime(r[0][:19], "%m/%d/%Y %H:%M:%S")) + float("0." + r[0].split(".")[-1])
            out.append((t, float(r[ia]), float(r[ir]), float(r[ipf])))
        except (ValueError, IndexError):
            pass
    return d, out
tot = {}
for tag in sys.argv[1:]:
    d, o = load(tag)
    for r in d["requests"]:
        ws, we = r["t_start"] + r["prompt_ms"] / 1000, r["t_end"]
        for t, a, reads, pf in o:
            if ws + 1 <= t <= we:
                band = "5200-5750" if 5200 <= a <= 5750 else ("<5200" if a < 5200 else "5750-8192" if a <= 8192 else ">8192")
                frozen = pf < 20000 and reads < 600
                k = (band,)
                n, f = tot.get(k, (0, 0))
                tot[k] = (n + 1, f + (1 if frozen else 0))
print("decode seconds by available-memory band, and how many are FROZEN (server page faults < 20k/s and page reads < 600/s):")
for k in sorted(tot, key=lambda k: ["<5200", "5200-5750", "5750-8192", ">8192"].index(k[0])):
    n, f = tot[k]; print("  %-10s %4d samples, %3d frozen (%.0f%%)" % (k[0], n, f, 100.0 * f / n))
