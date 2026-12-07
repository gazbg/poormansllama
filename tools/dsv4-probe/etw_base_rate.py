"""Round 193 companion of etw_freeze.py (plan 12.34): per second of each captured window, the CPU share of System thread 436, the largest kernel share of any server thread, and the available memory /
working set from the run's --perf counters. The run tag, trace file names and thread id are those of round 193. Run from the repo root: python -I tools/dsv4-probe/etw_base_rate.py
"""
import sys, collections, json, re
sys.path.insert(0, "tools/dsv4-probe")
import etw_freeze as e

fz = e.freezes_from_run("p193-etw")
for w, p in (("w1", "build/dsv4-probe/etw2/freeze-w1-20261125-141508.etl"), ("w2", "build/dsv4-probe/etw2/freeze-w2-20261125-141600.etl"), ("w3", "build/dsv4-probe/etw2/freeze-w3-20261125-141649.etl")):
    D = e.read_etl(p)
    spid = next(k for k, n in D["pname"].items() if n.lower() == "llama-server.exe")
    mods = e.Modules(D["images"], spid)
    nb = int(D["last"] - D["first"]) + 1
    s436 = [0] * nb
    kern = [collections.Counter() for _ in range(nb)]
    srvk = [collections.Counter() for _ in range(nb)]
    for t, c, ip, tid in D["sample"]:
        k = int(t - D["first"])
        if tid == 436:
            s436[k] += 1
        p_ = D["tpid"].get(tid)
        if p_ == spid and ip >= 0xFFFF000000000000:
            srvk[k][tid] += 1
    frz = [(f["end"] - f["dur"] - D["first"], f["end"] - D["first"]) for f in fz if D["first"] <= f["end"] <= D["last"] + 1]
    infz = lambda k: any(a - 0.5 <= k + 0.5 <= b + 0.5 for a, b in frz)
    print("== %s: seconds %d, freezes (rel s, +-1 s) %s" % (w, nb, [(round(a, 1), round(b, 1)) for a, b in frz]))
    print("  thread 436 CPU share per second:", [round(x / 1000.0, 1) for x in s436])
    print("  max kernel share of any one server thread per second:", [round(max(v.values()) / 1000.0, 1) if v else 0.0 for v in srvk])
    hi = [k for k in range(nb) if s436[k] >= 800]
    st = [k for k in range(nb) if srvk[k] and max(srvk[k].values()) >= 800]
    print("  seconds with 436 >= 0.8: %d (%d of them in a freeze) | seconds with a server thread >= 0.8 in kernel: %d (%d in a freeze)" % (len(hi), sum(1 for k in hi if infz(k)), len(st), sum(1 for k in st if infz(k))))

import csv, time
rows = list(csv.reader(open("build/dsv4-probe/srv/p193-etw.perf.csv", encoding="utf-8", errors="replace")))
h = next(i for i, r in enumerate(rows) if r and "PDH-CSV" in r[0]); head = rows[h]
ia = next(i for i, x in enumerate(head) if "Available MBytes" in x)
iw = next(i for i, x in enumerate(head) if "Working Set" in x)
perf = []
for r in rows[h+1:]:
    try:
        perf.append((time.mktime(time.strptime(r[0][:19], "%m/%d/%Y %H:%M:%S")) + float("0." + r[0].split(".")[-1]), float(r[ia]), float(r[iw]) / 2**30))
    except (ValueError, IndexError):
        pass
for w, p in (("w1", "build/dsv4-probe/etw2/freeze-w1-20261125-141508.etl"), ("w2", "build/dsv4-probe/etw2/freeze-w2-20261125-141600.etl"), ("w3", "build/dsv4-probe/etw2/freeze-w3-20261125-141649.etl")):
    D = e.read_etl(p)
    vals = []
    for k in range(int(D["last"] - D["first"]) + 1):
        t = D["first"] + k + 0.5
        near = min(perf, key=lambda x: abs(x[0] - t))
        vals.append((int(near[1]), round(near[2], 1)))
    print(w, "available MB / WS GiB per second:", vals)
