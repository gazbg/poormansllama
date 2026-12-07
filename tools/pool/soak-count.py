#!/usr/bin/env python3
"""One line per soak directory of tools/server_soak.py: requests, failures, passes, passes declined, free-memory minima, resizes.

Usage: python tools/pool/soak-count.py SOAKDIR [SOAKDIR ...]
A pass is counted from its "lm-prefill: pass N:" line; a decline from the memory-guard line ("no room for") and from any "takes the ordinary path" line.
The watcher minimum is the CUDA-runtime view ("free-watch" lines, the unit of --fit-target); the smi minimum is nvidia-smi's.
"""
import json
import os
import re
import sys

for d in sys.argv[1:]:
    try:
        s = json.load(open(os.path.join(d, "soak.json")))["summary"]
    except OSError as e:
        print("%s: no soak.json (%s)" % (d, e))
        continue
    log = open(os.path.join(d, "server.log"), "rb").read().replace(b"\x00", b"").decode("utf-8", "replace")
    passes = len(re.findall(r"lm-prefill: pass \d+:", log))
    guard = len(re.findall(r"lm-prefill: no room for", log))
    ordinary = [x for x in re.findall(r"^.*takes the ordinary path.*$", log, flags=re.M)]
    pool = len(re.findall(r"pool window of \d+ banks taken", log))
    err = len(re.findall(r"CUDA error|GGML_ASSERT|ggml_abort", log))
    print("%s: requests %d/%d failed %d alive %s, passes %d, memory-guard declines %d, 'ordinary path' lines %d, pool windows %d, watcher min %s MiB, smi min %s MiB, errors %d, wall %s s" % (
        d, s["requests"], s["planned"], s["failed"], s["alive"], passes, guard, len(ordinary), pool, s["watcher_min_mib"], s["free_min_smi_mib"], err, s["wall_s"]))
    for line in sorted(set(re.sub(r"^[0-9.]+ [A-Z] ", "", x)[:230] for x in ordinary))[:4]:
        print("    ", line)
