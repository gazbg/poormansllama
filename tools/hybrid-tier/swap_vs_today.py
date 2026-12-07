"""Host-only: swapping (exclusive moving cache) against today's moving cache on the traces of capture_routes.py.

  python tools/hybrid-tier/swap_vs_today.py --dir DIR [--model-gb 63 --vram-gb 15 --ram-gb 48,50,55 --B 16]

Each stream is replayed twice and only the second lap is counted, so that the RAM tier is not scored on its warm start.
Streams: each task alone, and one session of all tasks in turn. Designs: tier_replay_core.py ('today' and 'unique'); both
have the same GPU cache, so one hit rate. RAM is a strict LRU (the OS file cache is not).
"""
import argparse
import os

import numpy as np

from tier_replay_core import counts, load, simulate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--model-gb", type=float, default=63.0)
    p.add_argument("--vram-gb", type=float, default=15.0)
    p.add_argument("--ram-gb", default="48,50,55")
    p.add_argument("--B", type=int, default=16)
    a = p.parse_args()

    names = sorted(n for n in os.listdir(a.dir) if os.path.exists(os.path.join(a.dir, n, "route.bin")))
    tr, nl, ne = {}, None, None
    for n in names:
        tr[n], nl, ne = load(os.path.join(a.dir, n, "route.bin"))
    streams = dict(tr)
    streams["session"] = np.concatenate([tr[n] for n in names])

    print("%-8s %6s %6s %8s %9s %14s %13s %10s" % ("stream", "tokens", "RAM GB", "GPU hit", "CPU/token", "SSD/token today", "SSD/token swap", "back/token"))
    for name, ids in streams.items():
        two = np.concatenate([ids, ids])
        cal = counts(ids, nl, ne)
        for r in [float(x) for x in a.ram_gb.split(",")]:
            def run(design):
                return simulate(two, nl, ne, cal, a.vram_gb / a.model_gb, r / a.model_gb, design, 0.0, a.B, ids.shape[0], False)
            t, u = run("today"), run("unique")
            assert abs(t["hit"] - u["hit"]) < 1e-9, "the two designs must have the same GPU cache"
            print("%-8s %6d %6g %7.1f%% %9.1f %15.2f %14.2f %10.1f" % (name, ids.shape[0], r, t["hit"], t["miss"], t["ssd"], u["ssd"], u["back"]))
    used = (counts(streams["session"], nl, ne) > 0).sum()
    print("experts used at least once in the session: %d of %d; one expert = %.2f MB" % (used, nl * ne, a.model_gb * 1e3 / (nl * ne)))


if __name__ == "__main__":
    main()
