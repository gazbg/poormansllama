"""Host-only: how a token's swaps spread over layers, on the traces of capture_routes.py.

  python tools/hybrid-tier/swap_layer_spread.py --dir DIR [--model-gb 63 --vram-gb 15 --B 16]

The expert cache keeps its slots per layer, so swaps of different layers never wait for each other's slot. With k free
card slots in every layer, a token's batch needs ceil(most swaps in one layer / k) rounds. Each trace is replayed twice
('today' policy of tier_replay_core.py) and the second lap is counted.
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
    p.add_argument("--B", type=int, default=16)
    a = p.parse_args()

    names = sorted(n for n in os.listdir(a.dir) if os.path.exists(os.path.join(a.dir, n, "route.bin")))
    everything = []
    print("%-8s %6s %9s %9s %22s %26s" % ("stream", "tokens", "swaps/tok", "layers/tok", "most in one layer", "tokens done in 1 round"))
    print("%-8s %6s %9s %9s %22s %26s" % ("", "", "", "", "median / 99% / max", "k = 1 / 2 / 4 free a layer"))

    def row(name, logs, nl):
        size = np.array([len(x) for x in logs])
        lay = np.array([len(set(x)) for x in logs])
        top = np.array([max((x.count(l) for l in set(x)), default=0) for x in logs])
        one = [100.0 * (top <= k).mean() for k in (1, 2, 4)]
        print("%-8s %6d %9.1f %9.1f %10.0f / %3.0f / %3d %9.1f%% / %5.1f%% / %5.1f%%"
              % (name, len(logs), size.mean(), lay.mean(), np.median(top), np.percentile(top, 99), top.max(), *one))
        for k in (1, 2, 4):
            rounds = np.ceil(top / k)
            first = sum(sum(min(x.count(l), k) for l in set(x)) for x in logs)
            print("         k = %d: %2d spare card slots in all (%d layers), rounds per token mean %.2f, 99%% %.0f; swaps in the first round %.1f%%"
                  % (k, k * nl, nl, rounds.mean(), np.percentile(rounds, 99), 100.0 * first / max(1, size.sum())))

    for n in names:
        ids, nl, ne = load(os.path.join(a.dir, n, "route.bin"))
        two = np.concatenate([ids, ids])
        log = []
        simulate(two, nl, ne, counts(ids, nl, ne), a.vram_gb / a.model_gb, 50.0 / a.model_gb, "today", 0.0, a.B, ids.shape[0], False, log=log)
        row(n, log, nl)
        everything += log
    row("all", everything, nl)
    q = int(round(a.vram_gb / a.model_gb * nl * ne)) // nl
    print("model: %d layers x %d experts, one expert %.2f MB, about %d card slots a layer" % (nl, ne, a.model_gb * 1e3 / (nl * ne), q))


if __name__ == "__main__":
    main()
