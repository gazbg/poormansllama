"""Host-only: a fixed GPU-only expert core chosen on some tasks and replayed on another (traces of capture_routes.py).

  python tools/hybrid-tier/core_cross_task.py --dir DIR [--model-gb 63 --vram-gb 15 --ram-gb 50 --B 16 --warm 64]

Rules C1 / C2 and the report rows are those written in docs/plans/unique-expert-tiers-sim.md. Designs: tier_replay_core.py.
"""
import argparse
import json
import os

from tier_replay_core import counts, load, simulate

BAR = 2.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--model-gb", type=float, default=63.0)
    p.add_argument("--vram-gb", type=float, default=15.0)
    p.add_argument("--ram-gb", type=float, default=50.0)
    p.add_argument("--B", type=int, default=16)
    p.add_argument("--warm", type=int, default=64)
    p.add_argument("--engine-slots", type=int, default=60)
    a = p.parse_args()

    names = sorted(n for n in os.listdir(a.dir) if os.path.exists(os.path.join(a.dir, n, "route.bin")))
    tr, nl, ne = {}, None, None
    for n in names:
        tr[n], nl, ne = load(os.path.join(a.dir, n, "route.bin"))
        print("%-7s %4d tokens" % (n, tr[n].shape[0]))
    cnt = {n: counts(tr[n], nl, ne) for n in names}
    v, r = a.vram_gb / a.model_gb, a.ram_gb / a.model_gb

    def run(ids, cal, design, core_gb=0.0, vram=v):
        return simulate(ids, nl, ne, cal, vram, r, design, core_gb / a.model_gb, a.B, a.warm, False)

    print("\ncheck: replayed moving cache at %d slots per layer against the engine's own log (all tokens)" % a.engine_slots)
    for n in names:
        log = os.path.join(a.dir, n, "hybrid.jsonl")
        rows = [json.loads(x) for x in open(log) if x.startswith('{"t":')]
        eng = 100.0 * sum(x["hits"] for x in rows[a.warm:]) / max(1, sum(x["lookups"] for x in rows[a.warm:]))
        rep = run(tr[n], cnt[n] * 0.0, "today", vram=a.engine_slots / ne)
        print("  %-7s engine %5.1f%%  replay %5.1f%%" % (n, eng, rep["hit"]))

    head = "%-28s %-8s %8s %9s %9s %9s %9s %7s" % ("core calibrated on", "eval", "moving", "13+2", "15+0", "9+6", "13+2 diff", "SSD13+2")
    print("\n" + head)

    def row(label, ev, ids, cal):
        m = run(ids, cal, "today")
        c13, c15, c9 = (run(ids, cal, "core", g) for g in (13.0, 15.0, 9.0))
        diff = c13["hit"] - m["hit"]
        print("%-28s %-8s %7.1f%% %8.1f%% %8.1f%% %8.1f%% %+9.1f %7.2f" % (label, ev, m["hit"], c13["hit"], c15["hit"], c9["hit"], diff, c13["ssd"]))
        return diff

    c1 = [row("one other: " + cal, ev, tr[ev], cnt[cal]) for ev in names for cal in names if cal != ev]
    print()
    c2 = [row("the other three pooled", ev, tr[ev], sum(cnt[o] for o in names if o != ev)) for ev in names]
    print()
    for ev in names:
        h = tr[ev].shape[0] // 2
        row("first half of the same task", ev, tr[ev][h:], counts(tr[ev][:h], nl, ne))
    print()
    for ev in names:
        row("oracle (the same tokens)", ev, tr[ev], cnt[ev])
    print("\nC1 (one other task): %d of %d pairs within %.1f points; worst %+.1f" % (sum(x >= -BAR for x in c1), len(c1), BAR, min(c1)))
    print("C2 (other tasks pooled): %d of %d within %.1f points; worst %+.1f -> %s" % (
        sum(x >= -BAR for x in c2), len(c2), BAR, min(c2), "the fixed core holds across tasks" if min(c2) >= -BAR else "it does NOT hold"))


if __name__ == "__main__":
    main()
