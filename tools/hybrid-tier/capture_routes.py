#!/usr/bin/env python3
"""Capture hybrid routing traces (MOETRC01) of several different tasks: one llama-server session per task.

  python tools/hybrid-tier/capture_routes.py --exe EXE --model GGUF --out DIR [--slots 60] [--max-tokens 800]   (under tools/with-gpu-lock.ps1)

Writes DIR/<task>/route.bin (LLAMA_MOE_HYBRID_TRACE), hybrid.jsonl (engine log) and reply.json (text and timings).
The server is ended without a clean shutdown, so the last buffered records of a trace can be missing. stdlib only.
"""
import argparse
import json
import os
import sys

TASKS = {
    "code": "Write a thread-safe LRU cache in C++17 with a size limit and time-based expiry. Then write unit tests for it, "
            "and explain each design choice in detail, including what could go wrong with the locking.",
    "story": "Write a long short story about a lighthouse keeper who finds a letter in a bottle that is dated fifty years in the "
             "future. Describe the weather, the keeper's habits and the people in the village in detail.",
    "math": "Solve these step by step and show every calculation. (1) Prove that the sum of the first n squares is "
            "n(n+1)(2n+1)/6. (2) Three fair dice are thrown; what is the probability that the sum is 10? (3) Find all real "
            "solutions of x^4 - 5x^2 + 4 = 0 and then of x^3 - 6x^2 + 11x - 6 = 0.",
    "german": "Erkläre ausführlich und auf Deutsch, wie ein Viertaktmotor funktioniert, welche Aufgaben Nockenwelle, "
              "Kurbelwelle und Zündanlage haben und warum moderne Motoren weniger Kraftstoff verbrauchen als alte.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--slots", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--port", type=int, default=18080)
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from server_mt import Server

    for name, text in TASKS.items():
        d = os.path.abspath(os.path.join(a.out, name))
        os.makedirs(d, exist_ok=True)
        for f in ("route.bin", "hybrid.jsonl", "reply.json", "server.log"):
            if os.path.exists(os.path.join(d, f)):
                os.remove(os.path.join(d, f))
        cfg = {"exe": os.path.abspath(a.exe),
               "args": ["-m", a.model, "-c", "8192", "-np", "1", "-fa", "on", "--hybrid-moe", "--hybrid-moe-slots", str(a.slots)],
               "env": {"LLAMA_MOE_HYBRID_TRACE": os.path.join(d, "route.bin"), "LLAMA_MOE_HYBRID_LOG": os.path.join(d, "hybrid.jsonl")}}
        srv = Server(cfg, d, a.port)
        try:
            srv.start()
            st, js = srv.api("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], "max_tokens": a.max_tokens,
                                                      "temperature": 0.7, "seed": 1, "cache_prompt": False})
            json.dump({"status": st, "reply": js}, open(os.path.join(d, "reply.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
            tm = js.get("timings", {})
            print("%-7s status %s: prompt %s tokens, decoded %s, %.1f t/s" % (name, st, tm.get("prompt_n"), tm.get("predicted_n"), tm.get("predicted_per_second", 0.0)), flush=True)
            if st != 200:
                return 1
        finally:
            srv.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
