#!/usr/bin/env python3
"""Prompts for the routing traces of the tier simulation (E2 / E7): eight 512-token generations of different kinds, plus two ~500-token
prompts (read from a pinned commit, so a later doc edit never changes them) whose prompt routing feeds the seeding experiment.

usage: python -I tools/hybrid-tier/mk_trace_prompts.py <out prompts.txt>
"""
import subprocess
import sys

PIN = "408a1f7"


def doc(rel, chars):
    t = subprocess.run(["git", "show", PIN + ":" + rel], check=True, capture_output=True).stdout.decode("utf-8", errors="replace")
    return t[:chars].replace("\\", "/")


SHORT = [
    ("qa_plain", "Question: Explain why a mixture-of-experts language model reads far fewer weights per generated token than a dense model of the same total size, and what limits the speed when the experts do not fit in GPU memory.\n\nAnswer:\n"),
    ("code_py", 'import json\nimport sys\nfrom collections import Counter\n\n\ndef load_events(path):\n    """Read a JSON-lines file and return the events as a list of dicts."""\n'),
    ("story", "The harbour town had been quiet for three winters when the old lighthouse keeper finally decided to tell his granddaughter what he had seen on the night the lamp went out. He sat down by the stove, lit his pipe, and began:\n"),
    ("math", "Solve step by step. A train leaves city A at 9:00 travelling at 80 km/h. A second train leaves city B, 440 km away, at 10:00 travelling toward A at 120 km/h. At what time do they meet? Show the equations.\n\nSolution:\n"),
    ("code_cpp", "// A lock-free single-producer single-consumer ring buffer with cache-line padding.\n#include <atomic>\n#include <cstddef>\n\ntemplate <typename T, size_t N>\nclass spsc_ring {\n"),
    ("chat_how", "<｜begin▁of▁sentence｜><｜User｜>How do I plan a three-day trip to Lisbon on a small budget? Give a day by day plan with food suggestions.<｜Assistant｜></think>"),
    ("translate", "Translate the following paragraph into German, French and Spanish.\n\nParagraph: The committee will review the proposal next week, and a final decision is expected before the end of the month. Please send any comments to the secretary by Friday.\n\nGerman:"),
    ("sql", "-- Orders per customer in the last 90 days, with the share of the customer's total spend, using window functions.\nSELECT\n"),
]
LONG = [
    ("long_sdd", doc("docs/layer-residency-sdd.md", 1700) + "\n\nSummarize the design above in your own words.\n\nSummary:\n"),
    ("long_plan", doc("docs/plans/generic-prefill-layer-residency-plan.md", 1700) + "\n\nList the open risks of this plan.\n\nRisks:\n"),
]


def main():
    out = sys.argv[1]
    parts = []
    for name, text in SHORT:
        parts.append("@@ %s 512\n%s\n" % (name, text))
    for name, text in LONG:
        parts.append("@@ %s 256\n%s\n" % (name, text))
    open(out, "wb").write("".join(parts).encode("utf-8"))
    print("wrote", out, len(parts), "prompts")


if __name__ == "__main__":
    main()
