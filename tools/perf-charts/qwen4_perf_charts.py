#!/usr/bin/env python3
"""Generate the Qwen 4 performance charts in docs/img/ from one run table.

Three engines, one measured run per (engine, workload group):
  M  mainline llama.cpp           (logged llama-server print_timing lines)
  P  this build ("poor man's")    (logged llama-server print_timing lines)
  S  Strata ultra                 (timings pasted by the owner)

Writes four SVG files:
  qwen4-pp-line.svg       prompt processing, tok/s, log scale
  qwen4-tg-line.svg       token generation, tok/s, linear from 0
  qwen4-pp-time-line.svg  prefill time, seconds, log scale
  qwen4-tg-time-line.svg  decode time, seconds, log scale

Standard library only. Run from the repository root:
    python tools/perf-charts/qwen4_perf_charts.py
It also prints the derived numbers (ratios, times) that the README tables quote.
"""

import html
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(ROOT, "docs", "img")

GROUPS = ["lt500", "k20", "k50", "k100", "k200"]
GROUP_LABEL = {
    "lt500": ("<500 tok", "DFS explanation"),
    "k20": ("~20k tok", "DFS web-app program"),
    "k50": ("~50k tok", "quarter-book summary"),
    "k100": ("~100k tok", "half book, 3 paragraphs"),
    "k200": ("~200k tok", "full book (bonus)"),
}
GROUP_X = {"lt500": 185, "k20": 335, "k50": 485, "k100": 635, "k200": 785}

# Mainline (M) and this build (P): logged print_timing values, times in ms.
# Strata (S): as pasted by the owner. Its times are whole seconds as displayed,
# and its "7.669 tokens" is read as 7,669 (thousands separator; 7,669 / 46.22 tok/s
# = 165.9 s, matching the displayed 2m45s).
RUNS = {
    "M": {
        "lt500": dict(run="M4", prompt=11, pp_ms=345, pp_tps=32, gen=833, tg_ms=21477, tg_tps=39),
        "k20": dict(run="M1", prompt=21095, pp_ms=83683, pp_tps=252, gen=7698, tg_ms=200554, tg_tps=38),
        "k50": dict(run="M2", prompt=51920, pp_ms=158972, pp_tps=327, gen=733, tg_ms=21042, tg_tps=35),
        "k100": dict(run="M3", prompt=99860, pp_ms=297207, pp_tps=336, gen=794, tg_ms=22396, tg_tps=35),
    },
    "P": {
        "lt500": dict(run="P1", prompt=360, pp_ms=5399, pp_tps=67, gen=806, tg_ms=6948, tg_tps=116),
        "k20": dict(run="P2", prompt=20746, pp_ms=9309, pp_tps=2229, gen=7856, tg_ms=70201, tg_tps=112),
        "k50": dict(run="P3", prompt=51886, pp_ms=13906, pp_tps=3731, gen=641, tg_ms=5974, tg_tps=107),
        "k100": dict(run="P4", prompt=99861, pp_ms=26498, pp_tps=3769, gen=661, tg_ms=6850, tg_tps=96),
        "k200": dict(run="P5", prompt=197729, pp_ms=56833, pp_tps=3479, gen=1414, tg_ms=18092, tg_tps=78),
    },
    "S": {
        "lt500": dict(run="S1", prompt=232, pp_s=0.6, pp_tps=400.55, gen=713, tg_s=12, tg_tps=59.00),
        "k20": dict(run="S2", prompt=20967, pp_s=22, pp_tps=923.91, gen=7669, tg_s=165, tg_tps=46.22),
        "k50": dict(run="S3", prompt=52106, pp_s=28, pp_tps=1839.04, gen=876, tg_s=10, tg_tps=86.06),
        "k100": dict(run="S4", prompt=100081, pp_s=51, pp_tps=1931.04, gen=485, tg_s=6.7, tg_tps=72.67),
        "k200": dict(run="S5", prompt=197949, pp_s=104, pp_tps=1895.13, gen=911, tg_s=11, tg_tps=79.03),
    },
}

SERIES = {
    "M": dict(name="Mainline llama.cpp", color="#6b7280", text="#4b5563", shape="circle"),
    "P": dict(name="Poor man's llama", color="#0f766e", text="#0f766e", shape="circle"),
    "S": dict(name="Strata ultra", color="#b45309", text="#92400e", shape="square"),
}

LEGEND_X = {"M": 40, "P": 300, "S": 560}
LEGEND_TEXT = {
    "M": "Mainline llama.cpp (M = run)",
    "P": "Poor man's llama (P = run)",
    "S": "Strata ultra (S = run)",
}

# Label placement per series and group, in GROUPS order:
# a = above, b = below, r = right, l = left.
PLACE = {
    "pp_tps": {"M": "bbbb", "P": "aaaaa", "S": "abbbb"},
    "tg_tps": {"M": "bbbb", "P": "aaaaa", "S": "aabbb"},
    "pp_s": {"M": "baaa", "P": "abbbb", "S": "arraa"},
    "tg_s": {"M": "aaaa", "P": "bbbaa", "S": "rrabb"},
}

STYLE = (
    '<style>text{font-family:"Segoe UI",Helvetica,Arial,sans-serif;fill:#111827}'
    ".h1{font-size:20px;font-weight:700}.h2{font-size:13px;fill:#374151}"
    ".pt{font-size:15px;font-weight:700}.tk{font-size:11px;fill:#6b7280}"
    ".val{font-size:12px;font-weight:600}.grp{font-size:12px;font-weight:700}"
    ".sub{font-size:10px;fill:#4b5563}.tk2{font-size:10px;fill:#374151}"
    ".nr{font-size:11px;font-style:italic;fill:#6b7280}.ft{font-size:12px;fill:#374151}"
    "</style>"
)

CHARTS = [
    dict(
        file="qwen4-pp-line.svg",
        metric="pp_tps",
        count="prompt",
        unit="tok",
        scale=("log", 10.0, 10000.0),
        ticks=[(10, "10"), (30, "30"), (100, "100"), (300, "300"), (1000, "1,000"),
               (3000, "3,000"), (10000, "10,000")],
        title="Qwen 4 prompt processing: this build vs mainline llama.cpp vs Strata ultra",
        sub="Prompt processing (PP), tok/s, by workload group. Log scale.",
        desc=("Line chart of prompt processing speed in tokens per second, one point per measured "
              "run, grouped by workload. Three series: mainline llama.cpp (grey), this build (teal) "
              "and Strata ultra (amber). Values rounded to whole numbers. Single runs, uncertified."),
        footer=[
            "Context 262,000 and KV q8_0 are from run notes for M and P. Strata's context, KV type, GGUF and flags: not given.",
            "Log scale: equal vertical distances mean equal ratios. One measured run per point, values rounded to whole numbers.",
            "No mainline run at ~200k. Strata ran a full-book prompt (197,949 tokens), so the bonus group pairs P with S.",
        ],
    ),
    dict(
        file="qwen4-tg-line.svg",
        metric="tg_tps",
        count="gen",
        unit="gen",
        scale=("lin", 0.0, 140.0),
        ticks=[(v, str(v)) for v in range(0, 141, 20)],
        title="Qwen 4 token generation: this build vs mainline llama.cpp vs Strata ultra",
        sub="Token generation (TG, decode), tok/s, by workload group. Linear scale from 0.",
        desc=("Line chart of token generation speed in tokens per second, one point per measured "
              "run, grouped by workload. Three series: mainline llama.cpp (grey), this build (teal) "
              "and Strata ultra (amber). Values rounded to whole numbers. Single runs, uncertified."),
        footer=[
            "Context 262,000 and KV q8_0 are from run notes for M and P. Strata's context, KV type, GGUF and flags: not given.",
            "Linear scale from 0. One measured run per point. Gen = generated tokens in that run; counts differ inside groups.",
            "No mainline run at ~200k. Strata ran a full-book prompt (197,949 tokens), so the bonus group pairs P with S.",
        ],
    ),
    dict(
        file="qwen4-pp-time-line.svg",
        metric="pp_s",
        count="prompt",
        unit="tok",
        scale=("log", 0.1, 1000.0),
        ticks=[(0.1, "0.1"), (0.3, "0.3"), (1, "1"), (3, "3"), (10, "10"), (30, "30"),
               (100, "100"), (300, "300"), (1000, "1,000")],
        title="Qwen 4 prefill time: this build vs mainline llama.cpp vs Strata ultra",
        sub="Prefill time, seconds to process the prompt, by workload group. Log scale. Lower is faster.",
        desc=("Line chart of prefill time in seconds (time to process the prompt), one point per "
              "measured run, grouped by workload. Three series: mainline llama.cpp (grey), this build "
              "(teal) and Strata ultra (amber). Log scale. Single runs, uncertified."),
        footer=[
            "M and P times are logged ms; Strata times are whole seconds as displayed (e.g. 22 s for 20,967 tokens).",
            "Log scale: equal vertical distances mean equal ratios. One measured run per point, not repeated.",
            "Prompt sizes match inside the ~20k, ~50k, ~100k and ~200k groups; <500 does not (11 / 360 / 232 tokens).",
        ],
    ),
    dict(
        file="qwen4-tg-time-line.svg",
        metric="tg_s",
        count="gen",
        unit="gen",
        scale=("log", 1.0, 300.0),
        ticks=[(1, "1"), (3, "3"), (10, "10"), (30, "30"), (100, "100"), (300, "300")],
        title="Qwen 4 decode time: this build vs mainline llama.cpp vs Strata ultra",
        sub="Decode time, seconds to generate each run's output, by workload group. Log scale. Lower is faster.",
        desc=("Line chart of decode time in seconds (time to generate the output of each run), one "
              "point per measured run, grouped by workload. Three series: mainline llama.cpp (grey), "
              "this build (teal) and Strata ultra (amber). Log scale. Single runs, uncertified."),
        footer=[
            "Time to produce each run's output. Generated-token counts differ, so compare tok/s for speed.",
            "Log scale: equal vertical distances mean equal ratios. One measured run per point, not repeated.",
            "Gen = generated tokens in that run (shown under each group). Strata times are whole seconds as displayed.",
        ],
    ),
]


def esc(text):
    return html.escape(text, quote=False)


def value(engine, group, metric):
    run = RUNS[engine].get(group)
    if run is None:
        return None
    if metric == "pp_tps":
        return run["pp_tps"]
    if metric == "tg_tps":
        return run["tg_tps"]
    if metric == "pp_s":
        return run["pp_ms"] / 1000.0 if "pp_ms" in run else run["pp_s"]
    if metric == "tg_s":
        return run["tg_ms"] / 1000.0 if "tg_ms" in run else run["tg_s"]
    raise KeyError(metric)


def fmt_value(metric, v):
    if metric in ("pp_tps", "tg_tps"):
        return f"{round(v):,}"
    # Nudge before formatting so exact decimal halves (0.345, 6.85) round up, not to even.
    v = v + 1e-9
    if v < 1:
        return f"{v:.2f}".rstrip("0")
    if v < 10:
        return f"{v:.1f}"
    return f"{round(v):,}"


def label_xy(x, y, place):
    if place == "a":
        return x, y - 10, "middle"
    if place == "b":
        return x, y + 17, "middle"
    if place == "r":
        return x + 10, y + 4, "start"
    return x - 10, y + 4, "end"


def build_svg(chart):
    width, height = 900, 600
    top, bot, x0, x1 = 118.0, 440.0, 110.0, 860.0
    kind, lo, hi = chart["scale"]

    def ypos(v):
        if kind == "log":
            frac = (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        else:
            frac = (v - lo) / (hi - lo)
        return bot - frac * (bot - top)

    metric = chart["metric"]
    out = []
    add = out.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" role="img" aria-labelledby="chart-title chart-desc">')
    add(f'<title id="chart-title">{esc(chart["title"])}</title>')
    add(f'<desc id="chart-desc">{esc(chart["desc"])}</desc>')
    add(STYLE)
    add(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>')
    add(f'<text x="40" y="32" class="h1">{esc(chart["title"])}</text>')
    add('<text x="40" y="54" class="h2">Measured single runs: one run per point, from llama-server '
        'print_timing lines (Strata: pasted timings). Not repeated. Uncertified.</text>')

    for key in ("M", "P", "S"):
        lx = LEGEND_X[key]
        style = SERIES[key]
        if style["shape"] == "circle":
            add(f'<line x1="{lx}" y1="70" x2="{lx + 26}" y2="70" stroke="{style["color"]}" stroke-width="2.5"/>')
            add(f'<circle cx="{lx + 13}" cy="70" r="4.5" fill="{style["color"]}"/>')
        else:
            add(f'<line x1="{lx}" y1="70" x2="{lx + 26}" y2="70" stroke="{style["color"]}" stroke-width="2.5"/>')
            add(f'<rect x="{lx + 9}" y="66" width="8" height="8" fill="{style["color"]}"/>')
        add(f'<text x="{lx + 34}" y="74" class="h2">{esc(LEGEND_TEXT[key])}</text>')

    add(f'<text x="110" y="104" class="pt">{esc(chart["sub"])}</text>')
    add(f'<rect x="714.0" y="{top}" width="142.0" height="{bot - top}" fill="#f3f4f6"/>')
    add('<text x="785.0" y="432" class="nr" text-anchor="middle">bonus</text>')

    add(f'<line x1="{x0}" y1="{bot}" x2="{x1}" y2="{bot}" stroke="#374151" stroke-width="1"/>')
    for v, label in chart["ticks"]:
        y = ypos(v)
        if abs(y - bot) > 0.5:
            add(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        add(f'<text x="102" y="{y + 4:.1f}" class="tk" text-anchor="end">{esc(label)}</text>')

    for key in ("M", "P", "S"):
        style = SERIES[key]
        pts = []
        for idx, group in enumerate(GROUPS):
            v = value(key, group, metric)
            if v is None:
                continue
            pts.append((GROUP_X[group], ypos(v), v, idx))
        if len(pts) >= 2:
            coords = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)
            add(f'<polyline points="{coords}" fill="none" stroke="{style["color"]}" stroke-width="2.5" '
                f'stroke-linejoin="round"/>')
        for x, y, v, idx in pts:
            if style["shape"] == "circle":
                add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{style["color"]}" stroke="#ffffff" '
                    f'stroke-width="1.5"/>')
            else:
                add(f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" fill="{style["color"]}" '
                    f'stroke="#ffffff" stroke-width="1.5"/>')
            place = PLACE[metric][key][idx]
            lx, ly, anchor = label_xy(x, y, place)
            add(f'<text x="{lx:.1f}" y="{ly:.1f}" class="val" fill="{style["text"]}" text-anchor="{anchor}" '
                f'paint-order="stroke" stroke="#ffffff" stroke-width="4" stroke-linejoin="round">'
                f'{esc(fmt_value(metric, v))}</text>')

    if value("M", "k200", metric) is None:
        add('<text x="785.0" y="392" class="nr" text-anchor="middle">no mainline run</text>')

    for group in GROUPS:
        gx = GROUP_X[group]
        label, sub = GROUP_LABEL[group]
        add(f'<text x="{gx}" y="460" class="grp" text-anchor="middle">{esc(label)}</text>')
        add(f'<text x="{gx}" y="476" class="sub" text-anchor="middle">{esc(sub)}</text>')
        line_y = 492
        for key in ("M", "P", "S"):
            run = RUNS[key].get(group)
            if run is None:
                continue
            add(f'<text x="{gx}" y="{line_y}" class="tk2" text-anchor="middle">'
                f'{key} {run[chart["count"]]:,} {chart["unit"]}</text>')
            line_y += 14

    for i, line in enumerate(chart["footer"]):
        add(f'<text x="40" y="{544 + 16 * i}" class="ft">{esc(line)}</text>')
    add("</svg>")
    return "\n".join(out) + "\n"


def ratio_text(a, b):
    r = a / b
    return f"{r:.2f}x" if r < 1 else f"{r:.1f}x"


def print_check_tables():
    print("Derived values for the README (ratio = this build / other):")
    for metric, label in (("pp_tps", "PP tok/s"), ("tg_tps", "TG tok/s")):
        print(f"\n{label}")
        for group in GROUPS:
            m = value("M", group, metric)
            p = value("P", group, metric)
            s = value("S", group, metric)
            parts = [f"{GROUP_LABEL[group][0]:>10}"]
            parts.append(f"M={fmt_value(metric, m) if m else '-':>6}")
            parts.append(f"S={fmt_value(metric, s) if s else '-':>6}")
            parts.append(f"P={fmt_value(metric, p) if p else '-':>6}")
            if m:
                parts.append(f"P/M={ratio_text(p, m):>6}")
            if s:
                parts.append(f"P/S={ratio_text(p, s):>6}")
            print("  " + "  ".join(parts))
    for metric, label in (("pp_s", "Prefill time (s)"), ("tg_s", "Decode time (s)")):
        print(f"\n{label}")
        for group in GROUPS:
            vals = []
            for key in ("M", "P", "S"):
                v = value(key, group, metric)
                vals.append(f"{key}={fmt_value(metric, v) if v is not None else '-'}")
            print(f"  {GROUP_LABEL[group][0]:>10}  " + "  ".join(f"{x:>12}" for x in vals))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for chart in CHARTS:
        path = os.path.join(OUT_DIR, chart["file"])
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(build_svg(chart))
        print("wrote", os.path.relpath(path, ROOT))
    print()
    print_check_tables()


if __name__ == "__main__":
    main()
