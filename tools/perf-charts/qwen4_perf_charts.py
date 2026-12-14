#!/usr/bin/env python3
"""Generate the Qwen 4 performance charts in docs/img/ from the run table.

Source of truth: docs/benchmarks/qwen4-runs.csv. Every row cites where its
numbers come from, and --check verifies each row against it: hand-written rows
cite lines of docs/benchmarks/qwen4-benchmark-llm.txt, rows written by
tools/perf-charts/bench_server.py (time_precision "api") cite lines of their
raw_file. The charts show the KV q8_0 rows of these engines and series:
  M   mainline llama.cpp, UD Q4 K XL
  P   this build, UD Q4 K XL
  P8  this build, UD Q8 K XL
  S   Strata ultra (quant not stated; timings pasted)

Writes four SVG files into docs/img/:
  qwen4-pp-line.svg       prompt processing, tok/s, log scale
  qwen4-tg-line.svg       token generation, tok/s, linear from 0
  qwen4-pp-time-line.svg  prefill time, seconds, log scale
  qwen4-tg-time-line.svg  decode time, seconds, log scale

Standard library only. Run from the repository root:
    python tools/perf-charts/qwen4_perf_charts.py           # charts
    python tools/perf-charts/qwen4_perf_charts.py --check   # rows vs raw log lines
    python tools/perf-charts/qwen4_perf_charts.py --tables  # markdown for the README
"""

import csv
import html
import json
import math
import os
import re
import statistics
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CSV_PATH = os.path.join(ROOT, "docs", "benchmarks", "qwen4-runs.csv")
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

SERIES_ORDER = ["M", "P", "P8", "S"]
SERIES = {
    "M": dict(name="Mainline llama.cpp, Q4", short="M", color="#6b7280", text="#4b5563",
              shape="circle", dash=None, dx=-14),
    "P": dict(name="This build, Q4", short="P", color="#0f766e", text="#0f766e",
              shape="circle", dash=None, dx=0),
    "P8": dict(name="This build, Q8", short="P8", color="#0891b2", text="#0e7490",
               shape="circle", dash="7 4", dx=14),
    "S": dict(name="Strata ultra", short="S", color="#b45309", text="#92400e",
              shape="square", dash=None, dx=-14),
}
LEGEND_X = {"M": 40, "P": 270, "P8": 450, "S": 640}
LEGEND_TEXT = {
    "M": "Mainline llama.cpp, Q4 (M)",
    "P": "This build, Q4 (P)",
    "P8": "This build, Q8 (P8)",
    "S": "Strata ultra (S)",
}

# Label placement per metric and series: one character per group in GROUPS order.
# a = above, b = below, r = right, l = left, - = no point.
PLACE = {
    "pp_tps": {"M": "bbbb-", "P": "bbaaa", "P8": "aabbb", "S": "abbbb"},
    "tg_tps": {"M": "bbbb-", "P": "aaaaa", "P8": "aabbb", "S": "baaab"},
    "pp_s": {"M": "baaa-", "P": "aabbb", "P8": "bbaaa", "S": "aaaaa"},
    "tg_s": {"M": "aaaa-", "P": "bbbba", "P8": "aaaab", "S": "alaab"},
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

FOOT_Q = ("Q4 = UD Q4 K XL, Q8 = UD Q8 K XL. Context 262,000 and KV q8_0 from run notes. "
          "Strata quant and setup not given.")
FOOT_BONUS = ("No mainline run at ~200k. Strata and this build Q8 ran a full-book prompt; "
              "the bonus group pairs P, P8 and S.")

CHARTS = [
    dict(
        file="qwen4-pp-line.svg",
        metric="pp_tps",
        count="prompt",
        unit="tok",
        scale=("log", 10.0, 10000.0),
        ticks=[(10, "10"), (30, "30"), (100, "100"), (300, "300"), (1000, "1,000"),
               (3000, "3,000"), (10000, "10,000")],
        heading="Qwen 4 prompt processing: this build Q4 / Q8 vs mainline vs Strata ultra",
        sub="Prompt processing (PP), tok/s, by workload group. Log scale.",
        desc=("Line chart of prompt processing speed in tokens per second, one point per measured "
              "run, grouped by workload. Series: this build Q4 (teal), this build Q8 (dashed cyan), "
              "mainline llama.cpp Q4 (grey) and Strata ultra (amber). Single runs, uncertified."),
        footer=[
            FOOT_Q,
            "Log scale: equal vertical distances mean equal ratios. One measured run per point.",
            FOOT_BONUS,
        ],
    ),
    dict(
        file="qwen4-tg-line.svg",
        metric="tg_tps",
        count="gen",
        unit="gen",
        scale=("lin", 0.0, 140.0),
        ticks=[(v, str(v)) for v in range(0, 141, 20)],
        heading="Qwen 4 token generation: this build Q4 / Q8 vs mainline vs Strata ultra",
        sub="Token generation (TG, decode), tok/s, by workload group. Linear scale from 0.",
        desc=("Line chart of token generation speed in tokens per second, one point per measured "
              "run, grouped by workload. Series: this build Q4 (teal), this build Q8 (dashed cyan), "
              "mainline llama.cpp Q4 (grey) and Strata ultra (amber). Single runs, uncertified."),
        footer=[
            FOOT_Q,
            "Linear scale from 0. One measured run per point. Gen = generated tokens in that run; counts differ.",
            FOOT_BONUS,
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
        heading="Qwen 4 prefill time: this build Q4 / Q8 vs mainline vs Strata ultra",
        sub="Prefill time, seconds to process the prompt, by workload group. Log scale. Lower is faster.",
        desc=("Line chart of prefill time in seconds (time to process the prompt), one point per "
              "measured run, grouped by workload. Series: this build Q4, this build Q8 (dashed), "
              "mainline llama.cpp Q4 and Strata ultra. Log scale. Single runs, uncertified."),
        footer=[
            "M, P and P8 times are logged ms; Strata times are whole seconds as displayed (22 s for 20,967 tokens).",
            "Log scale: equal vertical distances mean equal ratios. One measured run per point. Lower is faster.",
            "Q8 <500 point is its 360-token run (same length as P1); its 4-token run is in the source table, not charted.",
        ],
    ),
    dict(
        file="qwen4-tg-time-line.svg",
        metric="tg_s",
        count="gen",
        unit="gen",
        scale=("log", 1.0, 300.0),
        ticks=[(1, "1"), (3, "3"), (10, "10"), (30, "30"), (100, "100"), (300, "300")],
        heading="Qwen 4 decode time: this build Q4 / Q8 vs mainline vs Strata ultra",
        sub="Decode time, seconds to generate each run's output, by workload group. Log scale. Lower is faster.",
        desc=("Line chart of decode time in seconds (time to generate the output of each run), one "
              "point per measured run, grouped by workload. Series: this build Q4, this build Q8 "
              "(dashed), mainline llama.cpp Q4 and Strata ultra. Log scale. Single runs, uncertified."),
        footer=[
            "Time to produce each run's output. Generated-token counts differ, so compare tok/s for speed.",
            "Log scale: equal vertical distances mean equal ratios. One measured run per point. Lower is faster.",
            "Gen = generated tokens in that run (under each group). Q8 <500 point is the 360-token run; see source table.",
        ],
    ),
]


def esc(text):
    return html.escape(text, quote=False)


def series_key(row):
    engine, quant = row["engine"], row["quant"]
    if engine == "mainline":
        return "M"
    if engine == "strata ultra":
        return "S"
    if engine == "this build" and quant == "UD Q4 K XL":
        return "P"
    if engine == "this build" and quant == "UD Q8 K XL":
        return "P8"
    return None  # other quants are kept in the CSV, not charted


def chart_kv(row):
    """The charts are KV q8_0; hand-written rows have no kv value."""
    return (row.get("kv") or "q8_0") == "q8_0"


def load_rows():
    with open(CSV_PATH, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_runs(rows):
    """Charted runs keyed by series, then group. One charted run per cell."""
    runs = {key: {} for key in SERIES_ORDER}
    for row in rows:
        key, group = series_key(row), row["group"]
        if row["charted"] != "yes" or key is None or not chart_kv(row):
            continue
        if group in runs[key]:
            raise ValueError(f"two charted runs for {key} in {group}")
        runs[key][group] = dict(
            run_id=row["run_id"],
            prompt=int(row["prompt_tokens"]),
            gen=int(row["gen_tokens"]),
            pp_s=float(row["pp_time_s"]),
            pp_tps=float(row["pp_tok_s"]),
            tg_s=float(row["tg_time_s"]),
            tg_tps=float(row["tg_tok_s"]),
        )
    return runs


def value(runs, key, group, metric):
    run = runs[key].get(group)
    return None if run is None else run[metric]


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


def build_svg(chart, runs):
    width, height = 900, 604
    top, bot, x0, x1 = 118.0, 440.0, 110.0, 860.0
    kind, lo, hi = chart["scale"]
    metric = chart["metric"]
    ticks = chart["ticks"]
    if kind == "lin":
        peak = max((run[metric] for series in runs.values() for run in series.values()), default=hi)
        if peak > hi:
            step = ticks[1][0] - ticks[0][0]
            hi = math.ceil(peak / step) * step
            ticks = [(v, str(v)) for v in range(int(lo), int(hi) + 1, step)]

    def ypos(v):
        if kind == "log":
            frac = (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        else:
            frac = (v - lo) / (hi - lo)
        return bot - frac * (bot - top)

    out = []
    add = out.append
    add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" role="img" aria-labelledby="chart-title chart-desc">')
    add(f'<title id="chart-title">{esc(chart["heading"])}</title>')
    add(f'<desc id="chart-desc">{esc(chart["desc"])}</desc>')
    add(STYLE)
    add(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>')
    add(f'<text x="40" y="32" class="h1">{esc(chart["heading"])}</text>')
    add('<text x="40" y="54" class="h2">Measured single runs: one run per point, from llama-server '
        'print_timing lines (Strata: pasted timings). Not repeated. Uncertified.</text>')

    for key in SERIES_ORDER:
        style = SERIES[key]
        lx = LEGEND_X[key]
        dash = f' stroke-dasharray="{style["dash"]}"' if style["dash"] else ""
        add(f'<line x1="{lx}" y1="70" x2="{lx + 26}" y2="70" stroke="{style["color"]}" '
            f'stroke-width="2.5"{dash}/>')
        if style["shape"] == "circle":
            add(f'<circle cx="{lx + 13}" cy="70" r="4.5" fill="{style["color"]}"/>')
        else:
            add(f'<rect x="{lx + 9}" y="66" width="8" height="8" fill="{style["color"]}"/>')
        add(f'<text x="{lx + 34}" y="74" class="h2">{esc(LEGEND_TEXT[key])}</text>')

    add(f'<text x="110" y="104" class="pt">{esc(chart["sub"])}</text>')
    add(f'<rect x="714.0" y="{top}" width="142.0" height="{bot - top}" fill="#f3f4f6"/>')
    add('<text x="785.0" y="432" class="nr" text-anchor="middle">bonus</text>')

    add(f'<line x1="{x0}" y1="{bot}" x2="{x1}" y2="{bot}" stroke="#374151" stroke-width="1"/>')
    for v, label in ticks:
        y = ypos(v)
        if abs(y - bot) > 0.5:
            add(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        add(f'<text x="102" y="{y + 4:.1f}" class="tk" text-anchor="end">{esc(label)}</text>')

    for key in SERIES_ORDER:
        style = SERIES[key]
        pts = []
        for idx, group in enumerate(GROUPS):
            v = value(runs, key, group, metric)
            if v is None:
                continue
            pts.append((GROUP_X[group] + style["dx"], ypos(v), v, idx))
        if len(pts) >= 2:
            coords = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)
            dash = f' stroke-dasharray="{style["dash"]}"' if style["dash"] else ""
            add(f'<polyline points="{coords}" fill="none" stroke="{style["color"]}" stroke-width="2.5" '
                f'stroke-linejoin="round"{dash}/>')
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

    if value(runs, "M", "k200", metric) is None:
        add('<text x="785.0" y="392" class="nr" text-anchor="middle">no mainline run</text>')

    for group in GROUPS:
        gx = GROUP_X[group]
        label, sub = GROUP_LABEL[group]
        add(f'<text x="{gx}" y="460" class="grp" text-anchor="middle">{esc(label)}</text>')
        add(f'<text x="{gx}" y="476" class="sub" text-anchor="middle">{esc(sub)}</text>')
        line_y = 492
        for key in SERIES_ORDER:
            run = runs[key].get(group)
            if run is None:
                if key == "P8":
                    add(f'<text x="{gx}" y="{line_y}" class="nr" text-anchor="middle">no Q8 run</text>')
                    line_y += 14
                continue
            add(f'<text x="{gx}" y="{line_y}" class="tk2" text-anchor="middle">'
                f'{SERIES[key]["short"]} {run[chart["count"]]:,} {chart["unit"]}</text>')
            line_y += 14

    for i, line in enumerate(chart["footer"]):
        add(f'<text x="40" y="{556 + 16 * i}" class="ft">{esc(line)}</text>')
    add("</svg>")
    return "\n".join(out) + "\n"


def ratio_text(a, b):
    r = a / b
    return f"{r:.2f}x" if r < 1 else f"{r:.1f}x"


def print_tables(rows, runs):
    """Markdown for the README: source table (every row, charted or not) and ratio tables."""
    with_kv = not all(chart_kv(r) for r in rows)
    kv_head, kv_rule = (" KV |", "---|") if with_kv else ("", "")
    print(f"| Run | Group | Engine | Quant |{kv_head} Prompt tok | PP time (s) | PP tok/s | Gen tok | TG time (s) | TG tok/s | Total time (s) | Total tok | Charted |")
    print(f"|---|---|---|---|{kv_rule}---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in rows:
        kv = f' {r.get("kv") or "q8_0"} |' if with_kv else ""
        group = GROUP_LABEL[r["group"]][0].replace("tok", "").strip().replace("<500", "<500")
        total_s = f'{float(r["total_time_s"]):.2f}' if r["total_time_s"] else "not given"
        total_tok = f'{int(r["total_tokens"]):,}' if r["total_tokens"] else "not given"
        print(f'| {r["run_id"]} | {group} | {r["engine"]} | {r["quant"]} |{kv} {int(r["prompt_tokens"]):,} | '
              f'{r["pp_time_s"]} | {float(r["pp_tok_s"]):,.2f} | {int(r["gen_tokens"]):,} | '
              f'{r["tg_time_s"]} | {float(r["tg_tok_s"]):,.2f} | {total_s} | {total_tok} | {r["charted"]} |')
    for metric, title in (("pp_tps", "PP (tok/s)"), ("tg_tps", "TG (tok/s)")):
        print(f"\n{title}: ratios are this build / other engine, from the charted runs.")
        print("| Group | Mainline Q4 | Strata ultra | This build Q4 | This build Q8 | Q4 / mainline | Q4 / Strata | Q8 / Strata | Q8 / Q4 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for group in GROUPS:
            cells = []
            vals = {k: value(runs, k, group, metric) for k in SERIES_ORDER}
            for k in ("M", "S", "P", "P8"):
                cells.append(f"{round(vals[k]):,}" if vals[k] is not None else "none")
            def rr(a, b):
                return ratio_text(a, b) if a is not None and b is not None else "no pair"
            cells.append(rr(vals["P"], vals["M"]))
            cells.append(rr(vals["P"], vals["S"]))
            cells.append(rr(vals["P8"], vals["S"]))
            cells.append(rr(vals["P8"], vals["P"]))
            print(f"| {GROUP_LABEL[group][0]} | " + " | ".join(cells) + " |")


RAW_PATH = os.path.join(ROOT, "docs", "benchmarks", "qwen4-benchmark-llm.txt")
LOGGED_RE = {
    "pp": re.compile(r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens\s+\(\s*[\d.]+ ms per token,\s+([\d.]+) tokens per"),
    "tg": re.compile(r"(?<!prompt )eval time =\s+([\d.]+) ms /\s+(\d+) tokens\s+\(\s*[\d.]+ ms per token,\s+([\d.]+) tokens per"),
    "total": re.compile(r"total time =\s+([\d.]+) ms /\s+(\d+) tokens"),
}


def close(a, b, tol):
    return abs(a - b) <= tol


def displayed_time(seconds):
    """Format a time the way the pasted Strata timer prints it: 22s, 2min 45s."""
    s = float(seconds)
    if s >= 60:
        return f"{int(s // 60)}min {int(s % 60)}s"
    return f"{s:g}s"


def check_logged(row, block):
    pp, tg, total = LOGGED_RE["pp"].search(block), LOGGED_RE["tg"].search(block), LOGGED_RE["total"].search(block)
    if not (pp and tg and total):
        return False
    prompt, gen = int(row["prompt_tokens"]), int(row["gen_tokens"])
    return (close(float(pp.group(1)) / 1000, float(row["pp_time_s"]), 1e-5)
            and int(pp.group(2)) == prompt and close(float(pp.group(3)), float(row["pp_tok_s"]), 0.006)
            and close(float(tg.group(1)) / 1000, float(row["tg_time_s"]), 1e-5)
            and int(tg.group(2)) == gen and close(float(tg.group(3)), float(row["tg_tok_s"]), 0.006)
            and close(float(total.group(1)) / 1000, float(row["total_time_s"]), 1e-5)
            and int(total.group(2)) == int(row["total_tokens"]))


def check_displayed(row, block):
    prompt, gen = int(row["prompt_tokens"]), int(row["gen_tokens"])
    gen_forms = (f"{gen} tokens", f"{gen / 1000:.3f} tokens")  # the paste writes 7669 as 7.669
    return (f"{prompt} tokens" in block
            and f"{row['pp_tok_s']} tokens/s" in block
            and any(form in block for form in gen_forms)
            and f"{row['tg_tok_s']} t/s" in block
            and displayed_time(row["pp_time_s"]) in block
            and displayed_time(row["tg_time_s"]) in block)


def check_api(row):
    """A bench_server.py row: each value is the median of the cited runs in its raw_file."""
    path = os.path.join(ROOT, row["raw_file"])
    if not os.path.isfile(path):
        return False
    with open(path, encoding="utf-8") as handle:
        records = handle.read().splitlines()
    timings = [json.loads(records[int(n) - 1])["timings"] for n in row["source_lines"].split(";")]

    def med(key):
        return statistics.median(t[key] for t in timings)

    return (int(row["prompt_tokens"]) == round(med("prompt_n"))
            and int(row["gen_tokens"]) == round(med("predicted_n"))
            and close(med("prompt_ms") / 1000, float(row["pp_time_s"]), 1e-5)
            and close(med("predicted_ms") / 1000, float(row["tg_time_s"]), 1e-5)
            and close(med("prompt_per_second"), float(row["pp_tok_s"]), 0.006)
            and close(med("predicted_per_second"), float(row["tg_tok_s"]), 0.006))


def check_rows(rows):
    with open(RAW_PATH, encoding="utf-8") as handle:
        raw = handle.read().splitlines()
    failures = 0
    for row in rows:
        if row["time_precision"] == "api":
            ok = check_api(row)
        else:
            first, last = (int(x) for x in row["source_lines"].split("-"))
            block = "\n".join(raw[first - 1:last])
            if row["time_precision"] == "ms":
                ok = check_logged(row, block)
            else:
                ok = check_displayed(row, block)
        failures += 0 if ok else 1
        print(f"{'OK  ' if ok else 'FAIL'} {row['run_id']:<6} lines {row['source_lines']}")
    print(f"{len(rows) - failures}/{len(rows)} rows match the raw log")
    return failures


def main():
    rows = load_rows()
    runs = load_runs(rows)
    if "--check" in sys.argv:
        sys.exit(1 if check_rows(rows) else 0)
    if "--tables" in sys.argv:
        print_tables(rows, runs)
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    for chart in CHARTS:
        path = os.path.join(OUT_DIR, chart["file"])
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(build_svg(chart, runs))
        print("wrote", os.path.relpath(path, ROOT))


if __name__ == "__main__":
    main()
