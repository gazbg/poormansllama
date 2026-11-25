#!/usr/bin/env python3
"""Host-only test of soak.py against fake_llama_server.py (no GPU, no model, ~20 s). Run from the repo root:  python -I tools/dsv4-probe/test_soak.py
Cases: a clean run (PASS, exit 0, pass lines counted, summary written), wrong answers (FAIL, exit 1), a dead server (HARNESS ERROR, exit 2, summary written), a Ctrl-C at
request 3 (exit 130, summary written with the requests that ran), and a bad log line (FAIL)."""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["PYTHONPATH"] = HERE + os.pathsep + os.environ.get("PYTHONPATH", "")
import soak  # noqa: E402

FAILS = []


def run(name, argv_extra, env=None, interrupt_at=None):
    out = os.path.join(tempfile.mkdtemp(prefix="soaktest-"), name)
    for k in ("FAKE_DIE_AFTER", "FAKE_WRONG", "FAKE_DELAY"):
        os.environ.pop(k, None)
    os.environ.update(env or {})
    argv = ["soak.py", "--exe", sys.executable, "--model", "fake_llama_server", "--tokens", "300", "--ctx", "4096", "--period-s", "0.2", "--sample-s", "1", "--scan-every", "2",
            "--port", str(8300 + len(FAILS) + hash(name) % 50), "--long-every", "4", "--long-n", "60", "--out", out,
            "--server-args=--lm-prefill"] + argv_extra
    if interrupt_at is not None:
        real_sleep = soak.time.sleep
        calls = {"n": 0}

        def fake_sleep(s):
            if 0 <= s <= 0.5:                      # the period sleep between requests (the health-poll sleep is 2 s)
                calls["n"] += 1
                if calls["n"] == interrupt_at:
                    raise KeyboardInterrupt
            return real_sleep(s)
        soak.time.sleep = fake_sleep
    sys.argv = argv
    try:
        code = soak.main()
    finally:
        if interrupt_at is not None:
            soak.time.sleep = real_sleep
    s = json.load(open(out + ".summary.json"))
    return code, s


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (" " + detail if detail else ""))
    if not cond:
        FAILS.append(name)


code, s = run("clean", ["--max-requests", "9"])
check("clean run exits 0 and says PASS", code == 0 and s["verdict"] == "PASS", f"code {code} {s['verdict']} failed {s['failed_checks']}")
check("clean run counted 9 requests and the pass lines", s["requests"] == 9 and s.get("pass_lines", 0) >= 9, f"{s['requests']} requests, {s.get('pass_lines')} pass lines")
check("clean run has long requests and a decode check n/a (too few)", s["checks"]["decode_drift"] == "n/a")
code, s = run("wrong", ["--max-requests", "3"], env={"FAKE_WRONG": "1"})
check("wrong answers exit 1 and FAIL", code == 1 and s["verdict"] == "FAIL" and "answers" in s["failed_checks"], f"code {code} {s['verdict']} {s['failed_checks']}")
code, s = run("dead", ["--max-requests", "6"], env={"FAKE_DIE_AFTER": "2"})
check("a dead server exits 2 with a summary", code == 2 and s["verdict"] == "HARNESS ERROR" and s["requests"] >= 2, f"code {code} {s['verdict']} {s['requests']} requests")
code, s = run("ctrlc", ["--max-requests", "9"], interrupt_at=3)
check("Ctrl-C exits 130 and leaves a summary of the requests that ran", code == 130 and s["verdict"].startswith("INTERRUPTED") and s["requests"] == 3, f"code {code} {s['verdict']} {s['requests']} requests")
hits = soak.scan_log(os.path.join(tempfile.mkdtemp(), "none.log"))
check("scan_log on a missing file is harmless", hits == (0, []))
p = os.path.join(tempfile.mkdtemp(), "x.log")
open(p, "wb").write(b"fine line\nCUDA error: illegal memory access\nhalf-writ")
off, hh = soak.scan_log(p)
check("scan_log finds a bad line and stops before the half-written one", len(hh) == 1 and off == len(b"fine line\nCUDA error: illegal memory access\n"), f"offset {off} hits {len(hh)}")
# typeperf writes a BLANK line before the header (found by the round-189 smoke: the check silently said n/a)
BS = chr(92)
CRLF = chr(13) + chr(10)


def fake_counters(growth):
    d = tempfile.mkdtemp()
    p = os.path.join(d, "c.csv")
    names = ["Memory" + BS + "Available MBytes", "Paging File(_Total)" + BS + "% Usage", "Process(llama-server)" + BS + "Private Bytes"]
    head = ",".join(['"(PDH-CSV 4.0)"'] + ['"' + BS + BS + "M" + BS + n + '"' for n in names]) + CRLF
    rows = []
    for i in range(100):
        pb = 10e9 if i < 10 else 10e9 * (1 + growth * (i - 10) / 90.0)       # a load phase (first 10%) then a plateau or a leak
        rows.append('"11/25/2026 12:00:%02d.000","40000","12.5","%d"' % (i % 60, pb) + CRLF)
    open(p, "wb").write((CRLF + head + "".join(rows)).encode("utf-8"))
    return p


c = soak.counters_check(fake_counters(0.0))
check("counters_check reads the file with a leading blank line (flat memory)", isinstance(c["private_bytes"], dict) and abs(c["private_bytes"]["ratio"] - 1.0) < 0.01, str(c))
c = soak.counters_check(fake_counters(0.5))
check("counters_check sees a 50% Private Bytes leak", isinstance(c["private_bytes"], dict) and c["private_bytes"]["ratio"] > 1.2, str(c))
check("base_recent is None below the minimum and skips the first 10%", soak.base_recent(list(range(10)), 20) is None and soak.base_recent(list(range(40)), 20) == ([4, 5, 6, 7], [36, 37, 38, 39]))
print("FAILED: %s" % FAILS if FAILS else "ALL OK")
sys.exit(1 if FAILS else 0)
